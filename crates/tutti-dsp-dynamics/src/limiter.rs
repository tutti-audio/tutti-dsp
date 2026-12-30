use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, MaxBlock, Planes};
use tutti_dsp_delay_line::DelayLine;
use tutti_dsp_fir::{FirError, Oversampler, Oversampling, OversamplingFactor};
use tutti_dsp_interpolation::{Modulation, db_to_gain};
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{Db, Latency, Real, SampleRate, Samples, Seconds, Tail, Unit};

use crate::common::{CHUNK, level_db, moved, ramp_tail};
use crate::curve::{FloatCurve, LimiterCurve};
use crate::error::{ControlsError, within};
use crate::follower::{DrivenPole, pole_tail};
use crate::gain_ramp::GainRamp;
use crate::key::{LOUDEST_INPUT, largest_level, level};
use crate::sliding_min::SlidingMinimum;

/// How far ahead a [`Limiter`] looks: above 0 and at most one second.
///
/// *Look-ahead* means the sound is delayed a little, so the limiter sees a peak before it plays. It
/// turns the gain down smoothly in that time, instead of cutting at once, which would click.
///
/// # Examples
///
/// A value out of range is refused, never clamped:
///
/// ```
/// use tutti_dsp_dynamics::Lookahead;
/// use tutti_units::Seconds;
///
/// assert!(Lookahead::new(Seconds::new(0.005)).is_some());
/// assert_eq!(Lookahead::new(Seconds::new(0.0)), None);
/// assert_eq!(Lookahead::new(Seconds::new(2.0)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "above 0 seconds and at most 1 second",
    valid = |raw| raw.get().is_finite() && raw.get() > 0.0 && raw.get() <= 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Lookahead(Seconds);

impl Lookahead {
    /// The default lookahead: 5 ms.
    pub const DEFAULT: Self = Self(Seconds::new(0.005));
}

impl Default for Lookahead {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The settings of a [`Limiter`].
///
/// The attack needs no setting: the gain falls in a straight line over the look-ahead. See
/// [`Limiter`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LimiterControls {
    /// The level above which the gain falls.
    ///
    /// A sound under it is moved by `ceiling - threshold` dB, so set the two to the same level to
    /// leave quiet sound alone. See [`LimiterCurve`].
    pub threshold: Db,
    /// The loudest level the output may reach. No output sample is over it.
    pub ceiling: Db,
    /// How fast the gain comes back after a peak, as a time constant.
    ///
    /// It is at least [`MIN_RELEASE`](Self::MIN_RELEASE). The same ramp as the fall smooths its
    /// start.
    pub release: Seconds,
}

impl LimiterControls {
    /// The shortest release: 1 ms.
    pub const MIN_RELEASE: Seconds = Seconds::new(0.001);

    /// A -6 dB threshold, a -0.3 dB ceiling and a 100 ms release.
    pub const DEFAULT: Self = Self {
        threshold: Db::new(-6.0),
        ceiling: Db::new(-0.3),
        release: Seconds::new(0.1),
    };
}

impl Default for LimiterControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Changes to a [`Limiter`]'s settings, one value per frame.
///
/// All three fields are required. A setting that nothing moves takes a signal of zeros, which
/// leaves it exactly as it is. A signal must be at least as long as the block.
///
/// Each value is added to the setting and the sum is clamped to the setting's range. Values are not
/// smoothed. A frame that is not finite, or whose result is not finite, counts as 0.
///
/// A value belongs to the frame entering the limiter, one [`latency`](Limiter::latency) before it
/// plays. So a falling ceiling is reached by the time its frame plays. See [`Limiter`] for an
/// example.
#[derive(Clone, Copy, Debug)]
pub struct LimiterSignals<'a, F> {
    /// The change of the threshold, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// A moved threshold stays within 300 dB either way.
    pub threshold: Modulation<'a, F>,
    /// The change of the ceiling, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// A moved ceiling stays within 300 dB either way.
    pub ceiling: Modulation<'a, F>,
    /// The change of the release time, best given in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// It is read as [`DynamicsSignals::attack`](crate::DynamicsSignals::attack) is. The sum is at
    /// least [`MIN_RELEASE`](LimiterControls::MIN_RELEASE).
    pub release: Modulation<'a, F>,
}

impl<F: Float> LimiterSignals<'_, F> {
    /// Refuses a signal shorter than `frames`.
    fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        self.threshold.check(frames)?;
        self.ceiling.check(frames)?;
        self.release.check(frames)
    }

    /// Whether no frame of the first `frames` moves anything.
    fn is_zero(&self, frames: Samples) -> bool {
        self.threshold.is_zero(frames)
            && self.ceiling.is_zero(frames)
            && self.release.is_zero(frames)
    }
}

/// The widest level, in dB either way, a moved threshold or ceiling is limited to.
const SIGNAL_DB_LIMIT: f64 = 300.0;

/// The controls of a limiter, checked and in the limiter's float.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Design<F> {
    curve: FloatCurve<F>,
    /// The threshold and the ceiling in dB and the release, which the offsets are added to.
    base_threshold: f64,
    base_ceiling: f64,
    base_release: Seconds,
    threshold: F,
    ceiling: F,
    release: OnePole<F>,
}

/// The detector of a true-peak limiter: an oversampler of the signal, whose peak at the higher rate
/// is the limiter's level.
#[derive(Clone, Debug)]
struct TruePeak<F: Float> {
    oversampler: Oversampler<F>,
    /// The chunk's input, cleaned of NaN and limited in range, planar.
    clean: Box<[F]>,
}

/// A lookahead peak limiter: it stops peaks, so that no output sample passes the ceiling.
///
/// Use it as the last stage, to keep loud moments from clipping. It delays the sound by the
/// *look-ahead* and turns the gain down before a peak arrives, then lets it come back.
///
/// The gain follows the loudest channel and applies to all of them, so the stereo image does not
/// shift. To cut instead of turning down, see [`Brickwall`](crate::Brickwall).
///
/// # Examples
///
/// A quiet part followed by a loud one, with a ceiling of -1 dB:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{Limiter, LimiterControls, LimiterSignals, Lookahead};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Db, SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let lookahead = Lookahead::new(Seconds::new(0.001)).unwrap(); // 48 frames
/// let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, rate, lookahead);
/// // The same level for both, so sound under it is left alone.
/// let settings = LimiterControls {
///     threshold: Db::new(-1.0),
///     ceiling: Db::new(-1.0),
///     ..LimiterControls::DEFAULT
/// };
/// limiter.retarget(&settings).unwrap();
///
/// let mut input = [0.25f32; 512];
/// input[256..].fill(4.0); // 12 dB over full scale
/// let mut output = [0.0f32; 512];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = [0.0f32; 512];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = LimiterSignals { threshold: still, ceiling: still, release: still };
/// limiter.process(signals, &mut block).unwrap();
///
/// assert_eq!(limiter.latency().get().get(), 48);
/// // The quiet part comes out 48 frames late and unchanged.
/// assert_eq!(output[148], 0.25);
/// // No sample is over the ceiling.
/// let ceiling = 10f32.powf(-1.0 / 20.0);
/// assert!(output.iter().all(|y| y.abs() <= ceiling * (1.0 + 2.0 * f32::EPSILON)));
/// ```
///
/// # Peaks between samples
///
/// A sound can peak between two samples, higher than either. A [`true_peak`](Self::true_peak)
/// limiter also limits those. It comes within [`TRUE_PEAK_MARGIN`](Self::TRUE_PEAK_MARGIN) of the
/// ceiling on ordinary material.
///
/// # Settings while playing
///
/// A new ceiling or threshold applies to frames entering after [`retarget`](Self::retarget). Frames
/// already in the delay keep theirs while the gain ramps. Per-frame changes go in
/// [`LimiterSignals`].
///
/// # Latency and tail
///
/// The [`latency`](Self::latency) is the look-ahead, and a little more for a true-peak limiter. The
/// gain keeps recovering after a peak, and [`tail`](Self::tail) says for how long.
///
/// # Bad input
///
/// A NaN input sample reads as quiet and comes out as NaN. An infinite one is limited to `f32::MAX`
/// (`2^100` by a true-peak limiter) and comes out finite. The deep gain it asks for recovers with
/// the release, and nothing stays stuck.
///
/// # How it works
///
/// Each frame's peak sets a target gain from a [`LimiterCurve`]. The gain
/// drops to a lower target at once, holds it over the look-ahead, and is averaged so that it falls
/// as an even ramp and is down as the peak plays.
///
/// This is a peak hold smoothed by an averaging filter whose weights are never negative and sum to 1.
/// See P. Hämäläinen, "Smoothing of the Control Signal without Clipped Output in Digital Peak
/// Limiters", DAFx-02, and G. Luff, "Designing a straightforward limiter", 2022. It costs about the
/// same per frame on average. Nothing allocates after [`new`](Self::new).
// With a lookahead of `L` frames and a detector that reads a frame's peaks up to `b` frames after
// it, the signal is delayed by `D = L + b` frames, and three stages turn the targets into the gain.
// A sample-peak limiter reads a peak at its own frame, so `b` is 0 and `D` is `L`:
//
// 1. an envelope that falls to a lower target at once and recovers by a one-pole release;
// 2. the minimum of the envelope over the last `D + 1 - a` frames (a sliding minimum), `a` the first
//    frame after its own at which the detector reads a peak (0 for a sample peak);
// 3. the mean of those minima over the last `L + 1` frames (a moving average), never above the
//    envelope of `L` frames before.
//
// Every minimum the mean reads when a peak plays still has every reading of the peak in its window,
// so the gain is at or under the peak's target there. It falls by the same step each frame, an
// `L + 1`th of the fall, is down as the peak plays (a true-peak limiter a few frames before), then
// recovers, the release smoothed over the same frames. The stages cost a constant time a frame on
// average; a frame in `L + 1` costs `L + 1` additions more. The ceiling guarantee is about samples,
// to `f32` rounding. A true-peak limiter reads a sample louder than `2^100` as `2^100`, on the audio
// path as in its detector, so that the oversampler's sums stay finite.
#[derive(Clone, Debug)]
pub struct Limiter<F: Float> {
    width: ChannelCount,
    rate: SampleRate,
    design: Design<F>,
    /// The delay of the signal, in frames: the lookahead and how late the detector reads.
    delay: usize,
    /// The envelope: `+inf` from [`new`](Self::new) to the first frame.
    envelope: OnePoleState<F>,
    lines: Vec<DelayLine<F>>,
    window: SlidingMinimum<F>,
    ramp: GainRamp<F>,
    /// The least, since the last [`take_deepest`](Self::take_deepest), of the envelope over the
    /// gain a quiet signal gets: 1 for no reduction.
    least: F,
    /// The frames between the first and the last reading of a peak by the detector.
    spread: usize,
    detector: Option<TruePeak<F>>,
    /// Whether an offset of the last call moved a control.
    modulated: bool,
    /// The silent frames processed since the envelope or the settings last moved.
    quiet: usize,
}

impl<F: Float> Limiter<F> {
    /// How far over the ceiling the true peak of a [`true_peak`](Self::true_peak) limiter can read:
    /// 2 dB.
    ///
    /// It holds on noise, tones and spikes, with settings that do not move and a release of at
    /// least [`MIN_RELEASE`](LimiterControls::MIN_RELEASE). The true peak is what the ITU-R
    /// BS.1770-5 Annex 2 meter reads ([`TruePeakMeter`](crate::TruePeakMeter)).
    ///
    /// It is measured, not derived, and it is not a bound on every signal. A signal built to make
    /// the limiter's detector and the meter differ most reads about 3 dB over. Where a limit must
    /// hold for any signal, set the ceiling that much lower.
    // The figure is measured, not derived. The most over 20 million frames of uniform and Gaussian
    // noise at 44.1, 48 and 96 kHz, at the shortest lookahead (one frame) and release, was
    // 1.57 dB; a longer lookahead reads less, 0.76 dB at 240 frames. Part of it is the detector's: a four times oversampled
    // reading under-reads a component at half the sample rate by 0.69 dB (BS.1770-5, Annex 2,
    // Attachment 1: `20 log10 cos(pi f / n)` at `f = 0.5`, `n = 4`).
    //
    // It is not a bound on every signal. The detector's filters are not the meter's, and a signal
    // built sample by sample so that the two differ most reads about 3 dB over. A longer reconstruction
    // than the meter's reads more of what is near half the sample rate: at sixteen times, with 64
    // samples a side, full-scale patterns there read 2.5 dB over. Where a limit must hold for any
    // signal, set the ceiling that much lower.
    pub const TRUE_PEAK_MARGIN: Db = Db::new(2.0);

    /// Creates a limiter of `width` channels at `rate` that looks `lookahead` ahead.
    ///
    /// It limits sample peaks, and it starts at [`LimiterControls::DEFAULT`]. The look-ahead is
    /// rounded up to whole frames.
    ///
    /// It allocates, so do not call it from the audio thread. See [`Limiter`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, lookahead: Lookahead) -> Self {
        let frames = lookahead_frames(lookahead, rate);
        Self::from_parts(width, frames, (0, 0), rate, None)
    }

    /// Creates a limiter that also limits the peaks between samples.
    ///
    /// It measures the level on a copy of the signal oversampled four times. That detector reads a
    /// peak late, so the [`latency`](Self::latency) is the look-ahead and that delay.
    ///
    /// # Errors
    ///
    /// Returns [`FirError`] if the oversampler cannot be built at `rate`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{Limiter, Lookahead};
    /// use tutti_units::SampleRate;
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let plain = Limiter::<f32>::new(ChannelCount::MONO, rate, Lookahead::DEFAULT);
    /// let exact = Limiter::<f32>::true_peak(ChannelCount::MONO, rate, Lookahead::DEFAULT)?;
    /// // The detector's delay comes on top of the look-ahead.
    /// assert!(exact.latency().get() > plain.latency().get());
    /// # Ok::<(), tutti_dsp_fir::FirError>(())
    /// ```
    pub fn true_peak(
        width: ChannelCount,
        rate: SampleRate,
        lookahead: Lookahead,
    ) -> Result<Self, FirError> {
        let plan = Oversampling::new(OversamplingFactor::X4).plan(rate)?;
        // The oversampler's blocks trail the input by `up_delay` base frames, so the peaks of a
        // frame's neighbourhood (one frame either side) are read from `floor(up_delay) - 1` to
        // `ceil(up_delay) + 1` frames after it.
        let up_delay = plan.up_delay();
        let need = up_delay.to_samples_ceil().get() + 1;
        let first = up_delay.to_samples_floor().get().saturating_sub(1);
        let frames = lookahead_frames(lookahead, rate) + need;
        let detector = TruePeak {
            oversampler: plan.oversampler(width, CHUNK_BLOCK),
            clean: vec![F::ZERO; width.count() * CHUNK].into_boxed_slice(),
        };
        Ok(Self::from_parts(
            width,
            frames,
            (first, need),
            rate,
            Some(detector),
        ))
    }

    /// A limiter of a delay of `frames` whose detector reads the peaks at a frame from `early` to
    /// `late` frames after it, `early <= late <= frames`.
    ///
    /// The gain of the frame that entered at `n` is the mean, over `r` frames up to `n + frames`,
    /// of the minima of `w` envelope values each. Every minimum holds every reading of `n`'s peaks
    /// when the last of them starts early enough, `n + frames - w + 1 <= n + early`, and the first
    /// of them ends late enough, `n + frames - r + 1 >= n + late`. The longest ramp and the
    /// shortest hold are `r = frames + 1 - late` and `w = frames + 1 - early`.
    fn from_parts(
        width: ChannelCount,
        frames: usize,
        (early, late): (usize, usize),
        rate: SampleRate,
        detector: Option<TruePeak<F>>,
    ) -> Self {
        let mut limiter = Self {
            width,
            rate,
            design: Design {
                curve: LimiterCurve::new(Db::UNITY, Db::UNITY)
                    .expect("0 dB is finite")
                    .in_float(),
                base_threshold: 0.0,
                base_ceiling: 0.0,
                base_release: LimiterControls::MIN_RELEASE,
                threshold: F::ZERO,
                ceiling: F::ZERO,
                release: OnePole::HOLD,
            },
            delay: frames,
            envelope: OnePoleState::new(F::INFINITY),
            lines: (0..width.count())
                .map(|_| DelayLine::new(Samples::new(frames)))
                .collect(),
            window: SlidingMinimum::new(frames + 1 - early),
            ramp: GainRamp::new(frames + 1 - late),
            least: F::ONE,
            spread: late - early,
            detector,
            modulated: false,
            quiet: 0,
        };
        limiter.retarget_clamped(&LimiterControls::DEFAULT);
        limiter
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns how late the sound comes out, in frames.
    ///
    /// It is the look-ahead, and for a [`true_peak`](Self::true_peak) limiter the detector's delay
    /// too.
    ///
    /// # Panics
    ///
    /// Never: a look-ahead of at most one second and the oversampler's delay are far under `2^32`
    /// frames.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(self.delay)).expect(
            "a lookahead of at most a second and the oversampler's delay are far under 2^32 frames",
        )
    }

    /// Returns how long after the last peak the gain takes to come back, to within `floor`.
    ///
    /// It counts the delay, then the release. `floor` is how close is close enough, usually
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR). The output itself is silent one
    /// [`latency`](Self::latency) after the input.
    ///
    /// A smaller peak takes less time than this figure.
    ///
    /// # Unknown
    ///
    /// It returns [`Tail::Unknown`] after a call in which a signal moved a setting, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// # Examples
    ///
    /// A longer release takes longer:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Limiter, LimiterControls, Lookahead};
    /// # use tutti_units::{Db, SampleRate, Seconds};
    /// # let rate = SampleRate::HZ_48000;
    /// # let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, rate, Lookahead::DEFAULT);
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// let Tail::Finite(short) = limiter.tail(TAIL_FLOOR) else { panic!() };
    /// let slow = LimiterControls { release: Seconds::new(1.0), ..LimiterControls::DEFAULT };
    /// limiter.retarget(&slow).unwrap();
    /// let Tail::Finite(long) = limiter.tail(TAIL_FLOOR) else { panic!() };
    /// assert!(long.get() > short.get());
    /// ```
    // How long after the signal's last peak the gain takes to come within `floor` of where it
    // rests, past the latency: one frame, then the frames the release takes under the moving
    // average. The average of an envelope that recovers by `decay` a
    // frame, over `r` frames, is `M = (1 / r) sum decay^-j, j < r` times as far from rest as the
    // envelope under its newest frame, so it takes `ceil(ln(floor / M) / ln(decay))` frames and one
    // more, and never more than `r - 1` frames past what the envelope alone takes (see
    // [`Dynamics::tail`](crate::Dynamics::tail)). [`TAIL_FLOOR`] is the usual `floor`. A true-peak
    // limiter reads a peak over a few frames, which the figure adds.
    //
    // A gain that has to fall takes no time beyond the ramp ahead of the peak, which is within the
    // latency. The latency itself is not counted, as no tail counts it. The distance is the
    // gain's, at the moment of the peak, from its rest; a smaller peak takes less. The figure is for offsets of zero: after a call in which an offset moved a control
    // ([`LimiterSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    // [`reset`](Self::reset), since the offsets set the release frame by frame. The tail is of the
    // gain and not of the output, which is silent [`latency`](Self::latency) frames after the signal
    // is.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated {
            return Tail::Unknown;
        }
        let ahead = 1;
        let alone = pole_tail(self.design.release, floor);
        let decay: f64 = self.design.release.decay().into();
        let length = self.ramp.length();
        // `M` in dB, from its closed form `decay^-(r - 1) (1 - decay^r) / (r (1 - decay))`, whose
        // powers are taken as logarithms so a short release over a long ramp stays finite.
        let spread_db = if decay > 0.0 && decay < 1.0 {
            let r = length as f64;
            let sum = (1.0 - Real::powf(decay, r)) / (r * (1.0 - decay));
            20.0 * (Real::log10(sum) - (r - 1.0) * Real::log10(decay))
        } else {
            0.0
        };
        let averaged = pole_tail(self.design.release, Db::new(floor.get() - spread_db));
        match (alone.samples(), averaged.samples()) {
            (Some(alone), Some(averaged)) => {
                let release = (averaged.get() + self.spread).min(alone.get() + length - 1);
                ramp_tail(Samples::new(ahead + release))
            }
            _ => ramp_tail(Samples::new(ahead)).then(alone),
        }
    }

    /// Moves the limiter on by `frames` of silence without processing them.
    ///
    /// Call it only when the tail has run out. It puts the delay lines and the gain where that
    /// silence leaves them, so [`is_at_rest`](Self::is_at_rest) is `true` after it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{Limiter, Lookahead};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, rate, Lookahead::DEFAULT);
    /// limiter.advance(Samples::new(48_000));
    /// assert!(limiter.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO || self.is_at_rest() {
            return;
        }
        for line in &mut self.lines {
            line.reset();
        }
        self.ramp.clear();
        if let Some(detector) = &mut self.detector {
            detector.oversampler.reset();
        }
        if self.envelope.get() != F::INFINITY {
            self.rest();
        }
        self.modulated = false;
        self.quiet = usize::MAX;
    }

    /// Empties the delay and puts the gain where silence would leave it.
    ///
    /// The gain rests where a quiet sound puts it under the settings now. A limiter that has
    /// processed nothing stays as [`new`](Self::new) made it, and rests at the settings of its
    /// first frame.
    ///
    /// Settings changed after it are reached as after any silence. It does not allocate.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
        self.ramp.clear();
        if let Some(detector) = &mut self.detector {
            detector.oversampler.reset();
        }
        if self.envelope.get() != F::INFINITY {
            self.rest();
        }
        self.least = F::ONE;
        self.modulated = false;
        self.quiet = usize::MAX;
    }

    /// Returns `true` if more silence would change nothing: the delay holds only silence and the
    /// gain has stopped moving.
    ///
    /// It is for frames with no per-frame changes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{Limiter, Lookahead};
    /// use tutti_units::SampleRate;
    ///
    /// let limiter = Limiter::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Lookahead::DEFAULT);
    /// assert!(limiter.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        if self.modulated || !self.lines.iter().all(DelayLine::is_at_rest) {
            return false;
        }
        // Nothing processed yet.
        if self.envelope.get() == F::INFINITY {
            return true;
        }
        let mut envelope = self.envelope;
        self.design
            .release
            .step(&mut envelope, self.design.curve.below());
        // Every window of the delay and the average has been over the gain as it stands.
        envelope == self.envelope && self.quiet > self.delay + self.ramp.length()
    }

    /// Returns the deepest cut since the last call, in dB and at least 0, and clears it.
    ///
    /// It is measured against the gain a quiet sound gets, so 0 dB is no limiting. Call it once per
    /// screen refresh to drive a gain meter.
    ///
    /// A peak is counted as it enters, [`latency`](Self::latency) frames before it plays. After the
    /// drive (`ceiling - threshold`) rises, the gain reads as cut until it catches up.
    ///
    /// # Examples
    ///
    /// A signal 6 dB over the ceiling is cut by 6 dB, once:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_dynamics::{Limiter, LimiterControls, LimiterSignals, Lookahead};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_units::{Db, SampleRate};
    ///
    /// let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Lookahead::DEFAULT);
    /// limiter.retarget(&LimiterControls { threshold: Db::new(0.0), ceiling: Db::new(0.0), ..LimiterControls::DEFAULT }).unwrap();
    /// let input = [2.0f32; 64]; // 6 dB over the ceiling
    /// let mut output = [0.0f32; 64];
    /// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    /// let zeros = [0.0f32; 64];
    /// let still = Modulation { law: Offset::Linear, frames: &zeros };
    /// limiter.process(LimiterSignals { threshold: still, ceiling: still, release: still }, &mut block).unwrap();
    /// assert!((limiter.take_deepest().get() - 6.02).abs() < 0.01);
    /// assert_eq!(limiter.take_deepest(), Db::new(0.0));
    /// ```
    pub fn take_deepest(&mut self) -> Db {
        let least = core::mem::replace(&mut self.least, F::ONE);
        Db::new(0.0 - level_db(least).into())
    }

    /// Changes the settings.
    ///
    /// The curve and the release take effect at once. It does not allocate.
    ///
    /// [`retarget_clamped`](Self::retarget_clamped) moves bad values into range instead of refusing
    /// them.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] if the threshold, ceiling or release is not finite.
    /// Returns [`ControlsError::OutOfRange`] if the threshold is past
    /// [`MAX_THRESHOLD`](crate::MAX_THRESHOLD) either way or the release is under
    /// [`MIN_RELEASE`](LimiterControls::MIN_RELEASE). Nothing changes then.
    ///
    /// # Examples
    ///
    /// A release shorter than 1 ms is refused:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Limiter, LimiterControls, Lookahead};
    /// # use tutti_units::{Db, SampleRate, Seconds};
    /// # let rate = SampleRate::HZ_48000;
    /// # let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, rate, Lookahead::DEFAULT);
    /// let fast = LimiterControls { release: Seconds::new(0.0001), ..LimiterControls::DEFAULT };
    /// assert!(limiter.retarget(&fast).is_err());
    /// ```
    pub fn retarget(&mut self, controls: &LimiterControls) -> Result<(), ControlsError> {
        let curve = LimiterCurve::new(controls.threshold, controls.ceiling)?;
        within(
            "release",
            controls.release.get(),
            LimiterControls::MIN_RELEASE.get(),
            f64::MAX,
            "at least 1 ms",
        )?;
        self.adopt(
            curve,
            controls.threshold,
            controls.ceiling,
            controls.release,
        );
        Ok(())
    }

    /// Changes the settings, moving a bad value into range instead of refusing it.
    ///
    /// A NaN threshold or ceiling is 0 dB, and a ceiling that is not finite goes to the largest or
    /// smallest finite level. A short or NaN release is the shortest one, and an infinite one the
    /// longest finite. Good settings act as with [`retarget`](Self::retarget).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Limiter, LimiterControls, Lookahead};
    /// # use tutti_units::{Db, SampleRate, Seconds};
    /// # let rate = SampleRate::HZ_48000;
    /// # let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, rate, Lookahead::DEFAULT);
    /// let fast = LimiterControls { release: Seconds::new(f64::NAN), ..LimiterControls::DEFAULT };
    /// limiter.retarget_clamped(&fast); // the release reads as 1 ms
    /// ```
    pub fn retarget_clamped(&mut self, controls: &LimiterControls) {
        let (threshold, ceiling) =
            LimiterCurve::clamped_levels(controls.threshold, controls.ceiling);
        let release = controls.release.get();
        let release = if release >= LimiterControls::MIN_RELEASE.get() {
            release.min(f64::MAX)
        } else {
            LimiterControls::MIN_RELEASE.get()
        };
        self.adopt(
            LimiterCurve::clamped(threshold, ceiling),
            threshold,
            ceiling,
            Seconds::new(release),
        );
    }

    /// Takes the controls whose curve is `curve`, whose threshold and ceiling are in range, and
    /// whose release is at least [`MIN_RELEASE`](LimiterControls::MIN_RELEASE).
    fn adopt(&mut self, curve: LimiterCurve, threshold: Db, ceiling: Db, release: Seconds) {
        let design = &self.design;
        if (
            design.base_threshold,
            design.base_ceiling,
            design.base_release,
        ) != (threshold.get(), ceiling.get(), release)
        {
            self.quiet = 0;
        }
        self.design = Design {
            curve: curve.in_float(),
            base_threshold: threshold.get(),
            base_ceiling: ceiling.get(),
            base_release: release,
            threshold: F::from_unit(threshold),
            ceiling: F::from_unit(ceiling),
            release: OnePole::from_time_constant(Some(release), self.rate),
        };
    }

    /// The target gain for a `peak` with the controls moved by the offsets of frame `i`, and the
    /// gain a quiet signal gets under the same controls: the set curve's where neither the
    /// threshold nor the ceiling moves.
    #[inline]
    fn target_gain(&self, signals: &LimiterSignals<'_, F>, i: usize, peak: F) -> (F, F) {
        let d = &self.design;
        let level = SIGNAL_DB_LIMIT;
        let threshold = moved(&signals.threshold, d.base_threshold, i, -level, level);
        let ceiling = moved(&signals.ceiling, d.base_ceiling, i, -level, level);
        if threshold.is_none() && ceiling.is_none() {
            return (d.curve.gain(peak), d.curve.below());
        }
        let limit = F::from_design(SIGNAL_DB_LIMIT);
        let threshold = threshold.map_or(d.threshold, F::from_design);
        let ceiling = ceiling.map_or_else(|| d.ceiling.min(limit), F::from_design);
        let peak_db = level_db(peak);
        let rest = db_to_gain(ceiling - threshold);
        if peak_db > threshold {
            (db_to_gain(ceiling - peak_db), rest)
        } else {
            (rest, rest)
        }
    }

    /// Puts the envelope and the window where silence that never ended leaves them under the set
    /// controls: at the gain a quiet signal gets. The average needs no such start: what it holds
    /// until `L + 1` new frames have passed scales only the silence in the empty delay.
    fn rest(&mut self) {
        let rest = self.design.curve.below();
        self.envelope = OnePoleState::new(rest);
        self.window.clear();
        self.window.push(rest);
    }

    /// One frame of the envelope toward `target` with the release `pole`, under the gain `rest` of
    /// a quiet signal, and the gain of the frame that leaves the delay now.
    #[inline]
    fn gain_frame(&mut self, (target, rest): (F, F), pole: OnePole<F>) -> F {
        // The instant attack.
        if target < self.envelope.get() {
            self.envelope = OnePoleState::new(target);
        } else {
            pole.step(&mut self.envelope, target);
        }
        let envelope = self.envelope.get();
        // A `rest` of 0 leaves a NaN or an infinity here, which `min` passes over.
        self.least = self.least.min(envelope / rest);
        self.ramp.push(self.window.push(envelope), envelope)
    }

    /// Turns the block's input into its output, delayed and scaled by one gain.
    ///
    /// `signals` moves the settings frame by frame ([`LimiterSignals`]). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the limiter's width or a signal is
    /// shorter than the block. Nothing is processed then.
    ///
    /// See [`Limiter`] for an example.
    pub fn process(
        &mut self,
        signals: LimiterSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        signals.check(block.frames())?;
        self.modulated = !signals.is_zero(block.frames());
        // A new limiter rests at the controls set by now, its first frame.
        if self.envelope.get() == F::INFINITY && block.frames() != Samples::ZERO {
            self.rest();
        }
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let mut release = DrivenPole::new(
            self.design.release,
            self.design.base_release,
            LimiterControls::MIN_RELEASE,
            self.rate,
        );
        let mut levels = [F::ZERO; CHUNK];
        // The loudest a delayed sample leaves at: what its detector reads it as at most.
        let loudest = match self.detector {
            Some(_) => F::from_design(LOUDEST_INPUT),
            None => largest_level::<F>(),
        };
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(CHUNK);
            let end = start + n;
            let peaks = &mut levels[..n];

            // The linked peak: the loudest channel at each frame, or at each frame's group of
            // oversampled samples.
            match &mut self.detector {
                None => {
                    peaks.fill(F::ZERO);
                    for plane in input.iter() {
                        for (p, &x) in peaks.iter_mut().zip(&plane[start..end]) {
                            *p = p.max(level(x));
                        }
                    }
                }
                Some(detector) => group_peaks(detector, &input.slice(start..end), peaks),
            }

            let silent = peaks.iter().all(|&peak| peak == F::ZERO);
            let before = self.envelope;

            // The recursive half: the envelope, the sliding minimum and the ramp, one frame at a
            // time.
            if self.modulated {
                for (k, g) in peaks.iter_mut().enumerate() {
                    let i = start + k;
                    let target = self.target_gain(&signals, i, *g);
                    let pole = release.pole_at(&signals.release, i);
                    *g = self.gain_frame(target, pole);
                }
            } else {
                for g in peaks.iter_mut() {
                    let curve = self.design.curve;
                    let target = (curve.gain(*g), curve.below());
                    *g = self.gain_frame(target, self.design.release);
                }
            }

            // The envelope moves one way over silence, so the same at both ends is the same all
            // along.
            self.quiet = if silent && self.envelope == before {
                self.quiet.saturating_add(n)
            } else {
                0
            };

            for (c, line) in self.lines.iter_mut().enumerate() {
                let xs = &input.plane(c)[start..end];
                let ys = &mut output.plane_mut(c)[start..end];
                for ((y, &x), &g) in ys.iter_mut().zip(xs).zip(peaks.iter()) {
                    line.push(x);
                    let d = line.read_whole(Samples::new(self.delay));
                    // A NaN stays NaN, and a louder sample than the detector reads is limited to
                    // the level it read it at, so its product with the gain (a ceiling over that level, or 0)
                    // is finite and not `inf * 0`.
                    *y = if d.is_nan() {
                        d + d
                    } else {
                        d.clamp(-loudest, loudest) * g
                    };
                }
            }
            start = end;
        }
        Ok(())
    }
}

/// The block the true-peak oversampler is prepared for: one chunk.
const CHUNK_BLOCK: MaxBlock = match MaxBlock::new(Samples::new(CHUNK)) {
    Some(block) => block,
    None => panic!("a chunk is a block"),
};

/// The delay of `lookahead` at `rate`, in whole frames: at least 1, at most one second.
fn lookahead_frames(lookahead: Lookahead, rate: SampleRate) -> usize {
    lookahead.get().to_samples_ceil(rate).get().max(1)
}

/// The loudest point of each frame's group of four oversampled samples, over the channels, into
/// `peaks` (one a frame of `input`). The input is cleaned first: a NaN reads as 0 and a magnitude
/// is limited to `2^100`, so the oversampler's recursion cannot be poisoned.
fn group_peaks<F: Float>(detector: &mut TruePeak<F>, input: &Planes<'_, F>, peaks: &mut [F]) {
    let n = peaks.len();
    let limit = F::from_design(LOUDEST_INPUT);
    for (c, plane) in input.iter().enumerate() {
        for (clean, &x) in detector.clean[c * n..(c + 1) * n].iter_mut().zip(plane) {
            *clean = if x.is_nan() {
                F::ZERO
            } else {
                x.clamp(-limit, limit)
            };
        }
    }
    peaks.fill(F::ZERO);
    let clean = Planes::new(
        &detector.clean[..input.channels().count() * n],
        input.channels(),
    );
    // A chunk is at most `CHUNK` frames, the `max_block` the oversampler is built for, and the
    // width is the oversampler's.
    let (Ok(clean), true) = (clean, n <= CHUNK) else {
        debug_assert!(
            false,
            "the chunk is a planar view of the oversampler's width"
        );
        return;
    };
    let uploaded = detector.oversampler.upsample(&clean);
    debug_assert!(uploaded.is_ok(), "the chunk fits the oversampler");
    let (high, _) = detector.oversampler.oversampled();
    for plane in high.iter() {
        let (groups, _) = plane.as_chunks::<4>();
        for (p, group) in peaks.iter_mut().zip(groups) {
            *p = group.iter().fold(*p, |peak, &x| peak.max(level(x)));
        }
    }
}

impl<F: Float> StatefulProcessor for Limiter<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
