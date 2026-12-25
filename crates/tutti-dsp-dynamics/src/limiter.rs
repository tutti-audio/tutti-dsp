use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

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

/// How far a [`Limiter`] looks ahead: above 0 and at most one second.
///
/// The limiter starts turning the gain down this far ahead of a peak, so the attack is a linear ramp
/// over the lookahead and not a click. [`new`](Self::new) refuses anything else and never clamps.
///
/// # Examples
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

/// The controls of a [`Limiter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LimiterControls {
    /// The level above which the gain falls. A signal under it is moved by the drive,
    /// `ceiling - threshold` (see [`LimiterCurve`]).
    pub threshold: Db,
    /// The level a peak is limited to: the output never exceeds it.
    pub ceiling: Db,
    /// The time constant of the gain's recovery after a peak, at least
    /// [`MIN_RELEASE`](Self::MIN_RELEASE). There is no attack time: the gain falls along a linear
    /// ramp over the lookahead, and the same ramp smooths the start of the recovery.
    pub release: Seconds,
}

impl LimiterControls {
    /// The shortest release: 1 ms.
    pub const MIN_RELEASE: Seconds = Seconds::new(0.001);

    /// A limiter at -6 dB threshold, -0.3 dB ceiling and a 100 ms release.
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

/// The per-frame offsets a [`Limiter`] adds to its controls, in the audio's float. All three are
/// required: a control that nothing drives takes a signal of zeros, which leaves the control's value
/// as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](Limiter::process) refuses a shorter one and renders nothing.
///
/// Each frame's offset is added by its law to the control's value and the sum is clamped into the
/// control's domain. An offset is never smoothed. A frame that is not finite, or whose result is not
/// finite, is an offset of 0.
///
/// The offsets are of the frame that enters the detector, `latency` frames before it plays. A
/// ceiling or threshold that falls is reached along the limiter's ramp by the time that frame plays,
/// as the gain of a peak is.
#[derive(Clone, Copy, Debug)]
pub struct LimiterSignals<'a, F> {
    /// The offset of the threshold, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it). A moved threshold is clamped into 300 dB either way.
    pub threshold: Modulation<'a, F>,
    /// The offset of the ceiling, in dB, as for `threshold`: a moved ceiling is clamped into 300 dB
    /// either way.
    pub ceiling: Modulation<'a, F>,
    /// The offset of the release time constant, in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves), as
    /// [`DynamicsSignals::attack`](crate::DynamicsSignals::attack). The sum is clamped to
    /// [`MIN_RELEASE`](LimiterControls::MIN_RELEASE) or more.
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

/// A lookahead peak limiter of any width: one gain from the loudest channel's peak, applied to every
/// channel, that holds the output under the ceiling.
///
/// The peak of each frame becomes a target gain by the limiter's curve ([`LimiterCurve`]). With a
/// lookahead of `L` frames and a detector that reads a frame's peaks up to `b` frames after it, the
/// signal is delayed by `D = L + b` frames, and three stages turn the targets into the gain. A
/// sample-peak limiter reads a peak at its own frame, so `b` is 0 and `D` is `L`:
///
/// 1. an envelope that falls to a lower target at once and recovers by a one-pole release;
/// 2. the **minimum** of the envelope over the last `D + 1 - a` frames (a sliding minimum), `a` the
///    first frame after its own at which the detector reads a peak (0 for a sample peak);
/// 3. the **mean** of those minima over the last `L + 1` frames (a moving average), never above the
///    envelope of `L` frames before.
///
/// Every minimum the mean reads when a peak plays still has every reading of the peak in its window,
/// so the gain is at or under the peak's target there. It falls by the same step each frame, an
/// `L + 1`th of the fall, is down as the peak plays (a true-peak limiter a few frames before), then
/// recovers, the release smoothed over the same frames. This is a peak hold smoothed by an FIR filter whose weights are not negative and sum to 1
/// (P. Hämäläinen, "Smoothing of the Control Signal without Clipped Output in Digital Peak
/// Limiters", DAFx-02; G. Luff, "Designing a straightforward limiter", 2022). The stages cost a
/// constant time a frame on average; a frame in `L + 1` costs `L + 1` additions more. The gain is
/// linked, so the stereo image does not move.
///
/// The ceiling is a guarantee about *samples*: after the lookahead, no output sample is over the
/// ceiling to `f32` rounding, at any input. [`Limiter::true_peak`] reads a sample louder than `2^100`
/// (600 dB over full scale) as `2^100`, on the audio path as in its detector, so that the
/// oversampler's sums stay finite. It also limits the peaks between samples: it
/// measures the level on a copy of the signal oversampled four times
/// ([`Oversampler`]). On noise, tones and spikes the true
/// peak of the output is then at most [`TRUE_PEAK_MARGIN`](Self::TRUE_PEAK_MARGIN) (2 dB) above the
/// ceiling; it is a measured figure, and that constant says what reads more.
///
/// A new ceiling or threshold ([`retarget`](Self::retarget)) applies to the frames that enter the
/// detector after the call; the frames already in the delay keep their targets while the gain ramps.
///
/// The latency is `D` ([`latency`](Self::latency)). The output is silent that long after the signal
/// is, but the gain
/// keeps recovering after a peak, and [`tail`](Self::tail) says for how long.
///
/// A NaN input sample reads as quiet and comes out as NaN. An infinite one is limited to `f32::MAX`
/// (`2^100` by a true-peak limiter) and comes out finite, and the gain it asks for (about `1e-38`,
/// or `1e-30`) recovers as any limiter gain
/// does, with the release's time constant: within 1 % in five of them once the sliding window and
/// the moving average have let it go. Nothing latches. Nothing allocates after construction.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{Limiter, LimiterControls, LimiterSignals, Lookahead};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Db, SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let mut limiter = Limiter::<f32>::new(ChannelCount::MONO, rate, Lookahead::new(Seconds::new(0.001)).unwrap());
/// limiter.retarget(&LimiterControls { threshold: Db::new(-6.0), ceiling: Db::new(-1.0), ..LimiterControls::DEFAULT }).unwrap();
///
/// let input = [4.0f32; 256]; // 12 dB over full scale
/// let mut output = [0.0f32; 256];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing drives the controls.
/// let zeros = [0.0f32; 256];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = LimiterSignals { threshold: still, ceiling: still, release: still };
/// limiter.process(signals, &mut block).unwrap();
/// let ceiling = 10f32.powf(-1.0 / 20.0);
/// assert!(output.iter().all(|y| y.abs() <= ceiling * (1.0 + 2.0 * f32::EPSILON)));
/// ```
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
}

impl<F: Float> Limiter<F> {
    /// How far over the ceiling the true peak of a [`true_peak`](Self::true_peak) limiter's output
    /// reads: at most 2 dB on noise, tones and spikes, as the meter of ITU-R BS.1770-5 Annex 2 reads
    /// it ([`TruePeakMeter`](crate::TruePeakMeter)), with controls that do not move and a release of
    /// [`MIN_RELEASE`](LimiterControls::MIN_RELEASE) or more.
    ///
    /// The figure is measured, not derived. The most over 20 million frames of uniform and Gaussian
    /// noise at 44.1, 48 and 96 kHz, at the shortest lookahead (one frame) and release, was
    /// 1.57 dB; a longer lookahead reads less, 0.76 dB at 240 frames. Part of it is the detector's: a four times oversampled
    /// reading under-reads a component at half the sample rate by 0.69 dB (BS.1770-5, Annex 2,
    /// Attachment 1: `20 log10 cos(pi f / n)` at `f = 0.5`, `n = 4`).
    ///
    /// It is not a bound on every signal. The detector's filters are not the meter's, and a signal
    /// built sample by sample so that the two differ most reads about 3 dB over. A longer reconstruction
    /// than the meter's reads more of what is near half the sample rate: at sixteen times, with 64
    /// samples a side, full-scale patterns there read 2.5 dB over. Where a limit must hold for any
    /// signal, set the ceiling that much lower.
    pub const TRUE_PEAK_MARGIN: Db = Db::new(2.0);

    /// A sample-peak limiter of `width` channels at `rate`, looking `lookahead` ahead (rounded up
    /// to whole frames), at [`LimiterControls::DEFAULT`]. Allocates. Do not call it from the
    /// audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, lookahead: Lookahead) -> Self {
        let frames = lookahead_frames(lookahead, rate);
        Self::from_parts(width, frames, (0, 0), rate, None)
    }

    /// A true-peak limiter: the detector oversamples four times, so the ceiling holds between the
    /// samples too (see the type's documentation). The oversampler reads a peak late, and
    /// [`latency`](Self::latency) is `lookahead` and that.
    ///
    /// # Errors
    ///
    /// [`FirError`] when the oversampler cannot be designed at `rate`.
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
    /// // The detector's delay comes on top of the lookahead.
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
    /// The gain of the frame that entered at `n` is the mean, over `r` frames up to `n + frames`, of
    /// the minima of `w` envelope values each. Every minimum holds every reading of `n`'s peaks
    /// when the last of them starts early enough, `n + frames - w + 1 <= n + early`, and the first of
    /// them ends late enough, `n + frames - r + 1 >= n + late`. The longest ramp and the shortest
    /// hold are `r = frames + 1 - late` and `w = frames + 1 - early`.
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
        };
        limiter.retarget_clamped(&LimiterControls::DEFAULT);
        limiter
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// The delay of the signal, in whole frames: the lookahead, and for a
    /// [`true_peak`](Self::true_peak) limiter how late its detector reads a peak besides.
    ///
    /// # Panics
    ///
    /// Never: a lookahead of at most one second and the oversampler's delay are far under
    /// `2^32 - 1` frames.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(self.delay)).expect(
            "a lookahead of at most a second and the oversampler's delay are far under 2^32 frames",
        )
    }

    /// How long after the signal's last peak the gain takes to come within `floor` of where it
    /// rests, counted as the delay line's length and one frame, then the frames the
    /// release takes under the moving average. The average of an envelope that recovers by `decay` a
    /// frame, over `r` frames, is `M = (1 / r) sum decay^-j, j < r` times as far from rest as the
    /// envelope under its newest frame, so it takes `ceil(ln(floor / M) / ln(decay))` frames and one
    /// more, and never more than `r - 1` frames past what the envelope alone takes (see
    /// [`Dynamics::tail`](crate::Dynamics::tail)). [`TAIL_FLOOR`] is the usual `floor`. A true-peak
    /// limiter reads a peak over a few frames, which the figure adds.
    ///
    /// A gain that has to fall takes no time beyond the ramp ahead of the peak, which is within the
    /// latency. The distance is the gain's, at the moment of the peak, from its rest; a smaller peak
    /// takes less. The figure is for offsets of zero: after a call in which an offset moved a control
    /// ([`LimiterSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    /// [`reset`](Self::reset), since the offsets set the release frame by frame. The tail is of the
    /// gain and not of the output, which is silent [`latency`](Self::latency) frames after the signal
    /// is.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated {
            return Tail::Unknown;
        }
        let ahead = self.delay + 1;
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

    /// Back to silence: the delay lines empty and the gain at rest, where silence that never ended
    /// would leave it under the controls set now: the gain a quiet signal gets. Controls set after
    /// the call, and offsets, are reached from there as after any silence, so a limiter reset in a
    /// silence plays as one that ran through it, to within what its [`tail`](Self::tail) leaves. A
    /// limiter that has processed no frame stays as [`new`](Self::new) made it: it rests at the
    /// controls set when its first frame comes. Allocates nothing.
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
    }

    /// The deepest the gain has been under the gain a quiet signal gets (the drive) since the last
    /// call (or since [`reset`](Self::reset)), in dB and at least 0; 0 dB is none. Reading it
    /// clears it, so call it once per display refresh to drive a gain meter, as
    /// [`Dynamics::take_deepest`](crate::Dynamics::take_deepest). Allocates nothing.
    ///
    /// It is read in the detector, so a peak is counted when it enters,
    /// [`latency`](Self::latency) frames before it plays; the ramp takes the gain that far down by
    /// the time the peak plays. A frame's drive is that of its own controls, offsets included, so
    /// a moved threshold or ceiling is not itself a reduction. After the drive rises the gain
    /// follows by the release, and reads as reduced until it arrives.
    ///
    /// # Examples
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

    /// Takes `controls`: the curve and the release take effect at once. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold, ceiling or release that is not finite,
    /// [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`](crate::MAX_THRESHOLD)) and for a release under
    /// [`MIN_RELEASE`](LimiterControls::MIN_RELEASE). Nothing changes when a control is refused.
    /// [`retarget_clamped`](Self::retarget_clamped) moves the controls into their ranges instead
    /// of refusing them.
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

    /// As [`retarget`](Self::retarget) with the threshold moved into 400 dB either way
    /// ([`MAX_THRESHOLD`](crate::MAX_THRESHOLD)), a ceiling that is not finite to the largest or
    /// smallest finite level and the release to [`MIN_RELEASE`](LimiterControls::MIN_RELEASE) or
    /// more (an infinite release reads as the longest finite one), so no controls are refused. A
    /// threshold or ceiling that is NaN reads as 0 dB and a release that is NaN as the shortest.
    /// Controls that [`retarget`](Self::retarget) accepts take effect as they do there. Allocates
    /// nothing.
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

    /// Runs the block's input into its output, delayed by the lookahead and scaled by one gain.
    /// `signals` offset the threshold, the ceiling and the release frame by frame
    /// ([`LimiterSignals`]). A call whose offsets are all zero reads no signal. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the limiter's width or a signal is shorter
    /// than the block. Nothing is processed then.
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

#[cfg(test)]
mod tests;
