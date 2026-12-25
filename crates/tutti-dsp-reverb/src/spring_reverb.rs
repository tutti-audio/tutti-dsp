use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, DelayLine, loop_gain};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::{OnePole, OnePoleState, Pole};
use tutti_units::{
    AllPassCoefficient, Db, Feedback, Hz, Latency, Mix, PerTripDecay, Real, SampleRate, Samples,
    Seconds, Tail, Unit,
};

use crate::absorption::{check_decay, clamp_decay};
use crate::chunk::{CHUNK, Chunks, ramp_chunks};
use crate::loop_bound::{Loop, frames_to};
use crate::{Absorption, AbsorptionError, Fdn, Line, Matrix, MaxDecay, Network, Stage};

/// The stretched unit delay `K` of every all-pass, in frames.
const STRETCH: NonZeroUsize = NonZeroUsize::new(4).unwrap();
/// The all-pass coefficient of the low cascade at full dispersion.
const LOW_COEFFICIENT: f64 = 0.6;
/// The all-pass coefficient of the high cascade at full dispersion.
const HIGH_COEFFICIENT: f64 = 0.3;
/// The lowest tone cutoff.
const MIN_TONE: Hz = Hz::new(20.0);

/// The number of all-passes in each cascade of a [`SpringLayout`]: from 1 to 512. The more, the longer
/// and the more audible the chirp.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::StageCount;
///
/// assert_eq!(StageCount::new(60).map(StageCount::get), Some(60));
/// assert_eq!(StageCount::new(0), None);
/// assert_eq!(StageCount::new(513), None);
/// assert_eq!(StageCount::MAX.get(), 512);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(
    what = "from 1 to 512",
    valid = |raw| raw >= 1 && raw <= 512
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct StageCount(usize);

impl StageCount {
    /// The most stages in a cascade, 512.
    pub const MAX: Self = Self(512);
}

/// The loop delay of a [`SpringLayout`], from 5 ms to 1 s: the time between a spring's echoes, before
/// the chirp's own delay.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::SpringLength;
/// use tutti_units::Seconds;
///
/// assert!(SpringLength::new(Seconds::new(0.04)).is_some());
/// assert_eq!(SpringLength::new(Seconds::new(0.004)), None);
/// assert_eq!(SpringLength::new(Seconds::new(1.5)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "from 5 ms to 1 s",
    valid = |raw| raw.get() >= 0.005 && raw.get() <= 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SpringLength(Seconds);

/// Why a [`SpringReverb`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SpringError {
    /// The reverb has no channel.
    #[error("the reverb has no channel")]
    Width,
}

/// Why a [`SpringReverb`] cannot take its controls.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SpringControlError {
    /// The decay time is not above zero.
    #[error(transparent)]
    Decay(#[from] AbsorptionError),
    /// The tone is not a finite frequency.
    #[error("the tone {0:?} is not finite")]
    Tone(Hz),
}

/// What a [`SpringReverb`] is built to: fixed at construction, since it sets the lines.
///
/// [`DEFAULT`](Self::DEFAULT) is the starting point and the `with_*` methods change one setting each.
///
/// # Examples
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_reverb::{SpringLayout, SpringLength, StageCount};
/// use tutti_units::Seconds;
///
/// let layout = SpringLayout::DEFAULT
///     .with_width(ChannelCount::MONO)
///     .with_stages(StageCount::new(60).unwrap())
///     .with_length(SpringLength::new(Seconds::new(0.05)).unwrap());
/// assert_eq!(layout.stages().get(), 60);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpringLayout {
    width: ChannelCount,
    stages: StageCount,
    length: SpringLength,
    max_decay: MaxDecay,
}

impl SpringLayout {
    /// Forty stages and a loop of 40 ms on two channels.
    pub const DEFAULT: Self = Self {
        width: ChannelCount::STEREO,
        stages: StageCount(40),
        length: SpringLength(Seconds::new(0.04)),
        max_decay: MaxDecay::DEFAULT,
    };

    /// Returns the layout with `width` channels, each a spring of its own.
    #[must_use]
    pub const fn with_width(mut self, width: ChannelCount) -> Self {
        self.width = width;
        self
    }

    /// Returns the layout with `stages` all-passes in each cascade.
    #[must_use]
    pub const fn with_stages(mut self, stages: StageCount) -> Self {
        self.stages = stages;
        self
    }

    /// Returns the layout with a loop delay of `length`: the time between a spring's echoes, before
    /// the chirp's own delay. At least one chunk of 32 frames, whatever the rate.
    #[must_use]
    pub const fn with_length(mut self, length: SpringLength) -> Self {
        self.length = length;
        self
    }

    /// Returns the layout with `max_decay` as the longest decay the controls may ask for.
    #[must_use]
    pub const fn with_max_decay(mut self, max_decay: MaxDecay) -> Self {
        self.max_decay = max_decay;
        self
    }

    /// Returns the number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the number of all-passes in each cascade.
    #[must_use]
    pub const fn stages(&self) -> StageCount {
        self.stages
    }

    /// Returns the loop delay.
    #[must_use]
    pub const fn length(&self) -> SpringLength {
        self.length
    }

    /// Returns the longest decay the controls may ask for.
    #[must_use]
    pub const fn max_decay(&self) -> MaxDecay {
        self.max_decay
    }
}

impl Default for SpringLayout {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What a [`SpringReverb`] is told.
///
/// With the `serde` feature the controls save as their fields, a `decay` of `None` as `null`; a
/// field that is missing is an error, not `None`. A read keeps each field as written: the
/// reverb's `retarget` refuses a value it cannot take and `retarget_clamped` moves it into range.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpringControls {
    /// The reverberation time of the slowest trip (the loop delay, the chirp's delay at DC and the
    /// tone's): from 50 ms to the layout's [`MaxDecay`], clamped to them; `None` for no limit, which is the layout's [`MaxDecay`]. A loop that cannot hold it (its
    /// gain is clamped at the [`Feedback`] ceiling) rings at that ceiling.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// The cutoff of the loop's one-pole low-pass, clamped to 20 Hz; at or above Nyquist it is no filter.
    pub tone: Hz,
    /// How far the chirp is dispersed: 0 is a plain delay and 1 the coefficients of 0.6 for the low
    /// cascade and 0.3 for the high one.
    pub dispersion: Mix,
}

impl SpringControls {
    /// A decay of 2 s, a 4 kHz tone and full dispersion.
    pub const DEFAULT: Self = Self {
        decay: Some(Seconds::new(2.0)),
        tone: Hz::new(4_000.0),
        dispersion: Mix::WET,
    };
}

impl Default for SpringControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One channel's spring: the loop's line, its two cascades and the tone's state.
#[derive(Clone, Debug)]
struct Spring<F> {
    line: DelayLine<F>,
    low: Box<[AllPassFilter<F>]>,
    high: Box<[AllPassFilter<F>]>,
    tone: OnePoleState<F>,
}

/// The longest decay, darkest tone (as its pole) and most dispersion a frame has run since the
/// springs were last found silent: what they hold was fed round at up to these.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    decay: f64,
    pole: f64,
    dispersion: f64,
}

/// A spring reverb: echoes that arrive as a chirp, the highs before the lows, as in a real spring.
///
/// After Valimaki, Parker and Abel, "Parametric spring reverberation effect", *Journal of the
/// Audio Engineering Society* 58(7/8), 2010: a signal goes round a loop of a delay of `N` frames, a
/// pair of cascades of `M` first-order all-passes whose unit delay is stretched to `K = 4` frames,
/// `A(z) = (z^-K - g) / (1 - g z^-K)`, and a one-pole low-pass (the tone). A spring carries a pulse as
/// a chirp, its high frequencies faster than its low ones: each all-pass has the group delay
/// `K (1 - g^2) / (1 + g^2 - 2 g cos(w K))` frames at `w`, for `g > 0` greatest at DC,
/// `K (1 + g) / (1 - g)`, and least at `w K = pi`, `K (1 - g) / (1 + g)`, so the lows arrive later.
/// Two cascades of the same `M` and `K` run side by side, the low at the coefficient `0.6` scaled by
/// the dispersion and the high at `0.3` scaled by it, and their mean is the spring's path
/// `P = (A_low + A_high) / 2`, of magnitude at most one.
///
/// The echo is that path in the loop `L(z) = g_loop T(z) z^-N P(z)`. `|P| <= 1` and `|T| <= 1`, so
/// `|L| <= g_loop < 1` at every frequency and the loop is stable whatever the dispersion and tone. The
/// loop gain is set so that the slowest trip (`N`, the DC group delay of the low cascade and the
/// tone's) falls 60 dB in the decay time: `g_loop = 10^(-3 T_trip / (t fs))`, clamped under
/// [`Feedback::MAX_STABLE`]. The output is the path's output, so the first echo is at `N` and the
/// chirp's own delay.
///
/// The decay, tone and dispersion move on ramps the reverb owns, 20 ms in chunks of 32 frames. A NaN
/// or an infinity that reaches a channel resets it after the block that wrote it. The reverb is the
/// [`Network`] of one loop of the slowest trip at `g_loop` ([`network`](Self::network)).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{SpringControls, SpringLayout, SpringReverb};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::HZ_48000;
/// let mut spring = SpringReverb::<f32>::new(&SpringLayout::DEFAULT, rate).unwrap();
/// spring.retarget(&SpringControls::DEFAULT).unwrap();
/// spring.jump_to_target();
/// let mut input = [0.0f32; 2 * 4_800];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// spring.process(&mut block).unwrap();
/// // A channel with no input stays silent.
/// assert!(output[4_800..].iter().all(|&y| y == 0.0));
/// assert!(output[..4_800].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct SpringReverb<F> {
    rate: SampleRate,
    max_decay: MaxDecay,
    width: ChannelCount,
    /// The loop delay `N` in frames.
    length: usize,
    stages: usize,
    springs: Box<[Spring<F>]>,
    /// The decay time in seconds, the tone's decay pole and the dispersion, stepped once a chunk.
    decay: Ramp<F>,
    tone: Ramp<F>,
    dispersion: Ramp<F>,
    /// The controls last taken, for the model.
    taken: (f64, f64, f64),
    chunks: Chunks,
    fed: Fed,
}

/// The frames a trip takes at DC: the loop delay, the low cascade and the tone: `N + M K (1 + g) /
/// (1 - g) + p / (1 - p)`.
fn trip_frames(length: usize, stages: usize, g_low: f64, tone_pole: f64) -> f64 {
    length as f64
        + stages as f64 * STRETCH.get() as f64 * (1.0 + g_low) / (1.0 - g_low)
        + tone_pole / (1.0 - tone_pole)
}

/// The loop gain that makes a trip of `trip` frames fall 60 dB in `decay` seconds, clamped to
/// [`Feedback::MAX_STABLE`].
fn trip_gain(trip: f64, decay: f64, rate: SampleRate) -> f64 {
    loop_gain(Seconds::new(trip / rate.get()), Some(Seconds::new(decay)))
        .get()
        .min(Feedback::MAX_STABLE.get())
}

impl<F: Float> SpringReverb<F> {
    /// A silent spring of `layout` at `rate`, on the default controls and starting on them. Allocates
    /// the lines.
    ///
    /// # Errors
    ///
    /// [`SpringError::Width`] for no channel.
    pub fn new(layout: &SpringLayout, rate: SampleRate) -> Result<Self, SpringError> {
        if layout.width() == ChannelCount::EMPTY {
            return Err(SpringError::Width);
        }
        let length = layout.length().get().to_samples(rate).get().max(CHUNK);
        let cascade = || -> Box<[AllPassFilter<F>]> {
            (0..layout.stages().get())
                .map(|_| {
                    AllPassFilter::new(AllPassForm::Lattice, STRETCH, AllPassCoefficient::NEUTRAL)
                })
                .collect()
        };
        let steps = Samples::new(ramp_chunks(rate));
        let springs: Vec<Spring<F>> = (0..layout.width().count())
            .map(|_| Spring {
                line: DelayLine::new(Samples::new(length)),
                low: cascade(),
                high: cascade(),
                tone: OnePoleState::ZERO,
            })
            .collect();
        let mut spring = Self {
            rate,
            max_decay: layout.max_decay(),
            width: layout.width(),
            length,
            stages: layout.stages().get(),
            springs: springs.into_boxed_slice(),
            decay: Ramp::new(F::ONE).with_steps(steps),
            tone: Ramp::new(F::ZERO).with_steps(steps),
            dispersion: Ramp::new(F::ZERO).with_steps(steps),
            taken: (0.0, 0.0, 0.0),
            chunks: Chunks::new(),
            fed: Fed::default(),
        };
        // The default controls are in range, so they are never refused.
        spring.retarget(&SpringControls::DEFAULT).ok();
        spring.jump_to_target();
        Ok(spring)
    }

    /// Sets the targets of the decay, tone and dispersion from `controls`, each moving in a line over
    /// 20 ms.
    ///
    ///
    /// # Errors
    ///
    /// [`SpringControlError`] for a decay that is not finite and above zero, and a tone that is not
    /// finite; the reverb is left as it was.
    pub fn retarget(&mut self, controls: &SpringControls) -> Result<(), SpringControlError> {
        let taken = self.clamp_controls(controls)?;
        self.adopt(taken);
        Ok(())
    }

    /// As [`retarget`](Self::retarget), with controls it would refuse moved into range, so none is
    /// refused: a decay at or under zero, or `-inf`, is 50 ms, one above the layout's [`MaxDecay`],
    /// or `+inf`, is that, and a NaN decay is 50 ms; a NaN tone is no filter, as one at Nyquist. Controls
    /// that `retarget` takes have the effect they have there.
    pub fn retarget_clamped(&mut self, controls: &SpringControls) {
        self.adopt(self.design(controls));
    }

    /// Aims the ramps at the decay time, the tone's pole and the dispersion `taken`.
    fn adopt(&mut self, taken: (f64, f64, f64)) {
        self.taken = taken;
        let (decay, pole, dispersion) = taken;
        for (ramp, to) in [
            (&mut self.decay, decay),
            (&mut self.tone, pole),
            (&mut self.dispersion, dispersion),
        ] {
            ramp.retarget(F::from_design(to));
        }
    }

    /// The controls refused as [`retarget`](Self::retarget) refuses them, then clamped to their
    /// ranges.
    fn clamp_controls(
        &self,
        controls: &SpringControls,
    ) -> Result<(f64, f64, f64), SpringControlError> {
        check_decay(controls.decay)?;
        if !controls.tone.get().is_finite() {
            return Err(SpringControlError::Tone(controls.tone));
        }
        Ok(self.design(controls))
    }

    /// The decay time, the tone's decay pole and the dispersion that `controls` ask for once moved
    /// into their ranges, whatever they are.
    fn design(&self, controls: &SpringControls) -> (f64, f64, f64) {
        // `None` is the longest decay the layout takes.
        let decay = controls.decay.map_or(self.max_decay.get().get(), |t| {
            clamp_decay(t, self.max_decay.get()).get()
        });
        // At or above Nyquist the low-pass is no filter: a pole of 0 moves the value in one step. A NaN
        // tone is no filter.
        let cutoff = controls.tone.get().max(MIN_TONE.get());
        let pole = if controls.tone.get().is_nan() || cutoff >= 0.5 * self.rate.get() {
            0.0
        } else {
            OnePole::<f64>::from_cutoff(Hz::new(cutoff), self.rate).decay()
        };
        (decay, pole, controls.dispersion.get())
    }

    /// Rests the three controls on their targets now, so a first design starts at its settings.
    pub fn jump_to_target(&mut self) {
        for ramp in [&mut self.decay, &mut self.tone, &mut self.dispersion] {
            ramp.jump_to_target();
        }
    }

    /// Moves the reverb on by `frames` frames without running them: the count of chunks and the
    /// ramps are where `frames` frames of silent input through [`process`](Self::process) would leave
    /// them, bit for bit. The lines, the cascades and the tone are not touched: a caller that skips
    /// a silent stretch has just [reset](Self::reset) them or has them silent. Constant time.
    pub fn advance(&mut self, frames: Samples) {
        let starts = self.chunks.advance(frames.get());
        for ramp in [&mut self.decay, &mut self.tone, &mut self.dispersion] {
            ramp.advance(Samples::new(starts));
        }
    }

    /// Whether every state the next frame reads is exactly 0: in each channel's spring the line, the
    /// two dispersion cascades and the tone filter. Silence in then gives exactly 0 out for ever, and
    /// [`advance`](Self::advance) is the same as running the silence, bit for bit. The chunk count and the
    /// ramps are not state, they move by `advance`. A line stores a word under
    /// [`negligible()`](tutti_dsp_section::negligible) as 0 and counts its consecutive exact-zero
    /// writes ([`DelayLine::is_at_rest`]), and a one-pole falling
    /// toward 0 ends at exactly 0 under flush-to-zero, so under it (the renderer's) a ring comes to rest. The work
    /// is a comparison a line, and nothing of a buffer is read.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.springs.iter().all(|s| {
            s.line.is_at_rest()
                && s.low.iter().chain(&s.high).all(AllPassFilter::is_at_rest)
                && s.tone == OnePoleState::ZERO
        })
    }

    /// Silences the lines, the cascades and the tone. The signal state alone is cleared: the
    /// controls keep their ramps and the count of chunks keeps its position, so that `reset` and
    /// then [`advance`](Self::advance) leave the chunks on the frames a run of silence puts them.
    pub fn reset(&mut self) {
        for s in &mut self.springs {
            s.line.reset();
            for f in s.low.iter_mut().chain(&mut s.high) {
                f.reset();
            }
            s.tone = OnePoleState::ZERO;
        }
        self.fed = Fed::default();
    }

    /// The processing latency: none, the echoes are the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The reverb as a [`Network`] at the controls it was last given: one line of the slowest trip at the
    /// loop gain. Allocates, so it is not for a real-time audio callback.
    #[must_use]
    pub fn network(&self) -> Network {
        self.model(self.taken)
    }

    fn model(&self, (decay, pole, dispersion): (f64, f64, f64)) -> Network {
        let trip = trip_frames(self.length, self.stages, LOW_COEFFICIENT * dispersion, pole);
        let gain = PerTripDecay::clamped(trip_gain(trip, decay, self.rate));
        let line = Line::new(
            NonZeroUsize::new(<f64 as Real>::ceil(trip) as usize).unwrap_or(NonZeroUsize::MIN),
            Absorption::new(gain, Pole::ZERO),
        );
        Network {
            sample_rate: self.rate,
            stages: alloc::vec![Stage::Fdn(Fdn::new(alloc::vec![line], Matrix::Identity))],
        }
    }

    /// How long it rings after its input stops, until it is `floor` down
    /// ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual one; a floor twice as deep takes twice
    /// the trips), for the controls it was last given and those it is leaving, whichever are slower:
    /// a bound for an input of any signs, with the dispersion cascades' smear and the tone's in the
    /// loop's norm. Until the springs are silent ([at rest](Self::is_at_rest) or
    /// [reset](Self::reset)) they also carry what earlier frames fed them, so each control counts at
    /// the slowest a frame has run where that is slower.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let decay: f64 = self.decay.now().max(self.decay.target()).into();
        let pole: f64 = self.tone.now().max(self.tone.target()).into();
        let dispersion: f64 = self.dispersion.now().max(self.dispersion.target()).into();
        self.ring_with_fed(decay, pole, dispersion, floor)
    }

    /// The tail at these controls, each at what the springs were fed at where that is larger and
    /// the springs are not silent.
    fn ring_with_fed(&self, decay: f64, pole: f64, dispersion: f64, floor: Db) -> Tail {
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        self.ring(
            decay.max(fed.decay),
            pole.max(fed.pole),
            dispersion.max(fed.dispersion),
            floor,
        )
    }

    /// Returns what [`tail`](Self::tail) to `floor` would return after [`retarget`](Self::retarget)
    /// with `controls` and the ramps had reached steady state, without changing the reverb. The controls are clamped as
    /// `retarget` clamps them, and ones it would refuse (a decay that is not above zero, a tone that is
    /// not finite) answer the [ceiling](Self::tail_ceiling). It does not fall as the decay, the
    /// dispersion or the tone's darkness rises. While the ramps move, [`tail`](Self::tail) is the
    /// longer of `tail_at` of the controls they leave and of those they go to, per control.
    #[must_use]
    pub fn tail_at(&self, controls: &SpringControls, floor: Db) -> Tail {
        let Ok((decay, pole, dispersion)) = self.clamp_controls(controls) else {
            return self.tail_ceiling(floor);
        };
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring_with_fed(through(decay), through(pole), through(dispersion), floor)
    }

    /// Returns the longest [`tail`](Self::tail) to `floor` any controls make: the layout's [`MaxDecay`] at full
    /// dispersion with the tone at its lowest. Use it to report a worst case before the controls are
    /// known.
    #[must_use]
    pub fn tail_ceiling(&self, floor: Db) -> Tail {
        let pole = OnePole::<f64>::from_cutoff(MIN_TONE, self.rate).decay();
        self.ring(self.max_decay.get().get(), pole, 1.0, floor)
    }

    /// The frames the echoes ring at these controls, which may be longer than the true
    /// ring-out, never shorter, and not falling as a control rises, for an input of any signs.
    ///
    /// The bound is the lemma of the crate's `loop_bound` module for the loop `s = x + g T P D s`: a delay `D` of the
    /// loop's `N` frames, the path `P = (A_low + A_high) / 2` of the two cascades, the tone `T` and the gain `g`
    /// that makes the trip fall 60 dB in `decay`. On the circle of radius `1 / s` an all-pass
    /// `(u - g) / (1 - g u)` of `u = z^-K` has the supremum `(U - g) / (1 - g U)` for `U = s^K` and `g U < 1`
    /// (the larger of its two values at `u = U` and `u = -U`), a cascade of `M` has that to the `M`, the
    /// tone `(1 - p) / (1 - p s)` and the delay `s^N`; the loop's norm `q` is their product and the
    /// response's weighted energy at most `|P D| / (1 - q)`, so the sum of the response past `tau` frames is
    /// at most that over `sqrt(1 - s^-2)` times `s^-tau`. The smear of the dispersion is in `q`: the
    /// supremum of an all-pass rises over one with the cascade's group delay at DC. The gain `g` is
    /// that of the shortest trip (no dispersion, no tone), which is the most any controls make it: a
    /// longer trip at one decay has a smaller gain, so the figure does not fall as the dispersion or the
    /// tone's darkness rises, at the cost of the group delay's credit.
    fn ring(&self, decay: f64, pole: f64, dispersion: f64, floor: Db) -> Tail {
        let figure = |pole: f64, dispersion: f64| -> Option<usize> {
            let (g_low, g_high) = (LOW_COEFFICIENT * dispersion, HIGH_COEFFICIENT * dispersion);
            let shortest = trip_frames(self.length, self.stages, 0.0, 0.0);
            let feedback = trip_gain(shortest, decay, self.rate);
            let stages = self.stages as f64;
            let delay = self.length as f64;
            frames_to(floor, |w| {
                let s = <f64 as Real>::exp(w);
                let Some(tone) = (pole * s < 1.0).then(|| (1.0 - pole) / (1.0 - pole * s)) else {
                    return [None, None];
                };
                let u = <f64 as Real>::exp(w * STRETCH.get() as f64);
                // `ln` of a cascade's norm, by the supremum on the circle and by the weighted
                // absolute sum of an all-pass `|g| + (1 - g^2) U / (1 - |g| U)`.
                let cascade = |g: f64| -> [Option<f64>; 2] {
                    if g * u >= 1.0 {
                        return [None, None];
                    }
                    let magnitude = |u: f64| <f64 as Real>::abs((u - g) / (1.0 - g * u));
                    let sum = g + (1.0 - g * g) * u / (1.0 - g * u);
                    [magnitude(u).max(magnitude(-u)), sum]
                        .map(|x| Some(stages * <f64 as Real>::ln(x)))
                };
                let (low, high) = (cascade(g_low), cascade(g_high));
                [0, 1].map(|norm| {
                    let (low, high) = (low[norm]?, high[norm]?);
                    // `ln` of the mean of the two cascades' norms.
                    let path = low.max(high)
                        + <f64 as Real>::ln(0.5 * (1.0 + <f64 as Real>::exp(-(low - high).abs())));
                    Some(Loop {
                        ln_gain: <f64 as Real>::ln(feedback * tone) + path + w * delay,
                        reach: <f64 as Real>::exp(path + w * delay),
                        energy: norm == 0,
                    })
                })
            })
        };
        figure(pole, dispersion).map_or(Tail::Unknown, |frames| Tail::Finite(Samples::new(frames)))
    }

    /// Runs channel `c` of the block's input through spring `c` into channel `c` of its output. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the layout's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        // Silent springs carry nothing of what fed them.
        if self.is_at_rest() {
            self.fed = Fed::default();
        }
        let mut chunks = self.chunks;
        chunks.each(block, |starts, _, part| {
            if starts {
                for ramp in [&mut self.decay, &mut self.tone, &mut self.dispersion] {
                    ramp.advance(Samples::new(1));
                }
            }
            let run = part.frames().get();
            let (input, mut output) = part.split();
            let (decay, pole, dispersion): (f64, f64, f64) = (
                self.decay.now().into(),
                self.tone.now().into(),
                self.dispersion.now().into(),
            );
            self.fed = Fed {
                decay: self.fed.decay.max(decay),
                pole: self.fed.pole.max(pole),
                dispersion: self.fed.dispersion.max(dispersion),
            };
            let (g_low, g_high) = (LOW_COEFFICIENT * dispersion, HIGH_COEFFICIENT * dispersion);
            let trip = trip_frames(self.length, self.stages, g_low, pole);
            let feedback = F::from_design(trip_gain(trip, decay, self.rate));
            let tone = OnePole::Decay(self.tone.now());
            let half = F::from_design(0.5);
            for (c, spring) in self.springs.iter_mut().enumerate() {
                for (filters, g) in [(&mut spring.low, g_low), (&mut spring.high, g_high)] {
                    for f in filters.iter_mut() {
                        f.retarget(AllPassCoefficient::clamped(g));
                    }
                }
                // The loop delay reaches back at least a chunk, so the chunk's echoes are all in the line
                // before it starts: frame `k` of the chunk reads `N - 1 - k` back.
                let mut low = [F::ZERO; CHUNK];
                for (k, z) in low[..run].iter_mut().enumerate() {
                    *z = spring.line.read_whole(Samples::new(self.length - 1 - k));
                }
                let mut high = low;
                for f in &mut spring.low {
                    f.process(&mut low[..run]);
                }
                for f in &mut spring.high {
                    f.process(&mut high[..run]);
                }
                let x = input.plane(c);
                let y = output.plane_mut(c);
                for k in 0..run {
                    let path = half * (low[k] + high[k]);
                    y[k] = path;
                    let fed = feedback * tone.step(&mut spring.tone, path);
                    spring.line.push(x[k] + fed);
                }
            }
        });
        self.chunks = chunks;
        for spring in &mut self.springs {
            if !spring.line.is_finite() {
                // A channel's loop holds a NaN or an infinity: this channel is dropped, the others
                // keep theirs.
                spring.line.reset();
                for f in spring.low.iter_mut().chain(&mut spring.high) {
                    f.reset();
                }
                spring.tone = OnePoleState::ZERO;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
