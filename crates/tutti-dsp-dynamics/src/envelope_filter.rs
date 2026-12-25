use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Ramp, lerp_step, step_distance};
use tutti_dsp_section::{
    DesignError, Filter, MAX_Q, MIN_Q, OnePoleState, Section, Svf, SvfCoefficients, SvfControls,
    SvfShape,
};
use tutti_units::{Ballistics, Db, Hz, Latency, Q, SampleRate, Samples, Seconds, Semitones, Tail};

use crate::Follower;
use crate::common::{CHUNK, LastDesign, Stride, moved, ramp_tail};
use crate::error::{ControlsError, within};
use crate::follower::DrivenPole;
use crate::key::key_levels;

/// The highest cutoff, as a fraction of Nyquist: 0.998, which keeps the prewarped corner away from
/// its pole at Nyquist.
const NYQUIST_MARGIN: f64 = 0.998;

/// The response of the filter an [`EnvelopeFilter`] sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FilterResponse {
    /// A second-order low-pass: the wah's usual sweep.
    #[default]
    LowPass,
    /// A second-order band-pass of unity gain at its centre.
    BandPass,
    /// A second-order high-pass.
    HighPass,
}

impl FilterResponse {
    /// The state-variable design of this response at `cutoff`.
    fn design<F: Float>(self, cutoff: Hz, q: Q, rate: SampleRate) -> Result<Svf<F>, DesignError> {
        match self {
            Self::LowPass => Svf::lowpass(cutoff, q, rate),
            Self::BandPass => Svf::bandpass(cutoff, q, rate),
            Self::HighPass => Svf::highpass(cutoff, q, rate),
        }
    }

    /// The shape of this response, whose clamped design is that of a driven frame.
    fn shape(self) -> SvfShape {
        match self {
            Self::LowPass => SvfShape::LowPass,
            Self::BandPass => SvfShape::BandPass,
            Self::HighPass => SvfShape::HighPass,
        }
    }
}

/// The per-frame offsets an [`EnvelopeFilter`] adds to its controls, in the audio's float. All five
/// are required: a control that nothing drives takes a signal of zeros, which leaves the control's
/// value as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](EnvelopeFilter::process) refuses a shorter one and renders nothing.
///
/// Each offset is added by its law to the control's value and the sum is clamped into the
/// control's domain. An offset is never smoothed. A frame that is not finite, or whose result is
/// not finite, is an offset of 0.
///
/// **The filter's offsets** (`base`, `depth`, `q`) are read every
/// [`ModulatedSvf::STRIDE`](tutti_dsp_section::ModulatedSvf::STRIDE) frames, at the frames that are
/// a multiple of it counted from [`new`](EnvelopeFilter::new), and last up to the next one. A
/// design of the filter costs several frames of it. The design of a driven stride is of the base,
/// the depth, `Q` and the level as they stand at its first frame (each moving toward the newest one
/// over the `interval`, as the coefficients do): the cutoff is `base * 2^(depth * level / 12)` of
/// the offset base and depth. **The follower's offsets** (`attack`, `release`) are read at every
/// frame.
#[derive(Clone, Copy, Debug)]
pub struct EnvelopeFilterSignals<'a, F> {
    /// The offset of the base cutoff, in Hz by its law
    /// ([`Octaves`](tutti_dsp_interpolation::Offset::Octaves) for a cutoff in octaves). The sum is
    /// clamped into [`cutoff_range`](tutti_dsp_section::cutoff_range).
    pub base: Modulation<'a, F>,
    /// The offset of the depth, in semitones
    /// ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds it). The sum is clamped into
    /// [`MAX_DEPTH`](EnvelopeFilterControls::MAX_DEPTH) either way.
    pub depth: Modulation<'a, F>,
    /// The offset of `Q`. The sum is clamped into [`MIN_Q`] up to
    /// [`MAX_Q`].
    pub q: Modulation<'a, F>,
    /// The offset of the attack time constant. The law to give it is
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves), as for a compressor's
    /// ([`DynamicsSignals::attack`](crate::DynamicsSignals)). The sum is clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The offset of the release time constant, as for `attack`.
    pub release: Modulation<'a, F>,
}

impl<F: Float> EnvelopeFilterSignals<'_, F> {
    /// Refuses a signal shorter than `frames`.
    fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        self.base.check(frames)?;
        self.depth.check(frames)?;
        self.q.check(frames)?;
        self.attack.check(frames)?;
        self.release.check(frames)
    }

    /// Whether no frame of the first `frames` moves anything.
    fn is_zero(&self, frames: Samples) -> bool {
        self.base.is_zero(frames)
            && self.depth.is_zero(frames)
            && self.q.is_zero(frames)
            && self.attack.is_zero(frames)
            && self.release.is_zero(frames)
    }
}

/// What the design of a driven frame starts from, which ramps beside the coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sweep {
    /// The base cutoff in Hz.
    base: f64,
    /// The depth in semitones.
    depth: f64,
    q: f64,
    /// The level, 0 to 1.
    level: f64,
}

impl Lerp for Sweep {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            base: lerp_step(self.base, to.base, k, n),
            depth: lerp_step(self.depth, to.depth, k, n),
            q: lerp_step(self.q, to.q, k, n),
            level: lerp_step(self.level, to.level, k, n),
        }
    }

    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.base, to.base)
            + step_distance(self.depth, to.depth)
            + step_distance(self.q, to.q)
            + step_distance(self.level, to.level)
    }
}

/// The cutoff of a `base`, a `depth` and a `level` (0 to 1) at `rate`, in Hz.
fn swept(base: f64, depth: f64, level: f64, rate: SampleRate) -> Hz {
    let ratio = (Semitones::new(depth) * level).to_pitch_ratio();
    (Hz::new(base) * ratio).clamp(Hz::new(1.0), Hz::new(rate.get() / 2.0 * NYQUIST_MARGIN))
}

/// The controls of an [`EnvelopeFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnvelopeFilterControls {
    /// The cutoff of a silent input, above 0 Hz and below Nyquist.
    pub base: Hz,
    /// How far the cutoff rises, in semitones, for an input at full scale: it is `base` times
    /// `2^(depth * level / 12)`. Within [`MAX_DEPTH`](Self::MAX_DEPTH) either way; negative sweeps
    /// down.
    pub depth: Semitones,
    /// The quality of the filter.
    pub q: Q,
    /// How fast the level rises (attack) and falls (release), as time constants.
    pub times: Ballistics,
}

impl EnvelopeFilterControls {
    /// The largest depth either way: ten octaves.
    pub const MAX_DEPTH: Semitones = Semitones::new(120.0);

    /// The controls with every value moved into what [`EnvelopeFilter::retarget`] accepts at `rate`,
    /// so none is refused: the base into [`Svf::cutoff_range`] (a NaN is its lower edge), the depth
    /// into [`MAX_DEPTH`](Self::MAX_DEPTH) either way (a NaN is 0) and the `Q` into
    /// [`Svf::MIN_Q`] up to [`Svf::MAX_Q`] (a NaN is [`Q::BUTTERWORTH`]). The times are valid by
    /// their type. Controls that `retarget` accepts come back unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::EnvelopeFilterControls;
    /// use tutti_dsp_section::Svf;
    /// use tutti_units::{Hz, Q, SampleRate, Semitones};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let wild = EnvelopeFilterControls {
    ///     base: Hz::new(1e9),
    ///     depth: Semitones::new(f64::NAN),
    ///     q: Q::BUTTERWORTH,
    ///     ..EnvelopeFilterControls::default()
    /// };
    /// let tame = wild.clamped(rate);
    /// assert_eq!(tame.base, *Svf::<f64>::cutoff_range(rate).end());
    /// assert_eq!(tame.depth, Semitones::new(0.0));
    /// ```
    #[must_use]
    pub fn clamped(&self, rate: SampleRate) -> Self {
        let band = Svf::<f64>::cutoff_range(rate);
        let base = self.base.get();
        let base = if base.is_nan() {
            *band.start()
        } else {
            Hz::new(base.clamp(band.start().get(), band.end().get()))
        };
        let max = Self::MAX_DEPTH.get();
        let depth = self.depth.get();
        let depth = Semitones::new(if depth.is_nan() {
            0.0
        } else {
            depth.clamp(-max, max)
        });
        let q = self.q.get();
        let q = if q.is_nan() {
            Q::BUTTERWORTH
        } else {
            Q::clamped(q.clamp(Svf::<f64>::MIN_Q.get(), Svf::<f64>::MAX_Q.get()))
        };
        Self {
            base,
            depth,
            q,
            times: self.times,
        }
    }
}

impl Default for EnvelopeFilterControls {
    /// A cutoff of 1 kHz, an octave of depth, Butterworth `Q`, a 10 ms attack and a 100 ms release.
    fn default() -> Self {
        Self {
            base: Hz::new(1_000.0),
            depth: Semitones::OCTAVE,
            q: Q::BUTTERWORTH,
            times: Ballistics::new(Seconds::new(0.01), Seconds::new(0.1))
                .expect("the default times are finite and not negative"),
        }
    }
}

/// A filter whose cutoff follows the level of its input: the envelope follower of a compressor
/// ([`Follower`]) on the loudest channel (limited to 1: a level over full scale is full scale) moves the
/// corner of a state-variable filter, as an auto-wah does.
///
/// The cutoff is `base * 2^(depth * level / 12)`, limited between 1 Hz and 0.998 of Nyquist. The filter
/// is a state-variable section ([`Svf`]), which is safe under a moving cutoff where a direct form can
/// diverge (see [`Filter`]); the cutoff is designed every `interval` frames and the coefficients ramp
/// between the designs, so the output is the same however the signal is split into blocks. The level
/// is of the input, so there is no feedback.
///
/// There is no latency; the [`tail`](Self::tail) is the longer of the filter's longest ring-out over the cutoffs it can reach and the cutoff coming to rest.
/// A NaN or an infinity in the signal resets the filter's channel after the block that had it; in the
/// level it reads as quiet.
///
/// With the sweep still or slowly moving, the output peaks within the resonance's gain times the
/// input's; a base or `Q` that jumps between far designs is not bounded by that: see
/// [coefficient jumps](tutti_dsp_section#coefficient-jumps).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{
///     EnvelopeFilter, EnvelopeFilterControls, EnvelopeFilterSignals, FilterResponse,
/// };
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{SampleRate, Samples};
///
/// let mut wah = EnvelopeFilter::<f32>::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     FilterResponse::LowPass,
///     Samples::new(16),
/// )
/// .unwrap();
/// wah.retarget(&EnvelopeFilterControls::default()).unwrap();
/// // A constant 0.5 is the lowest frequency there is: a low-pass passes it whatever its cutoff, and
/// // the output converges to it.
/// let input = vec![0.5f32; 960];
/// let mut output = vec![0.0f32; 960];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing drives the controls.
/// let zeros = [0.0f32; 960];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = EnvelopeFilterSignals { base: still, depth: still, q: still, attack: still, release: still };
/// wah.process(signals, &mut block).unwrap();
/// assert!((output[959] - 0.5).abs() < 1e-3);
/// ```
#[derive(Clone, Debug)]
pub struct EnvelopeFilter<F: Float> {
    response: FilterResponse,
    rate: SampleRate,
    interval: usize,
    controls: EnvelopeFilterControls,
    follower: Follower<F>,
    level: OnePoleState<F>,
    filter: Filter<SvfCoefficients<F>>,
    /// The frames since the last design.
    phase: usize,
    /// What a driven frame is designed from, ramping as the coefficients do.
    sweep: Ramp<Sweep>,
    stride: Stride,
    /// The design of the driven stride in progress, where its offsets move the filter.
    driven: Option<SvfCoefficients<F>>,
    designed: LastDesign<F>,
    /// Whether the last call rendered with an offset that was not 0.
    modulated: bool,
}

impl<F: Float> EnvelopeFilter<F> {
    /// A filter of `width` channels at `rate` and `response`, at [`EnvelopeFilterControls::default`],
    /// whose cutoff is designed every `interval` frames (16 is a good figure) and ramped between.
    /// Allocates. Do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// [`ControlsError::OutOfRange`] for an interval of 0 or one over 64 frames.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        response: FilterResponse,
        interval: Samples,
    ) -> Result<Self, ControlsError> {
        within(
            "interval",
            interval.get() as f64,
            1.0,
            CHUNK as f64,
            "from 1 to 64 frames",
        )?;
        let controls = EnvelopeFilterControls::default();
        let initial = response.design::<F>(controls.base, controls.q, rate)?;
        let mut wah = Self {
            response,
            rate,
            interval: interval.get(),
            controls,
            follower: Follower::HOLD,
            level: OnePoleState::ZERO,
            filter: Filter::new(width, SvfCoefficients::from(initial), interval),
            phase: 0,
            sweep: Ramp::new(Sweep {
                base: controls.base.get(),
                depth: controls.depth.get(),
                q: controls.q.get(),
                level: 0.0,
            })
            .with_steps(interval),
            stride: Stride::default(),
            driven: None,
            designed: LastDesign::NONE,
            modulated: false,
        };
        wah.retarget(&controls)?;
        wah.jump_to_target();
        Ok(wah)
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// The cutoff of `controls` for a level `level` (0 to 1), in Hz.
    fn cutoff_at(&self, controls: &EnvelopeFilterControls, level: F) -> Hz {
        swept(
            controls.base.get(),
            controls.depth.get(),
            level.into(),
            self.rate,
        )
    }

    /// The filter's design for `controls` at `level`.
    fn design_for(
        &self,
        controls: &EnvelopeFilterControls,
        level: F,
    ) -> Result<SvfCoefficients<F>, DesignError> {
        self.response
            .design::<F>(self.cutoff_at(controls, level), controls.q, self.rate)
            .map(SvfCoefficients::from)
    }

    /// The filter's design at `level`.
    fn design(&self, level: F) -> SvfCoefficients<F> {
        // The cutoff is limited to the rate's range, and `Q` is range-checked.
        let svf = self.design_for(&self.controls, level);
        debug_assert!(svf.is_ok());
        svf.unwrap_or(SvfCoefficients::IDENTITY)
    }

    /// Checks `controls` as [`retarget`](Self::retarget) does, changing nothing.
    fn check(&self, controls: &EnvelopeFilterControls) -> Result<(), ControlsError> {
        let max = EnvelopeFilterControls::MAX_DEPTH.get();
        within(
            "depth",
            controls.depth.get(),
            -max,
            max,
            "within 120 semitones either way",
        )?;
        self.response
            .design::<f64>(controls.base, controls.q, self.rate)?;
        Ok(())
    }

    /// Back to silence: the level at 0, the state empty, the filter at the base cutoff. The signal
    /// state alone is cleared: the position in the design interval and the count of frames the
    /// offsets' stride is taken in keep their values, so that `reset` and then
    /// [`advance`](Self::advance) leave the designs on the frames a run of silence puts them.
    /// Allocates nothing.
    pub fn reset(&mut self) {
        self.level = OnePoleState::ZERO;
        self.driven = None;
        self.modulated = false;
        self.filter.reset();
        self.jump_to_target();
    }

    /// Moves the filter on as `frames` frames of silence at offsets of zero would, bit for bit,
    /// without running them, in constant time: the design interval and the offsets' stride, and
    /// where [`retarget`](Self::retarget) gave new controls, the design that takes them and its
    /// ramp. The filter has to be at rest as [`reset`](Self::reset) leaves it, with nothing but
    /// silence since. A caller that resets the filter and skips a stretch of silence calls it with
    /// the frames it skipped, so that the designs of the sound that comes back fall on the frames
    /// they would have. Allocates nothing.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // Silence after a reset leaves the level at 0, so every design it passes is the same one:
        // the first of them takes the controls and the rest change nothing.
        let to_design = Samples::new((self.interval - self.phase) % self.interval);
        if frames > to_design {
            self.ramps_on(to_design);
            self.aim();
            self.ramps_on(Samples::new(frames.get() - to_design.get()));
        } else {
            self.ramps_on(frames);
        }
        self.phase = (self.phase + frames.get() % self.interval) % self.interval;
        // A skip that reaches the next stride leaves the design of this one behind, and the
        // strides it enters had offsets of zero.
        if self.stride.advance(frames) {
            self.driven = None;
        }
        self.modulated = self.driven.is_some();
    }

    /// Moves the coefficients' ramp, and that of what a driven frame is designed from, on by
    /// `frames`.
    fn ramps_on(&mut self, frames: Samples) {
        self.filter.advance(frames);
        self.sweep.advance(frames);
    }

    /// Sets the filter to the cutoff of the current level at once, so the first block starts there
    /// and not from the default.
    pub fn jump_to_target(&mut self) {
        self.aim();
        self.filter.jump_to_target();
        self.sweep.jump_to_target();
    }

    /// Aims the coefficients, and what a driven frame is designed from, at the controls and the
    /// level as they are.
    fn aim(&mut self) {
        let level = self.level.get();
        self.filter.retarget(self.design(level));
        self.sweep.retarget(Sweep {
            base: self.controls.base.get(),
            depth: self.controls.depth.get(),
            q: self.controls.q.get(),
            level: level.into(),
        });
    }

    /// Aims at `controls`: the times and the sweep land at the next design. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::Design`] for a base that is not above 0 Hz and below Nyquist,
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for a depth that is not finite or
    /// is past 120 semitones either way. Nothing changes then.
    /// [`retarget_clamped`](Self::retarget_clamped) moves the controls into range instead of
    /// refusing them.
    pub fn retarget(&mut self, controls: &EnvelopeFilterControls) -> Result<(), ControlsError> {
        self.check(controls)?;
        self.adopt(controls);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with the controls moved into range first
    /// ([`EnvelopeFilterControls::clamped`]), so none are refused. Controls that `retarget` accepts
    /// take effect as they do there. Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &EnvelopeFilterControls) {
        self.adopt(&controls.clamped(self.rate));
    }

    /// Takes `controls` that are already in range.
    fn adopt(&mut self, controls: &EnvelopeFilterControls) {
        self.controls = *controls;
        self.follower = Follower::new(controls.times, self.rate);
    }

    /// No latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the signal goes silent the filter keeps moving, to `floor`: the longer of
    /// its ring-out, the longest over the cutoff at silence and at full scale (the ring-out is
    /// longest at the lowest cutoff, and a one-pole state decays toward the cutoff the level then
    /// sets), and the cutoff coming to rest. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// The cutoff follows the level, which falls from at most 1 (the level is limited to full
    /// scale) to 0 with the follower's release: `ceil(ln(floor) / ln(decay))` frames and one more
    /// (see [`Dynamics::tail`](crate::Dynamics::tail)), and the two intervals the filter takes to
    /// design the cutoff and ramp to it. A level that was lower takes less.
    ///
    /// The answer is [`Tail::Unknown`] while the cutoff can still move on silence: while the
    /// coefficients ramp, before new controls are designed, and while the level is high enough
    /// that its design differs from the design at silence. A section whose coefficients change from
    /// frame to frame is a different system at each frame, and no frozen design bounds its
    /// ring-out. On silence the level only falls, so once it designs the coefficients of silence,
    /// bit for bit, they stay and the figure is given. That takes up to about 40 release time
    /// constants in `f64` and fewer in `f32`; a depth of 0 takes none.
    ///
    /// States made by earlier designs, a resonance left in them when `Q` is lowered or the cutoff
    /// moved, can ring past the figure of the design in force, so it is at least the filter's own,
    /// as [`Filter::tail`](tutti_dsp_section::Filter::tail) says. Asking once a block costs under
    /// a microsecond in release, mostly the designs; the states are read once after they changed.
    ///
    /// The figure is for offsets of zero. After a call in which an offset moved a control
    /// ([`EnvelopeFilterSignals`]), or ran the design of one up to the end of its stride, it is
    /// [`Tail::Unknown`], until a call whose offsets are all zero or a [`reset`](Self::reset).
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated || !self.is_cutoff_still(floor) {
            return Tail::Unknown;
        }
        // The filter's own figure counts what its states carry from earlier designs.
        self.tail_for(&self.controls, floor)
            .max(self.filter.tail(floor))
    }

    /// Whether silence leaves the coefficients as they are: no ramp is in flight, and both the
    /// target and the design of the level are the design at silence. The level only falls on
    /// silence and the cutoff moves one way with it, so no later design differs.
    fn is_cutoff_still(&self, floor: Db) -> bool {
        // The section filter answers `Unknown` exactly while its coefficients ramp.
        if self.filter.tail(floor) == Tail::Unknown {
            return false;
        }
        let silent = self.design(F::ZERO);
        self.filter.target() == silent && self.design(self.level.get()) == silent
    }

    /// The tail [`tail`](Self::tail) reports once `controls` are taken and the cutoff has come to
    /// rest, without changing the filter: the longer of the longest ring-out over the cutoffs `controls` can reach and the
    /// cutoff coming to rest at their release, and of what the states as they are give
    /// through the design at silence ([`Filter::tail_at`](tutti_dsp_section::Filter::tail_at)).
    /// [`Tail::Unknown`] for controls that
    /// [`retarget`](Self::retarget) would refuse.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let mut wah = EnvelopeFilter::<f32>::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     FilterResponse::LowPass,
    ///     Samples::new(16),
    /// )?;
    /// let low = EnvelopeFilterControls { base: Hz::new(50.0), ..EnvelopeFilterControls::default() };
    /// let asked = wah.tail_at(&low, TAIL_FLOOR);
    /// wah.retarget(&low)?;
    /// wah.jump_to_target();
    /// assert_eq!(wah.tail(TAIL_FLOOR), asked);
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &EnvelopeFilterControls, floor: Db) -> Tail {
        let tail = self.tail_for(controls, floor);
        self.design_for(controls, F::ZERO)
            .map_or(tail, |silent| tail.max(self.filter.tail_at(&silent, floor)))
    }

    fn tail_for(&self, controls: &EnvelopeFilterControls, floor: Db) -> Tail {
        if self.check(controls).is_err() {
            return Tail::Unknown;
        }
        let design_tail = |level: F| {
            self.design_for(controls, level)
                .map_or(Tail::Unknown, |design| design.tail(floor))
        };
        let ring = design_tail(F::ZERO).max(design_tail(F::ONE));
        let moving = Follower::<F>::new(controls.times, self.rate)
            .release_tail(floor)
            .then(ramp_tail(Samples::new(2 * self.interval)));
        ring.max(moving)
    }

    /// Runs the block's input into its output through the filter, the cutoff following the level of
    /// the input, with the offsets of `signals` ([`EnvelopeFilterSignals`]), frame `i` of a signal
    /// at frame `i` of the block. A call whose offsets are all zero runs the loop that reads no
    /// signal. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the filter's width, or a signal is
    /// shorter than the block. Nothing is processed then.
    pub fn process(
        &mut self,
        signals: EnvelopeFilterSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.filter.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        signals.check(frames)?;
        if frames == Samples::ZERO {
            return Ok(());
        }
        // Offsets of zero move nothing by any law, so with no design left from a stride in
        // progress the loop that reads no signal renders the same bits.
        self.modulated = self.driven.is_some() || !signals.is_zero(frames);
        if self.modulated {
            self.driven_frames(&signals, block);
        } else {
            self.still_frames(block);
        }
        Ok(())
    }

    /// The loop of [`process`](Self::process) that reads no signal.
    fn still_frames(&mut self, block: &mut Block<'_, F>) {
        let frames = block.frames().get();
        let input = block.input();
        let mut levels = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(self.interval - self.phase);
            let end = start + n;
            if self.phase == 0 {
                self.aim();
            }
            let levels = &mut levels[..n];
            key_levels(&input, start..end, levels);
            for l in levels.iter() {
                self.follower.step(&mut self.level, l.min(F::ONE));
            }
            let ran = self.filter.process(&mut block.slice_mut(start..end));
            debug_assert!(ran.is_ok(), "the slice is the filter's width");
            self.sweep.advance(Samples::new(n));
            self.stride.advance(Samples::new(n));
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
    }

    /// The loop of [`process`](Self::process) whose controls move by the offsets of `signals`.
    fn driven_frames(&mut self, signals: &EnvelopeFilterSignals<'_, F>, block: &mut Block<'_, F>) {
        let frames = block.frames().get();
        let input = block.input();
        let times = self.controls.times;
        let mut attack = DrivenPole::new(
            self.follower.attack_pole(),
            times.attack(),
            Seconds::ZERO,
            self.rate,
        );
        let mut release = DrivenPole::new(
            self.follower.release_pole(),
            times.release(),
            Seconds::ZERO,
            self.rate,
        );
        let mut levels = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(self.interval - self.phase);
            let end = start + n;
            if self.phase == 0 {
                self.aim();
            }
            let levels = &mut levels[..n];
            key_levels(&input, start..end, levels);
            for (i, l) in (start..).zip(levels.iter()) {
                let follower = Follower::from_poles(
                    attack.pole_at(&signals.attack, i),
                    release.pole_at(&signals.release, i),
                );
                follower.step(&mut self.level, l.min(F::ONE));
            }
            let sweep = self.sweep.block(Samples::new(n));
            let (stride, rate, shape) = (self.stride, self.rate, self.response.shape());
            let (driven, designed) = (&mut self.driven, &mut self.designed);
            let ran =
                self.filter
                    .process_choosing(&mut block.slice_mut(start..end), |k, ramped| {
                        if stride.is_anchor(k) {
                            *driven =
                                driven_controls(signals, start + k, sweep.value_at(k), shape, rate)
                                    .map(|controls| designed.coefficients(controls, rate));
                        }
                        driven.unwrap_or(ramped)
                    });
            debug_assert!(ran.is_ok(), "the slice is the filter's width");
            self.stride.advance(Samples::new(n));
            // At an anchor the design of the stride behind is of no more use.
            if self.stride.is_anchor(0) {
                self.driven = None;
            }
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
    }
}

/// The controls of the filter for a stride whose first frame is `i` of `signals` and ramps at
/// `from`, or `None` where the offsets move nothing: those frames run the ramped coefficients.
fn driven_controls<F: Float>(
    signals: &EnvelopeFilterSignals<'_, F>,
    i: usize,
    from: Sweep,
    shape: SvfShape,
    rate: SampleRate,
) -> Option<SvfControls> {
    let band = Svf::<F>::cutoff_range(rate);
    let max = EnvelopeFilterControls::MAX_DEPTH.get();
    let base = moved(
        &signals.base,
        from.base,
        i,
        band.start().get(),
        band.end().get(),
    );
    let depth = moved(&signals.depth, from.depth, i, -max, max);
    let q = moved(&signals.q, from.q, i, MIN_Q.get(), MAX_Q.get());
    if base.is_none() && depth.is_none() && q.is_none() {
        return None;
    }
    Some(SvfControls {
        shape,
        cutoff: swept(
            base.unwrap_or(from.base),
            depth.unwrap_or(from.depth),
            from.level,
            rate,
        ),
        q: Q::clamped(q.unwrap_or(from.q)),
    })
}

#[cfg(test)]
mod tests;
