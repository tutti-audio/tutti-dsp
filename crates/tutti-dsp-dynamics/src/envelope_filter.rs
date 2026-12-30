use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Ramp, lerp_step, step_distance};
use tutti_dsp_processor::StatefulProcessor;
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

/// Which filter an [`EnvelopeFilter`] sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FilterResponse {
    /// A second-order low-pass, the usual sound of a wah.
    #[default]
    LowPass,
    /// A second-order band-pass with unity gain at its centre.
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

/// Changes to an [`EnvelopeFilter`]'s settings, one value per frame.
///
/// All five fields are required. A setting that nothing moves takes a signal of zeros, which leaves
/// it exactly as it is. A signal must be at least as long as the block.
///
/// Each value is added to the setting and the sum is clamped to the setting's range. Values are not
/// smoothed. A frame that is not finite, or whose result is not finite, counts as 0.
///
/// `attack` and `release` are read at every frame. `base`, `depth` and `q` are read only every
/// [`ModulatedSvf::STRIDE`](tutti_dsp_section::ModulatedSvf::STRIDE) frames, counted from
/// [`new`](EnvelopeFilter::new), and last until the next. See [`EnvelopeFilter`] for an example.
// The design of a driven stride is of the base, the depth, `Q` and the level as they stand at its
// first frame (each moving toward the newest one over the `interval`, as the coefficients do): the
// cutoff is `base * 2^(depth * level / 12)` of the offset base and depth.
#[derive(Clone, Copy, Debug)]
pub struct EnvelopeFilterSignals<'a, F> {
    /// The change of the base cutoff, best in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// The sum stays within [`cutoff_range`](tutti_dsp_section::cutoff_range).
    pub base: Modulation<'a, F>,
    /// The change of the depth, in semitones, kept within
    /// [`MAX_DEPTH`](EnvelopeFilterControls::MAX_DEPTH) either way.
    pub depth: Modulation<'a, F>,
    /// The change of `Q`, kept within [`MIN_Q`] to [`MAX_Q`].
    pub q: Modulation<'a, F>,
    /// The change of the attack time, best in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// It is read as [`DynamicsSignals::attack`](crate::DynamicsSignals::attack) is. The sum is
    /// clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The change of the release time, used as [`attack`](Self::attack) is.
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

/// The settings of an [`EnvelopeFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnvelopeFilterControls {
    /// The cutoff while the input is silent, above 0 Hz and below half the sample rate.
    pub base: Hz,
    /// How far the cutoff rises for an input at full scale, in semitones (12 is an octave).
    ///
    /// The cutoff is `base * 2^(depth * level / 12)`. A negative depth sweeps down. It lies within
    /// [`MAX_DEPTH`](Self::MAX_DEPTH) either way.
    pub depth: Semitones,
    /// The resonance of the filter: the higher, the sharper.
    pub q: Q,
    /// How fast the level rises (attack) and falls (release), as time constants.
    pub times: Ballistics,
}

impl EnvelopeFilterControls {
    /// The largest depth either way: 120 semitones, ten octaves.
    pub const MAX_DEPTH: Semitones = Semitones::new(120.0);

    /// Returns these settings with every value moved into what [`EnvelopeFilter::retarget`] accepts
    /// at `rate`.
    ///
    /// The base goes into [`Svf::cutoff_range`] (a NaN to its low edge), the depth into
    /// [`MAX_DEPTH`](Self::MAX_DEPTH) (a NaN is 0) and `Q` into [`Svf::MIN_Q`] to [`Svf::MAX_Q`] (a
    /// NaN is [`Q::BUTTERWORTH`]). Good settings come back unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::EnvelopeFilterControls;
    /// use tutti_dsp_section::Svf;
    /// use tutti_units::{Hz, SampleRate, Semitones};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let wild = EnvelopeFilterControls {
    ///     base: Hz::new(1e9),
    ///     depth: Semitones::new(f64::NAN),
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
    /// A 1 kHz base, an octave of depth, Butterworth `Q`, a 10 ms attack and a 100 ms release.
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

/// A filter whose cutoff follows how loud the input is, the "auto-wah" effect.
///
/// A louder note opens the filter and a quieter one closes it. The level comes from the loudest
/// channel (over full scale counts as full scale), followed with an attack and a release. It moves
/// the *cutoff*, the frequency where the filter starts to cut: `base * 2^(depth * level / 12)`,
/// between 1 Hz and just under half the sample rate.
///
/// # Examples
///
/// A low-pass always passes a constant, so the output converges to it:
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
///     Samples::new(16), // redesign the filter every 16 frames
/// )
/// .unwrap();
/// wah.retarget(&EnvelopeFilterControls::default()).unwrap();
///
/// let input = vec![0.5f32; 960];
/// let mut output = vec![0.0f32; 960];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = [0.0f32; 960];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals =
///     EnvelopeFilterSignals { base: still, depth: still, q: still, attack: still, release: still };
/// wah.process(signals, &mut block).unwrap();
/// assert!((output[959] - 0.5).abs() < 1e-3);
/// ```
///
/// # How it works
///
/// The filter is a state-variable filter ([`Svf`]), which stays stable while its cutoff moves (see
/// [`Filter`]). It is redesigned every `interval` frames and glides between designs, so the output
/// does not depend on how the sound is cut into blocks.
///
/// # Latency, tail and bad input
///
/// There is no latency, and [`tail`](Self::tail) says how long the filter keeps moving. A NaN or
/// infinity in the signal resets that channel's filter after the block, and reads as quiet in the
/// level.
///
/// With the sweep still or slow, the output peak is at most the input peak times the resonance's
/// gain. A base or `Q` that jumps is not bounded that way: see
/// [coefficient jumps](tutti_dsp_section#coefficient-jumps).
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
    /// Creates a filter of `width` channels at `rate` that sweeps a `response` filter, with the
    /// default settings.
    ///
    /// The filter is redesigned every `interval` frames (16 is a good start). It allocates, so do
    /// not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::OutOfRange`] if `interval` is 0 or over 64.
    ///
    /// See [`EnvelopeFilter`] for an example.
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

    /// Returns the number of channels.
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

    /// Forgets the past: the level at 0, the filter empty and at the base cutoff.
    ///
    /// The position in the design interval is kept, so [`advance`](Self::advance) still lines up.
    /// It does not allocate.
    pub fn reset(&mut self) {
        self.level = OnePoleState::ZERO;
        self.driven = None;
        self.modulated = false;
        self.filter.reset();
        self.jump_to_target();
    }

    /// Moves the filter on by `frames` of silence without processing them, in constant time.
    ///
    /// Only call it when the level and the filter are where silence leaves them: while
    /// [`is_at_rest`](Self::is_at_rest) is `true`, after [`reset`](Self::reset), or after silence
    /// for [`tail`](Self::tail) frames. The designs then fall on the frames they would have. New
    /// settings given by [`retarget`](Self::retarget) are taken on the way. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
    /// # use tutti_units::{Hz, SampleRate, Samples, Semitones};
    /// # let mut wah = EnvelopeFilter::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     FilterResponse::LowPass,
    /// #     Samples::new(16),
    /// # )?;
    /// wah.reset();
    /// wah.advance(Samples::new(48_000)); // a second of silence, skipped
    ///
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // A gain still on its way is put where the silence ends; one at rest, or gliding, is left
        // to the bit.
        let is_settling = !self.is_ramping() && !self.is_at_rest();
        if is_settling {
            self.level = OnePoleState::ZERO;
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
        // A reset would end a glide at once: it waits for the glide.
        if is_settling && !self.filter.is_ramping() {
            self.filter.reset();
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

    /// Returns `true` if silent input gives silent output, and more of it moves only the glides:
    /// the filter has stopped ringing and the level has stopped falling.
    ///
    /// It is for frames with no per-frame changes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{EnvelopeFilter, FilterResponse};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let wah = EnvelopeFilter::<f32>::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     FilterResponse::LowPass,
    ///     Samples::new(16),
    /// )?;
    /// assert!(wah.is_at_rest());
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        if self.modulated || !self.filter.is_at_rest() {
            return false;
        }
        let mut level = self.level;
        self.follower.step(&mut level, F::ZERO);
        level == self.level
    }

    /// Sets the filter to the cutoff of the current level at once.
    ///
    /// Call it after [`retarget`](Self::retarget), so the first block does not sweep from the
    /// default.
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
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

    /// Changes the settings. It does not allocate.
    ///
    /// The new settings take effect at the next design.
    /// [`retarget_clamped`](Self::retarget_clamped) moves bad values into range instead of refusing
    /// them.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::Design`] if the base is not between 0 Hz and half the sample rate.
    /// Returns [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] if the depth is not
    /// finite or past 120 semitones either way. Nothing changes then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
    /// # use tutti_units::{Hz, SampleRate, Samples, Semitones};
    /// # let mut wah = EnvelopeFilter::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     FilterResponse::LowPass,
    /// #     Samples::new(16),
    /// # )?;
    /// let deep = EnvelopeFilterControls { depth: Semitones::new(500.0), ..EnvelopeFilterControls::default() };
    /// assert!(wah.retarget(&deep).is_err());
    ///
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    pub fn retarget(&mut self, controls: &EnvelopeFilterControls) -> Result<(), ControlsError> {
        self.check(controls)?;
        self.adopt(controls);
        Ok(())
    }

    /// Changes the settings, moving a bad value into range instead of refusing it.
    ///
    /// The values are moved as [`EnvelopeFilterControls::clamped`] does. Good settings act as with
    /// [`retarget`](Self::retarget). It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
    /// # use tutti_units::{Hz, SampleRate, Samples, Semitones};
    /// # let mut wah = EnvelopeFilter::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     FilterResponse::LowPass,
    /// #     Samples::new(16),
    /// # )?;
    /// let deep = EnvelopeFilterControls { depth: Semitones::new(500.0), ..EnvelopeFilterControls::default() };
    /// wah.retarget_clamped(&deep); // the depth stops at 120 semitones
    ///
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    pub fn retarget_clamped(&mut self, controls: &EnvelopeFilterControls) {
        self.adopt(&controls.clamped(self.rate));
    }

    /// Takes `controls` that are already in range.
    fn adopt(&mut self, controls: &EnvelopeFilterControls) {
        self.controls = *controls;
        self.follower = Follower::new(controls.times, self.rate);
    }

    /// Returns no latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the filter keeps moving after the input goes silent, to within `floor`.
    ///
    /// It is the longer of the filter's ringing, at its longest over the cutoffs of silence and
    /// full scale, and the cutoff coming to rest. A quieter input takes less. `floor` is usually
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR).
    ///
    /// # Unknown
    ///
    /// It returns [`Tail::Unknown`] while the cutoff can still move on silence: while the filter
    /// glides, and while the level is high enough to design another filter than silence does. A
    /// depth of 0 takes no time, and otherwise it takes up to about 40 release times in `f64`,
    /// fewer in `f32`. It also does after a call in which a signal moved a setting, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// Ringing left by an earlier higher `Q` or other cutoff can last longer than the current
    /// settings say, so the figure is at least that of the filter's state.
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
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

    /// Returns what [`tail`](Self::tail) would say once `controls` are applied, without applying
    /// them.
    ///
    /// It returns [`Tail::Unknown`] for settings that [`retarget`](Self::retarget) would refuse.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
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

    /// Turns the block's input into its output through the filter, with the cutoff following the
    /// input.
    ///
    /// `signals` moves the settings frame by frame ([`EnvelopeFilterSignals`]). It does not
    /// allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the filter's width, or a signal is
    /// shorter than the block. Nothing is processed then.
    ///
    /// See [`EnvelopeFilter`] for an example.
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

impl<F: Float> StatefulProcessor for EnvelopeFilter<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        // The ramp also carries the level, which follows the sound: only the settings count. New
        // ones are taken up at the next design frame.
        let now = self.sweep.now();
        now.base != self.controls.base.get()
            || now.depth != self.controls.depth.get()
            || now.q != self.controls.q.get()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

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
