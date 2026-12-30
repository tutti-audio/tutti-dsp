use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes};
use tutti_dsp_interpolation::{Lerp, Modulation, Ramp, lerp_step, step_distance};
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_section::{
    Filter, MAX_Q, MIN_Q, OnePole, OnePoleState, Section, Svf, SvfCoefficients, SvfControls,
    SvfShape,
};
use tutti_units::{
    Ballistics, CompressionRatio, Db, Hz, Latency, Q, SampleRate, Samples, Seconds, Tail,
};

use crate::Follower;
use crate::common::{
    CHUNK, LastDesign, MAX_KNEE, MAX_THRESHOLD, Stride, UNDER_FLOOR, clamp_db, has_arrived,
    level_db, moved, ramp_tail,
};
use crate::curve::{CompressorCurve, gain_reduction, ratio_in, upward_gain_lift};
use crate::error::{ControlsError, within};
use crate::follower::{DrivenPole, gain_floor};
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// How many periods of the band's centre the detector's mean square is smoothed over.
const DETECTOR_PERIODS: f64 = 8.0;

/// The longest time constant of the detector's mean square: 25 ms, for a band whose centre is low.
const DETECTOR_MAX: Seconds = Seconds::new(0.025);

/// The largest key amplitude the detector squares: 1e15, whose square is finite in `f32`.
const MAX_KEY: f64 = 1.0e15;

/// Whether a [`DynamicEq`] turns its band down when loud, or up when quiet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DynamicMode {
    /// The band is turned down while its level is over the threshold, as a de-esser does.
    #[default]
    Downward,
    /// The band is lifted while its level is under the threshold.
    Upward,
}

/// The settings of a [`DynamicEq`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicEqControls {
    /// The centre frequency of the band, above 0 Hz and below half the sample rate.
    pub centre: Hz,
    /// How narrow the band is: the higher, the narrower.
    ///
    /// It applies both to the filter that changes the sound and to the one that measures it.
    pub q: Q,
    /// Whether the band is turned down or lifted.
    pub mode: DynamicMode,
    /// The level of the band over which (down) or under which (up) it moves.
    pub threshold: Db,
    /// The width of the soft corner at the threshold, 0 to 400 dB.
    pub knee: Db,
    /// How hard the band is pulled, at least 1, as for a compressor.
    ///
    /// `None` has no limit: the band moves by the whole [`range`](Self::range) as soon as it passes
    /// the threshold. With the `serde` feature a `None` saves as `null`. A missing field is an
    /// error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub ratio: Option<CompressionRatio>,
    /// How fast the band's gain moves: the attack toward more movement, the release toward less.
    pub times: Ballistics,
    /// The most the band moves, from 0 to [`MAX_RANGE`](Self::MAX_RANGE) (100 dB).
    pub range: Db,
}

impl DynamicEqControls {
    /// The largest movement of a band: 100 dB either way.
    pub const MAX_RANGE: Db = Db::new(100.0);
}

impl Default for DynamicEqControls {
    /// A band that does nothing: 1 kHz, Butterworth Q, ratio 1 and a range of 12 dB.
    fn default() -> Self {
        Self {
            centre: Hz::new(1_000.0),
            q: Q::BUTTERWORTH,
            mode: DynamicMode::Downward,
            threshold: Db::UNITY,
            knee: Db::UNITY,
            ratio: Some(CompressionRatio::UNITY),
            times: Ballistics::new(Seconds::ZERO, Seconds::ZERO)
                .expect("zero times are finite and not negative"),
            range: Db::new(12.0),
        }
    }
}

/// The controls of a band, checked and in the band's float.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Design<F> {
    mode: DynamicMode,
    centre: Hz,
    q: Q,
    threshold: F,
    knee: F,
    ratio: F,
    range: F,
    /// The threshold and range in dB and the times, which the offsets are added to.
    threshold_db: f64,
    range_db: f64,
    times: Ballistics,
    follower: Follower<F>,
    mean: OnePole<F>,
}

impl<F: Float> Design<F> {
    /// The movement, in dB and before the range, the curve asks for at the level `db`, with
    /// `threshold` in place of the design's.
    #[inline]
    fn asked_over(&self, db: F, threshold: F) -> F {
        match self.mode {
            DynamicMode::Downward => gain_reduction(db, threshold, self.ratio, self.knee),
            DynamicMode::Upward => upward_gain_lift(db, threshold, self.ratio, self.knee),
        }
    }
}

/// Changes to a [`DynamicEq`]'s settings, one value per frame.
///
/// All six fields are required. A setting that nothing moves takes a signal of zeros, which leaves
/// it exactly as it is. A signal must be at least as long as the block.
///
/// Each value is added to the setting and the sum is clamped to the setting's range. Values are not
/// smoothed. A frame that is not finite, or whose result is not finite, counts as 0.
///
/// `threshold`, `attack`, `release` and `range` are read at every frame. `centre` and `q` are read
/// only every [`ModulatedSvf::STRIDE`](tutti_dsp_section::ModulatedSvf::STRIDE) frames, counted
/// from [`new`](DynamicEq::new), and last until the next. See [`DynamicEq`] for an example.
// The filters' offsets move both filters: the detector's band-pass (and the time of its mean square,
// eight periods of the centre) is designed from the controls plus the offsets, and the bell from its
// centre, `Q` and gain as they stand at the stride's first frame (each moving toward the newest
// design over the `interval`, as the coefficients do) plus the offsets. A stride is counted over
// everything `process` renders and `advance` skips.
#[derive(Clone, Copy, Debug)]
pub struct DynamicEqSignals<'a, F> {
    /// The change of the centre frequency, best in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// The sum stays within [`cutoff_range`](tutti_dsp_section::cutoff_range).
    pub centre: Modulation<'a, F>,
    /// The change of `Q`, kept within [`MIN_Q`] to [`MAX_Q`].
    pub q: Modulation<'a, F>,
    /// The change of the threshold, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum stays within [`MAX_THRESHOLD`] either way.
    pub threshold: Modulation<'a, F>,
    /// The change of the attack time, best in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// It is read as [`DynamicsSignals::attack`](crate::DynamicsSignals::attack) is. The sum is
    /// clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The change of the release time, used as [`attack`](Self::attack) is.
    pub release: Modulation<'a, F>,
    /// The change of the range, in dB, kept within 0 to
    /// [`MAX_RANGE`](DynamicEqControls::MAX_RANGE).
    pub range: Modulation<'a, F>,
}

impl<F: Float> DynamicEqSignals<'_, F> {
    /// Refuses a signal shorter than `frames`.
    fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        self.centre.check(frames)?;
        self.q.check(frames)?;
        self.threshold.check(frames)?;
        self.attack.check(frames)?;
        self.release.check(frames)?;
        self.range.check(frames)
    }

    /// Whether no frame of the first `frames` moves anything.
    fn is_zero(&self, frames: Samples) -> bool {
        self.centre.is_zero(frames)
            && self.q.is_zero(frames)
            && self.threshold.is_zero(frames)
            && self.attack.is_zero(frames)
            && self.release.is_zero(frames)
            && self.range.is_zero(frames)
    }
}

/// What the bell of a driven frame is designed from, which ramps beside its coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tuning {
    /// The centre in Hz.
    centre: f64,
    q: f64,
    /// The gain in dB.
    gain: f64,
}

impl Lerp for Tuning {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            centre: lerp_step(self.centre, to.centre, k, n),
            q: lerp_step(self.q, to.q, k, n),
            gain: lerp_step(self.gain, to.gain, k, n),
        }
    }

    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.centre, to.centre)
            + step_distance(self.q, to.q)
            + step_distance(self.gain, to.gain)
    }
}

/// The designs of the driven stride in progress, where its offsets move the filters.
#[derive(Clone, Copy, Debug)]
struct Driven<F> {
    bell: Option<SvfCoefficients<F>>,
    /// The detector's band-pass and the pole of its mean square.
    detector: Option<(SvfCoefficients<F>, OnePole<F>)>,
}

impl<F: Float> Driven<F> {
    const NONE: Self = Self {
        bell: None,
        detector: None,
    };

    fn is_some(&self) -> bool {
        self.bell.is_some() || self.detector.is_some()
    }
}

/// The pole of the detector's mean square for a band at `centre`.
fn mean_of<F: Float>(centre: Hz, rate: SampleRate) -> OnePole<F> {
    // A centre is inside the rate's range, so it has a period.
    let tau = centre.period().map_or(DETECTOR_MAX, |period| {
        (period * DETECTOR_PERIODS).min(DETECTOR_MAX)
    });
    OnePole::from_time_constant(Some(tau), rate)
}

/// The bell: a peaking response of `gain` dB.
fn bell_controls(centre: f64, q: f64, gain: f64) -> SvfControls {
    SvfControls {
        shape: SvfShape::Peaking {
            gain: Db::new(gain),
        },
        cutoff: Hz::new(centre),
        q: Q::clamped(q),
    }
}

/// One band of dynamic equalizer: it turns one frequency range down, or up, as that range gets
/// loud.
///
/// An *equalizer* boosts or cuts a band of frequencies. A dynamic one moves the gain with the level
/// of that band, so it acts only when needed: to tame a harsh "s" in a voice, or a resonance that
/// rings out on some notes.
///
/// # Examples
///
/// A loud 1 kHz tone is turned down by the range, 12 dB:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls, DynamicEqSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{CompressionRatio, Db, SampleRate, Samples};
///
/// let mut eq =
///     DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16)).unwrap();
/// eq.retarget(&DynamicEqControls {
///     threshold: Db::new(-20.0),
///     ratio: Some(CompressionRatio::new(4.0).unwrap()),
///     ..DynamicEqControls::default() // 1 kHz
/// })
/// .unwrap();
///
/// // A 1 kHz sine at -10 dB, 10 dB over the threshold.
/// let input: Vec<f32> = (0..4_800)
///     .map(|n| 0.316 * (core::f64::consts::TAU * 1_000.0 * f64::from(n) / 48_000.0).sin() as f32)
///     .collect();
/// let mut output = vec![0.0f32; 4_800];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = vec![0.0f32; 4_800];
/// let still = Modulation { law: Offset::Linear, frames: &zeros[..] };
/// let signals = DynamicEqSignals {
///     centre: still,
///     q: still,
///     threshold: still,
///     attack: still,
///     release: still,
///     range: still,
/// };
/// eq.process(signals, block.input(), &mut block).unwrap();
///
/// let peak = |x: &[f32]| x[4_320..].iter().fold(0.0f32, |p, &y| p.max(y.abs()));
/// assert!(peak(&output) < 0.5 * peak(&input));
/// ```
///
/// A tone far from 1 kHz would pass through almost unchanged.
///
/// # How it works
///
/// The detector reads the signal through a band-pass at the band's centre and `Q`. It averages the
/// power over eight periods of the centre (at most 25 ms) and turns it into dB, as the amplitude of
/// a sine of that power.
///
/// A compressor curve turns that level into a movement, limited to the range, which the attack and
/// release smooth. The sound goes through a *bell* (peaking) filter whose gain is that movement,
/// down for [`Downward`](DynamicMode::Downward) and up for [`Upward`](DynamicMode::Upward).
///
/// The bell is a state-variable filter ([`Svf::peaking`]), which stays stable while it moves. It is
/// redesigned every `interval` frames and glides between designs, so the output does not depend on
/// how the sound is cut into blocks. At 0 dB it changes nothing.
///
/// # Keys, latency and tail
///
/// The key is the signal itself (pass `block.input()`) or a side-chain. There is no latency, and
/// [`tail`](Self::tail) says how long the band keeps moving. A NaN or infinity in the key reads as
/// quiet, and one in the signal resets that channel's filter after the block.
#[derive(Clone, Debug)]
pub struct DynamicEq<F: Float> {
    rate: SampleRate,
    interval: usize,
    design: Design<F>,
    key: KeyPath<F>,
    mean_square: OnePoleState<F>,
    /// The movement in dB, positive.
    moved: OnePoleState<F>,
    /// The most movement, in dB, that a change of controls or an offset has left, since the last
    /// reset: what the [tail](Self::tail) counts from where it is more than the range.
    carried: F,
    bell: Filter<SvfCoefficients<F>>,
    /// The bell's gain the filter is aimed at, in dB, or `None` before the first design.
    designed: Option<F>,
    /// The frames since the last design.
    phase: usize,
    /// What a driven bell is designed from, ramping as its coefficients do.
    tuning: Ramp<Tuning>,
    stride: Stride,
    driven: Driven<F>,
    bell_designed: LastDesign<F>,
    detector_designed: LastDesign<F>,
    /// Whether the last call rendered with an offset that was not 0.
    modulated: bool,
}

impl<F: Float> DynamicEq<F> {
    /// Creates a band of `width` channels at `rate` that does nothing until
    /// [`retarget`](Self::retarget).
    ///
    /// The filter is redesigned every `interval` frames. A smaller value follows the level faster
    /// and costs more; 16 is a good start. It allocates, so do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::OutOfRange`] if `interval` is 0 or over 64, and
    /// [`ControlsError::Design`] for a rate under 2 kHz, where the default 1 kHz cannot be built.
    ///
    /// See [`DynamicEq`] for an example.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        interval: Samples,
    ) -> Result<Self, ControlsError> {
        within(
            "interval",
            interval.get() as f64,
            1.0,
            CHUNK as f64,
            "from 1 to 64 frames",
        )?;
        let controls = DynamicEqControls::default();
        let identity = SvfCoefficients::<F>::from(Svf::<F>::peaking(
            controls.centre,
            controls.q,
            Db::UNITY,
            rate,
        )?);
        let mut eq = Self {
            rate,
            interval: interval.get(),
            design: Design {
                mode: controls.mode,
                centre: controls.centre,
                q: controls.q,
                threshold: F::ZERO,
                knee: F::ZERO,
                ratio: F::ONE,
                range: F::ZERO,
                threshold_db: 0.0,
                range_db: 0.0,
                times: controls.times,
                follower: Follower::HOLD,
                mean: OnePole::HOLD,
            },
            key: KeyPath::new(width, rate),
            mean_square: OnePoleState::ZERO,
            moved: OnePoleState::ZERO,
            carried: F::ZERO,
            bell: Filter::new(width, identity, interval),
            designed: None,
            phase: 0,
            tuning: Ramp::new(Tuning {
                centre: controls.centre.get(),
                q: controls.q.get(),
                gain: 0.0,
            })
            .with_steps(interval),
            stride: Stride::default(),
            driven: Driven::NONE,
            bell_designed: LastDesign::NONE,
            detector_designed: LastDesign::NONE,
            modulated: false,
        };
        eq.retarget(&controls)?;
        eq.jump_to_target();
        Ok(eq)
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.bell.width()
    }

    /// Returns the gain of the bell now, in dB, to show on a display.
    ///
    /// It is 0 or negative for [`Downward`](DynamicMode::Downward) and 0 or positive for
    /// [`Upward`](DynamicMode::Upward).
    ///
    /// See [`DynamicEq`] for an example.
    #[must_use]
    pub fn gain(&self) -> Db {
        Db::new(self.signed().into())
    }

    fn signed(&self) -> F {
        match self.design.mode {
            DynamicMode::Downward => -self.moved.get(),
            DynamicMode::Upward => self.moved.get(),
        }
    }

    /// Forgets the past, as if the processor had heard only silence: the gain at
    /// [`rest`](Self::rest) but never above 0 dB, the filters empty.
    ///
    /// The rest is that of the settings in force, so reset after the first
    /// [`retarget`](Self::retarget) to start where they have it. An
    /// [`Upward`](DynamicMode::Upward) band starts at 0 dB, so that a loud sound that is playing at
    /// the reset does not meet a lift. Silence then brings the lift in, and
    /// [`is_at_rest`](Self::is_at_rest) is `false` until it has.
    ///
    /// The detector starts empty too: with a short attack, a lift can come in during the first
    /// cycles of a loud sound, until the detector has measured it.
    ///
    /// The position in the design interval is kept, so [`advance`](Self::advance) still lines up.
    /// It does not allocate.
    pub fn reset(&mut self) {
        self.mean_square = OnePoleState::ZERO;
        // The movement of an upward band is a lift, which it does not start with.
        self.moved = OnePoleState::new(match self.design.mode {
            DynamicMode::Downward => self.rest_movement(),
            DynamicMode::Upward => F::ZERO,
        });
        self.carried = F::ZERO;
        self.bell.reset();
        self.key.reset();
        self.driven = Driven::NONE;
        self.modulated = false;
        self.jump_to_target();
    }

    /// Returns `true` if more silence would change nothing, so you may skip it.
    ///
    /// The detector and the movement have arrived and the filters have stopped ringing. If you skip
    /// silence, call [`advance`](Self::advance) with the number of frames skipped. This assumes no
    /// per-frame changes.
    ///
    /// # Current implementation
    ///
    /// A movement toward a rest that is not 0 arrives exactly, later than [`tail`](Self::tail) at
    /// -120 dB says. The detector's average is at rest only once flush-to-zero has taken it to 0.
    /// The call does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls};
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16))?;
    /// assert!(eq.is_at_rest());
    /// eq.advance(Samples::new(48_000)); // a second of silence, skipped
    /// assert_eq!(eq.rest(), Db::new(0.0));
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        if !self.key.is_at_rest() || !self.bell.is_at_rest() || self.designed != Some(self.signed())
        {
            return false;
        }
        let mut mean = self.mean_square;
        let mut moved = self.moved;
        self.step_movement(&mut mean, &mut moved, F::ZERO);
        mean == self.mean_square && moved == self.moved
    }

    /// Moves the band on by `frames` of silence without processing them.
    ///
    /// Only call it when [`is_at_rest`](Self::is_at_rest) is `true`. It does not allocate.
    ///
    /// See [`is_at_rest`](Self::is_at_rest) for an example.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // A gain still on its way is put where the silence ends; one at rest, or gliding, is left
        // to the bit.
        let is_settling = !self.is_ramping() && !self.is_at_rest();
        self.phase = (self.phase + frames.get() % self.interval) % self.interval;
        if is_settling {
            self.mean_square = OnePoleState::ZERO;
            let rest = self.rest_movement();
            if has_arrived(self.moved.get(), rest) {
                self.moved = OnePoleState::new(rest);
                self.carried = F::ZERO;
            }
            self.key.reset();
        }
        // New settings are taken up, as a processed frame would.
        self.design_bell();
        self.bell.advance(frames);
        // A reset would end a glide at once: it waits for the glide.
        if is_settling && !self.bell.is_ramping() {
            self.bell.reset();
        }
        self.tuning.advance(frames);
        // A skip that reaches the next stride leaves the designs of this one behind, and the
        // strides it enters had offsets of zero.
        if self.stride.advance(frames) {
            self.driven = Driven::NONE;
        }
        self.modulated = self.driven.is_some();
    }

    /// Returns the gain, in dB, the bell comes to while the key is silent.
    ///
    /// It is 0 dB for a [`Downward`](DynamicMode::Downward) band whose threshold is above silence.
    /// An [`Upward`](DynamicMode::Upward) band lifts silence, within the range.
    ///
    /// See [`is_at_rest`](Self::is_at_rest) for an example.
    #[must_use]
    pub fn rest(&self) -> Db {
        let moved = self.rest_movement();
        Db::new(
            match self.design.mode {
                DynamicMode::Downward => -moved,
                DynamicMode::Upward => moved,
            }
            .into(),
        )
    }

    /// The movement in dB, positive, the curve asks for at the level of a silent key, within the
    /// range.
    fn rest_movement(&self) -> F {
        self.asked(F::from_unit(Db::FLOOR)).min(self.design.range)
    }

    /// The movement, in dB and before the range, the curve asks for at the level `db`.
    #[inline]
    fn asked(&self, db: F) -> F {
        self.asked_over(db, self.design.threshold)
    }

    /// As [`asked`](Self::asked) with `threshold` in place of the band's.
    #[inline]
    fn asked_over(&self, db: F, threshold: F) -> F {
        self.design.asked_over(db, threshold)
    }

    /// Moves the bell to the current movement at once, without the glide.
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
    pub fn jump_to_target(&mut self) {
        self.design_bell();
        self.bell.jump_to_target();
        self.tuning.jump_to_target();
    }

    /// Changes the settings. It does not allocate.
    ///
    /// [`retarget_clamped`](Self::retarget_clamped) moves bad values into range instead of refusing
    /// them.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::Design`] if the centre is not between 0 Hz and half the sample
    /// rate. Returns [`ControlsError::NotFinite`] if the threshold, knee or range is not finite.
    /// Returns [`ControlsError::OutOfRange`] if the threshold is past [`MAX_THRESHOLD`] either way,
    /// the knee is outside 0 to [`MAX_KNEE`] or the range outside 0 to
    /// [`MAX_RANGE`](DynamicEqControls::MAX_RANGE). Nothing changes then.
    ///
    /// # Examples
    ///
    /// A centre above half the sample rate is refused:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls};
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16))?;
    /// let high = DynamicEqControls { centre: Hz::new(30_000.0), ..DynamicEqControls::default() };
    /// assert!(eq.retarget(&high).is_err());
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    pub fn retarget(&mut self, controls: &DynamicEqControls) -> Result<(), ControlsError> {
        // The curve checks the threshold, ratio and knee.
        CompressorCurve::new(controls.threshold, controls.ratio, controls.knee)?;
        let range = within(
            "range",
            controls.range.get(),
            0.0,
            DynamicEqControls::MAX_RANGE.get(),
            "within 0 to 100 dB",
        )?;
        let band = KeyFilter::BandPass {
            cutoff: controls.centre,
            q: controls.q,
        };
        // The bell is designed at the extreme gain, so a refusal is at the control and not later.
        Svf::<f64>::peaking(controls.centre, controls.q, Db::new(range), self.rate)?;
        self.key.retarget(band)?;
        self.adopt(controls, controls.centre, controls.q, range);
        Ok(())
    }

    /// Changes the settings, moving a bad value into range instead of refusing it.
    ///
    /// A NaN centre reads as the low edge of the band, and a NaN threshold, knee or range as 0 dB.
    /// The centre and `Q` move into [`Svf`]'s ranges. Good settings act as
    /// with [`retarget`](Self::retarget). It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls};
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16))?;
    /// let high = DynamicEqControls { centre: Hz::new(30_000.0), ..DynamicEqControls::default() };
    /// eq.retarget_clamped(&high); // the centre moves under half the sample rate
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    pub fn retarget_clamped(&mut self, controls: &DynamicEqControls) {
        let band = Svf::<f64>::cutoff_range(self.rate);
        let centre = if controls.centre.get().is_nan() {
            *band.start()
        } else {
            Hz::new(
                controls
                    .centre
                    .get()
                    .clamp(band.start().get(), band.end().get()),
            )
        };
        let q = Q::clamped(
            controls
                .q
                .get()
                .clamp(Svf::<f64>::MIN_Q.get(), Svf::<f64>::MAX_Q.get()),
        );
        let range = clamp_db(controls.range, Db::UNITY, DynamicEqControls::MAX_RANGE).get();
        let clamped = DynamicEqControls {
            threshold: clamp_db(controls.threshold, -MAX_THRESHOLD, MAX_THRESHOLD),
            knee: clamp_db(controls.knee, Db::UNITY, MAX_KNEE),
            ..*controls
        };
        self.key
            .retarget_clamped(KeyFilter::BandPass { cutoff: centre, q });
        self.adopt(&clamped, centre, q, range);
    }

    /// Takes `controls` whose threshold and knee are in range, with the centre, `Q` and range (dB)
    /// checked or clamped, and the band-pass of the key already on.
    fn adopt(&mut self, controls: &DynamicEqControls, centre: Hz, q: Q, range: f64) {
        let design = self.design_of(controls, centre, q, range);
        // The bell is designed again for a new centre or `Q` though its gain is the same.
        if design.centre != self.design.centre || design.q != self.design.q {
            self.designed = None;
        }
        self.design = design;
        self.carried = self.carried.max(self.moved.get().abs());
    }

    /// The design of `controls` whose threshold and knee are in range, with the centre, `Q` and
    /// range (dB) checked or clamped.
    fn design_of(&self, controls: &DynamicEqControls, centre: Hz, q: Q, range: f64) -> Design<F> {
        Design {
            mode: controls.mode,
            centre,
            q,
            threshold: F::from_unit(controls.threshold),
            knee: F::from_unit(controls.knee),
            ratio: ratio_in(controls.ratio),
            range: F::from_design(range),
            threshold_db: controls.threshold.get(),
            range_db: range,
            times: controls.times,
            follower: Follower::new(controls.times, self.rate),
            mean: mean_of(centre, self.rate),
        }
    }

    /// The bell's coefficients at `gain` dB.
    fn bell_at(&self, gain: F) -> SvfCoefficients<F> {
        Svf::<F>::peaking_clamped(
            self.design.centre,
            self.design.q,
            Db::new(gain.into()),
            self.rate,
        )
        .into()
    }

    /// Whether a silent signal and key leave the bell's coefficients as they are.
    ///
    /// No ramp is in flight, and three gains design the bell's target: the one the curve asks for
    /// at silence, the one it asks for at the highest mean square a silent key can still reach (the
    /// present one, or the square of what the key filter can still put out), and the movement's.
    /// The mean square stays under that figure, the curve is monotone in it and the movement is a
    /// weighted mean of itself and what the curve asks, so every later gain lies among the three
    /// and, while the mean square is over 0 and so can read under [`Db::FLOOR`], the one the curve
    /// asks for far under it.
    fn is_bell_still(&self) -> bool {
        if self.bell.is_ramping() {
            return false;
        }
        let target = self.bell.target();
        let designs = |moved: F| {
            let gain = match self.design.mode {
                DynamicMode::Downward => -moved,
                DynamicMode::Upward => moved,
            };
            self.bell_at(gain) == target
        };
        let key = self.key.silent_level_bound();
        let mean = self.mean_square.get().max(key * key);
        let loudest = self.asked(level_db((F::lit(2.0) * mean).sqrt()));
        // A mean square on its way to 0 reads levels under `Db::FLOOR`, where the curve can ask
        // for another movement than it does of silence.
        let silent = mean == F::ZERO;
        designs(self.moved.get())
            && designs(self.rest_movement())
            && designs(loudest.min(self.design.range))
            && (silent
                || designs(
                    self.asked(F::from_design(UNDER_FLOOR))
                        .min(self.design.range),
                ))
    }

    /// The bell for the current gain: a design the filter ramps to.
    fn design_bell(&mut self) {
        let gain = self.signed();
        if self.designed == Some(gain) {
            return;
        }
        self.bell.retarget(self.bell_at(gain));
        self.tuning.retarget(Tuning {
            centre: self.design.centre.get(),
            q: self.design.q.get(),
            gain: gain.into(),
        });
        self.designed = Some(gain);
    }

    /// Returns no latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the band keeps moving after the input goes silent, to within `floor`.
    ///
    /// It is the longer of the bell's ringing and the movement coming to rest, counted from a key
    /// at full scale. It is an upper bound, and can be one release too long for a slow band.
    /// `floor` is usually [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR).
    ///
    /// # Unknown
    ///
    /// It returns [`Tail::Unknown`] while the filter can still change on silence: while it glides,
    /// and while the movement has not arrived. A movement falling to 0 dB arrives after up to about
    /// 45 release times. It also does after a call in which a signal moved a setting, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// Ringing from a wider range or a higher `Q` earlier can last longer than the current settings
    /// say, so the figure is at least that of the filter's state.
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
    // The movement starts when the detector's level, falling from a key at full scale (0 dB),
    // reaches the level at which the curve stops changing: under the threshold less half the knee
    // for [`Downward`](DynamicMode::Downward), where the cut ends, and under the threshold less
    // the range over the curve's slope and half the knee for [`Upward`](DynamicMode::Upward),
    // where the lift reaches its greatest (no lower than [`Db::FLOOR`]). The mean square falls with
    // the slower of its own pole and the key's band-pass ring (twice the band-pass's
    // spectral radius, in power), so the level falls by `-10 log10` of that decay in dB a
    // frame. The follower then takes `ceil(ln(floor) / ln(decay))` frames and one more of its
    // release (the slower of the attack and the release for an upward band, which moves toward
    // more), as [`Dynamics::tail`](crate::Dynamics::tail) counts them, and the bell takes up to
    // two intervals more to follow the movement (the design lands at the next interval and ramps
    // over one). A band with a range of 0 dB or a ratio of 1 does not move. The movement is counted from the range, past `floor` as
    // [`Dynamics::tail`](crate::Dynamics::tail) counts a gain's distance, with the range as the
    // lift at rest of an upward band. A key that is quieter than full scale
    // reaches the level sooner. The figure is an upper bound, which a band whose follower is
    // slow overstates by up to one release tail.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated || !self.is_bell_still() {
            return Tail::Unknown;
        }
        // The bell's own figure counts what its states carry from earlier designs.
        self.tail_of(&self.design, floor).max(self.bell.tail(floor))
    }

    /// Returns what [`tail`](Self::tail) would say once `controls` are applied, without applying
    /// them.
    ///
    /// It returns [`Tail::Unknown`] for a centre, `Q` or range that [`retarget`](Self::retarget)
    /// would refuse.
    ///
    /// # Examples
    ///
    /// A lower band rings longer, and the answer matches after the change:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16))?;
    /// let low = DynamicEqControls { centre: Hz::new(80.0), ..DynamicEqControls::default() };
    /// let asked = eq.tail_at(&low, TAIL_FLOOR);
    /// assert_ne!(asked, eq.tail(TAIL_FLOOR));
    /// eq.retarget(&low)?;
    /// eq.jump_to_target();
    /// assert_eq!(eq.tail(TAIL_FLOOR), asked);
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &DynamicEqControls, floor: Db) -> Tail {
        let range = controls.range.get();
        if !(0.0..=DynamicEqControls::MAX_RANGE.get()).contains(&range) {
            return Tail::Unknown;
        }
        if Svf::<f64>::peaking(controls.centre, controls.q, controls.range, self.rate).is_err() {
            return Tail::Unknown;
        }
        let design = self.design_of(controls, controls.centre, controls.q, range);
        let moved = design
            .asked_over(F::from_unit(Db::FLOOR), design.threshold)
            .min(design.range);
        let gain = match design.mode {
            DynamicMode::Downward => -moved,
            DynamicMode::Upward => moved,
        };
        let rest =
            Svf::<F>::peaking_clamped(design.centre, design.q, Db::new(gain.into()), self.rate);
        self.tail_of(&design, floor)
            .max(self.bell.tail_at(&rest.into(), floor))
    }

    fn tail_of(&self, design: &Design<F>, floor: Db) -> Tail {
        let range: f64 = design.range.into();
        let ring = {
            let bell_tail = |gain: f64| {
                let bell =
                    Svf::<F>::peaking_clamped(design.centre, design.q, Db::new(gain), self.rate);
                SvfCoefficients::from(bell).tail(floor)
            };
            bell_tail(range).max(bell_tail(-range))
        };
        // The curve's slope: 0 for a ratio of 1, which asks for no movement.
        let slope = F::ONE - F::ONE / design.ratio;
        if range == 0.0 || slope <= F::ZERO {
            return ring;
        }
        // The level, in dB a frame, the detector falls by once the key is silent.
        let key = Svf::<f64>::bandpass_clamped(design.centre, design.q, self.rate);
        let per_frame = (F::lit(-10.0) * design.mean.decay().log10())
            .min(F::lit(-20.0) * F::from_design(key.spectral_radius()).log10());
        let end = match design.mode {
            DynamicMode::Downward => {
                (design.threshold - F::lit(0.5) * design.knee).max(F::from_unit(Db::FLOOR))
            }
            DynamicMode::Upward => {
                (design.threshold - design.range / slope - F::lit(0.5) * design.knee)
                    .max(F::from_unit(Db::FLOOR))
            }
        };
        let detect = if per_frame > F::ZERO {
            let frames: f64 = (-end.min(F::ZERO) / per_frame).ceil().into();
            Tail::Finite(Samples::new((frames as usize).saturating_add(1)))
        } else {
            Tail::Unbounded
        };
        // A boosting band rests lifted by its range.
        let lift = match design.mode {
            DynamicMode::Downward => 0.0,
            DynamicMode::Upward => range,
        };
        let travel = design.range.max(self.moved.get().abs()).max(self.carried);
        let followed = gain_floor(floor, travel.into(), lift);
        let follow = match design.mode {
            DynamicMode::Downward => design.follower.release_tail(followed),
            DynamicMode::Upward => design
                .follower
                .release_tail(followed)
                .max(design.follower.attack_tail(followed)),
        };
        let bell = ramp_tail(Samples::new(2 * self.interval));
        detect.then(follow).then(bell).max(ring)
    }

    /// One frame of the detector: the key's `level` becomes the band's movement.
    #[inline]
    fn frame(&mut self, level: F) {
        let (mut mean, mut moved) = (self.mean_square, self.moved);
        self.step_movement(&mut mean, &mut moved, level);
        self.mean_square = mean;
        self.moved = moved;
    }

    /// The detector's mean square and the movement after one frame at the key's `level`.
    #[inline]
    fn step_movement(
        &self,
        mean_square: &mut OnePoleState<F>,
        moved: &mut OnePoleState<F>,
        level: F,
    ) {
        let d = &self.design;
        let x = level.min(F::from_design(MAX_KEY));
        let mean = d.mean.step(mean_square, x * x);
        let db = level_db((F::lit(2.0) * mean).sqrt());
        let curve = self.asked(db);
        d.follower.step(moved, curve.min(d.range));
    }

    /// Turns the block's input into its output, with the detector listening to `key`.
    ///
    /// Pass `block.input()` as the key for the band's own signal. `signals` moves the settings
    /// frame by frame ([`DynamicEqSignals`]). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the band's width, the key has
    /// another number of frames than the block, or a signal is shorter than the block. Nothing is
    /// processed then.
    ///
    /// See [`DynamicEq`] for an example.
    pub fn process(
        &mut self,
        signals: DynamicEqSignals<'_, F>,
        key: Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.bell.width();
        block.check_channels(width, width)?;
        expect_key(block, &key)?;
        let frames = block.frames();
        signals.check(frames)?;
        if frames == Samples::ZERO {
            return Ok(());
        }
        // Offsets of zero move nothing by any law, so with no design left from a stride in
        // progress the loop that reads no signal renders the same bits.
        let driven = self.modulated;
        self.modulated = self.driven.is_some() || !signals.is_zero(frames);
        if driven && !self.modulated {
            self.carried = self.carried.max(self.moved.get().abs());
        }
        if self.modulated {
            self.driven_frames(&signals, &key, block);
        } else {
            self.still_frames(&key, block);
        }
        Ok(())
    }

    /// The loop of [`process`](Self::process) that reads no signal.
    fn still_frames(&mut self, key: &Planes<'_, F>, block: &mut Block<'_, F>) {
        let frames = block.frames().get();
        let mut levels = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(self.interval - self.phase);
            let end = start + n;
            if self.phase == 0 {
                self.design_bell();
            }
            let levels = &mut levels[..n];
            self.key.levels(key, start..end, levels);
            for &level in levels.iter() {
                self.frame(level);
            }
            let ran = self.bell.process(&mut block.slice_mut(start..end));
            debug_assert!(ran.is_ok(), "the slice is the bell's width");
            self.tuning.advance(Samples::new(n));
            self.stride.advance(Samples::new(n));
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
    }

    /// The loop of [`process`](Self::process) whose controls move by the offsets of `signals`.
    fn driven_frames(
        &mut self,
        signals: &DynamicEqSignals<'_, F>,
        key: &Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) {
        let frames = block.frames().get();
        let d = self.design;
        let mut attack = DrivenPole::new(
            d.follower.attack_pole(),
            d.times.attack(),
            Seconds::ZERO,
            self.rate,
        );
        let mut release = DrivenPole::new(
            d.follower.release_pole(),
            d.times.release(),
            Seconds::ZERO,
            self.rate,
        );
        let limit = MAX_THRESHOLD.get();
        let most = DynamicEqControls::MAX_RANGE.get();
        // The detector's band-pass is always on: this is the design the key path runs.
        let still_band =
            SvfCoefficients::from(Svf::<F>::bandpass_clamped(d.centre, d.q, self.rate));
        let mut levels = [F::ZERO; CHUNK];
        let mut bells = [None; CHUNK];
        let mut bands = [still_band; CHUNK];
        let mut means = [d.mean; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(self.interval - self.phase);
            let end = start + n;
            if self.phase == 0 {
                self.design_bell();
            }
            let tuning = self.tuning.block(Samples::new(n));
            for (k, ((bell, band), mean)) in bells[..n]
                .iter_mut()
                .zip(&mut bands)
                .zip(&mut means)
                .enumerate()
            {
                if self.stride.is_anchor(k) {
                    self.drive(signals, start + k, tuning.value_at(k));
                }
                *bell = self.driven.bell;
                (*band, *mean) = self.driven.detector.unwrap_or((still_band, d.mean));
            }
            let levels = &mut levels[..n];
            self.key
                .levels_designed(key, start..end, levels, &bands[..n]);
            for (k, &level) in levels.iter().enumerate() {
                let i = start + k;
                let threshold = moved(&signals.threshold, d.threshold_db, i, -limit, limit)
                    .map_or(d.threshold, F::from_design);
                let range =
                    moved(&signals.range, d.range_db, i, 0.0, most).map_or(d.range, F::from_design);
                let follower = Follower::from_poles(
                    attack.pole_at(&signals.attack, i),
                    release.pole_at(&signals.release, i),
                );
                let x = level.min(F::from_design(MAX_KEY));
                let mean = means[k].step(&mut self.mean_square, x * x);
                let db = level_db((F::lit(2.0) * mean).sqrt());
                let curve = self.asked_over(db, threshold);
                follower.step(&mut self.moved, curve.min(range));
            }
            let ran = self
                .bell
                .process_choosing(&mut block.slice_mut(start..end), |k, ramped| {
                    bells[k].unwrap_or(ramped)
                });
            debug_assert!(ran.is_ok(), "the slice is the bell's width");
            self.stride.advance(Samples::new(n));
            // At an anchor the designs of the stride behind are of no more use.
            if self.stride.is_anchor(0) {
                self.driven = Driven::NONE;
            }
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
    }

    /// The designs of a stride whose first frame is `i` of `signals`, for a bell that ramps at
    /// `from`. A filter whose offsets move nothing keeps the design it has.
    fn drive(&mut self, signals: &DynamicEqSignals<'_, F>, i: usize, from: Tuning) {
        let band = Svf::<F>::cutoff_range(self.rate);
        let (low, high) = (band.start().get(), band.end().get());
        let moved_pair = |centre: f64, q: f64| {
            let to_centre = moved(&signals.centre, centre, i, low, high);
            let to_q = moved(&signals.q, q, i, MIN_Q.get(), MAX_Q.get());
            (to_centre.is_some() || to_q.is_some())
                .then(|| (to_centre.unwrap_or(centre), to_q.unwrap_or(q)))
        };
        let rate = self.rate;
        self.driven.bell = moved_pair(from.centre, from.q).map(|(centre, q)| {
            self.bell_designed
                .coefficients(bell_controls(centre, q, from.gain), rate)
        });
        self.driven.detector =
            moved_pair(self.design.centre.get(), self.design.q.get()).map(|(centre, q)| {
                let controls = SvfControls {
                    shape: SvfShape::BandPass,
                    cutoff: Hz::new(centre),
                    q: Q::clamped(q),
                };
                (
                    self.detector_designed.coefficients(controls, rate),
                    mean_of(Hz::new(centre), rate),
                )
            });
    }
}

impl<F: Float> StatefulProcessor for DynamicEq<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        // The ramp also carries the movement, which follows the sound: only the settings count.
        let now = self.tuning.now();
        now.centre != self.design.centre.get() || now.q != self.design.q.get()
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
