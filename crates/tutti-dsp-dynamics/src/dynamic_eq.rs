use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::{OnePole, OnePoleState, Section, Svf, SvfCoefficients, SvfState};
use tutti_units::{
    Ballistics, CompressionRatio, Db, Hz, Latency, Q, SampleRate, Samples, Seconds, Tail,
};

use crate::Follower;
use crate::common::{CHUNK, MAX_KNEE, MAX_THRESHOLD, UNDER_FLOOR, clamp_db, level_db, ramp_tail};
use crate::curve::{CompressorCurve, gain_reduction, ratio_in, upward_gain_lift};
use crate::error::{ControlsError, within};
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// How many periods of the band's centre the detector's mean square is smoothed over.
const DETECTOR_PERIODS: f64 = 8.0;

/// The longest time constant of the detector's mean square: 25 ms, for a band whose centre is low.
const DETECTOR_MAX: Seconds = Seconds::new(0.025);

/// The largest key amplitude the detector squares: 1e15, whose square is finite in `f32`.
const MAX_KEY: f64 = 1.0e15;

/// Whether a [`DynamicEq`] turns its band down (when loud) or up (when quiet).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DynamicMode {
    /// The band is turned down while its level is over the threshold, as a compressor does (a
    /// de-esser, a resonance tamer).
    #[default]
    Downward,
    /// The band is lifted while its level is under the threshold, as an upward compressor does.
    Upward,
}

/// The controls of a [`DynamicEq`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicEqControls {
    /// The centre of the band, above 0 Hz and below Nyquist.
    pub centre: Hz,
    /// The quality of the band: of the bell and of the band-pass the detector measures the signal
    /// through.
    pub q: Q,
    /// Whether the band is turned down or lifted.
    pub mode: DynamicMode,
    /// The band's level over (downward) or under (upward) which it moves.
    pub threshold: Db,
    /// The soft knee's width, 0 to 400 dB.
    pub knee: Db,
    /// The ratio of the compressor's curve, at least 1, or `None` for no limit: the band moves by
    /// the whole `range` as soon as the level is past the threshold. With the `serde` feature a
    /// `None` saves as `null`; a missing field is an error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub ratio: Option<CompressionRatio>,
    /// How fast the band's gain moves toward more movement (attack) and less (release).
    pub times: Ballistics,
    /// The most the band moves, from 0 to [`MAX_RANGE`](Self::MAX_RANGE) (100 dB).
    pub range: Db,
}

impl DynamicEqControls {
    /// The most gain a band moves: 100 dB either way, the extreme its bell is designed to.
    pub const MAX_RANGE: Db = Db::new(100.0);
}

impl Default for DynamicEqControls {
    /// A band that does nothing: 1 kHz, Butterworth Q, ratio 1, a range of 12 dB.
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
    follower: Follower<F>,
    mean: OnePole<F>,
}

/// The bell: a peaking [`Svf`] section for each channel whose coefficients ramp between designs, as a
/// [`Filter`](tutti_dsp_section::Filter) of it runs, with its states in the band's view for the test
/// of rest.
#[derive(Clone, Debug)]
struct Bell<F: Float> {
    width: ChannelCount,
    coefficients: Ramp<SvfCoefficients<F>>,
    states: Box<[SvfState<F>]>,
}

impl<F: Float> Bell<F> {
    fn new(width: ChannelCount, initial: SvfCoefficients<F>, steps: Samples) -> Self {
        Self {
            width,
            coefficients: Ramp::new(initial).steps(steps),
            states: vec![SvfState::default(); width.count()].into_boxed_slice(),
        }
    }

    fn retarget(&mut self, to: SvfCoefficients<F>) {
        self.coefficients.retarget(to);
    }

    fn jump_to_target(&mut self) {
        self.coefficients.jump_to_target();
    }

    fn reset(&mut self) {
        self.states.fill(SvfState::default());
    }

    /// Whether the ramp is still and every state is 0.
    fn is_at_rest(&self) -> bool {
        !self.coefficients.is_moving()
            && self.states.iter().all(|state| state.get() == [F::ZERO; 2])
    }

    /// One block through the bell: the coefficients advance a step a frame while they ramp, so the
    /// output does not depend on how the stream is cut, and a channel whose state is not finite
    /// resets after the block.
    fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let ramp = self.coefficients.block(frames);
        let blended = ramp.blended().get();
        let target = ramp.target();
        for (c, state) in self.states.iter_mut().enumerate() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let (x_blended, x_rest) = x.split_at(blended);
            let (y_blended, y_rest) = y.split_at_mut(blended);
            for (i, (y, &x)) in y_blended.iter_mut().zip(x_blended).enumerate() {
                *y = ramp.at(i).tick(state, x);
            }
            for (y, &x) in y_rest.iter_mut().zip(x_rest) {
                *y = target.tick(state, x);
            }
            if !SvfCoefficients::<F>::is_finite(state) {
                *state = SvfState::default();
            }
        }
        Ok(())
    }
}

/// One band of dynamic equalization: a peaking filter (a bell) at a centre whose gain moves with the
/// level of the signal in its own band.
///
/// The detector reads the signal through a band-pass at the bell's centre and `Q`, takes its mean
/// square over eight periods of the centre (at most 25 ms), and turns the root of twice that, the
/// amplitude of a sine of the same power, into decibels. The curve of a compressor
/// ([`CompressorCurve`], or its mirror for [`Upward`](DynamicMode::Upward)) turns the level into a
/// movement, limited to the range, and a [`Follower`] smooths it with the attack and the release. The
/// bell's gain is minus the movement (downward) or plus it (upward).
///
/// The bell is a state-variable section ([`Svf::peaking`]): a coefficient set that moves is safe
/// there where a direct form can diverge. Its coefficients are recomputed every `interval` frames
/// and ramp between the designs over the interval, so the output is the same however the signal is
/// split into blocks. With the gain at 0 dB the bell is the identity, bit for bit.
///
/// The key is the signal itself (pass `block.input()`) or a side-chain. There is no latency; the [`tail`](Self::tail)
/// is the longer of the bell's ring-out at the largest boost and cut and the band's movement coming to rest. A NaN or an infinity in the key reads as
/// quiet; one in the signal resets the bell's channel after the block.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls};
/// use tutti_units::{CompressionRatio, Db, SampleRate, Samples};
///
/// let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16)).unwrap();
/// eq.retarget(&DynamicEqControls {
///     threshold: Db::new(-20.0),
///     ratio: Some(CompressionRatio::new(4.0).unwrap()),
///     ..DynamicEqControls::default()
/// })
/// .unwrap();
///
/// // A 1 kHz sine at -10 dB, 20 dB over the threshold: the band turns down by the range, 12 dB.
/// let input: Vec<f32> = (0..4_800)
///     .map(|n| 0.316 * (core::f64::consts::TAU * 1_000.0 * f64::from(n) / 48_000.0).sin() as f32)
///     .collect();
/// let mut output = vec![0.0f32; 4_800];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// eq.process(block.input(), &mut block).unwrap();
/// let peak = |x: &[f32]| x[4_320..].iter().fold(0.0f32, |p, &y| p.max(y.abs()));
/// assert!(peak(&output) < 0.5 * peak(&input));
/// ```
#[derive(Clone, Debug)]
pub struct DynamicEq<F: Float> {
    rate: SampleRate,
    interval: usize,
    design: Design<F>,
    key: KeyPath<F>,
    mean_square: OnePoleState<F>,
    /// The movement in dB, positive.
    moved: OnePoleState<F>,
    bell: Bell<F>,
    /// The bell's gain the filter is aimed at, in dB, or `None` before the first design.
    designed: Option<F>,
    /// The frames since the last design.
    phase: usize,
}

impl<F: Float> DynamicEq<F> {
    /// A band of `width` channels at `rate` that does nothing until [`retarget`](Self::retarget),
    /// whose bell's coefficients are recomputed every `interval` frames (a smaller value tracks the
    /// level faster and costs more; 16 is a good figure) and ramped between.
    /// Allocates. Do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// [`ControlsError::OutOfRange`] for an interval of 0 or one over 64 frames and
    /// [`ControlsError::Design`] for a rate under 2 kHz, where the default centre has no bell.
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
                follower: Follower::HOLD,
                mean: OnePole::HOLD,
            },
            key: KeyPath::new(width, rate),
            mean_square: OnePoleState::ZERO,
            moved: OnePoleState::ZERO,
            bell: Bell::new(width, identity, interval),
            designed: None,
            phase: 0,
        };
        eq.retarget(&controls)?;
        eq.jump_to_target();
        Ok(eq)
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.bell.width
    }

    /// The gain of the bell now, in dB: minus the movement for [`Downward`](DynamicMode::Downward),
    /// plus it for [`Upward`](DynamicMode::Upward). The reading to show on a display.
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

    /// Back to silence: the detector and the bell's state empty, no movement, the bell at its
    /// centre's identity. Allocates nothing.
    pub fn reset(&mut self) {
        self.mean_square = OnePoleState::ZERO;
        self.moved = OnePoleState::ZERO;
        self.phase = 0;
        self.bell.reset();
        self.key.reset();
        self.jump_to_target();
    }

    /// Whether the band has come to rest on a silent signal and key: one more frame of them changes
    /// no state but the design interval ([`advance`](Self::advance) moves that), so that a stretch of
    /// silence leaves the band as it is, bit for bit, and a node that has run silence until this is
    /// true can report idle and skip, calling `advance` with the frames it skipped. The detector's
    /// mean square and the movement (with the remainder its pole keeps) are fixed points of a
    /// silent frame, the bell is designed for the movement and not ramping, and the ring of the key's
    /// band-pass and of the bell has ended (every state is 0). A movement toward a
    /// rest that is not 0 lands on it exactly, later than [`tail`](Self::tail) at -120 dB says;
    /// the mean square falls to the smallest floats and is at rest only once the renderer's
    /// flush-to-zero has taken it to 0. Costs a step of the detector and the follower and a pass
    /// over the states, and allocates nothing.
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

    /// Moves the design interval on as `frames` frames of silence would, for a band that is
    /// [`at rest`](Self::is_at_rest): the detector, the movement and the bell stay, and the frames
    /// since the last design move, so that the design the sound that comes back makes falls where
    /// a run of that silence puts it. A band that skips a stretch of silence calls it with the
    /// frames it skipped. Allocates nothing.
    pub fn advance(&mut self, frames: Samples) {
        self.phase = (self.phase + frames.get() % self.interval) % self.interval;
    }

    /// The gain of the bell, in dB, it comes to rest at while the key is silent: 0 dB for a
    /// [`Downward`](DynamicMode::Downward) band whose curve leaves silence alone, minus the
    /// movement the curve asks of silence for one that does not, and plus it for an
    /// [`Upward`](DynamicMode::Upward) band, within the range.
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

    /// The movement in dB, positive, the curve asks for at the level of a silent key, within the range.
    fn rest_movement(&self) -> F {
        self.asked(F::from_unit(Db::FLOOR)).min(self.design.range)
    }

    /// The movement, in dB and before the range, the curve asks for at the level `db`.
    #[inline]
    fn asked(&self, db: F) -> F {
        let d = &self.design;
        match d.mode {
            DynamicMode::Downward => gain_reduction(db, d.threshold, d.ratio, d.knee),
            DynamicMode::Upward => upward_gain_lift(db, d.threshold, d.ratio, d.knee),
        }
    }

    /// Rests the bell on the design of the current movement now.
    pub fn jump_to_target(&mut self) {
        self.design_bell();
        self.bell.jump_to_target();
    }

    /// Aims at `controls`. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::Design`] for a centre that is not above 0 Hz and below Nyquist,
    /// [`ControlsError::NotFinite`] for a threshold, knee or range that is not finite, and
    /// [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`]), a knee outside 0 to 400 dB ([`MAX_KNEE`]) or a range outside 0 to
    /// 100 dB ([`DynamicEqControls::MAX_RANGE`]). Nothing changes then.
    /// [`retarget_clamped`](Self::retarget_clamped) moves the controls into their ranges instead of
    /// refusing them.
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

    /// As [`retarget`](Self::retarget) with the centre moved into
    /// [`Svf::cutoff_range`](tutti_dsp_section::Svf::cutoff_range), the `Q` into
    /// [`Svf::MIN_Q`](tutti_dsp_section::Svf::MIN_Q) up to
    /// [`Svf::MAX_Q`](tutti_dsp_section::Svf::MAX_Q), the threshold into 400 dB either way
    /// ([`MAX_THRESHOLD`]), the knee into 0 to 400 dB ([`MAX_KNEE`]) and the range into 0 to 100
    /// dB ([`DynamicEqControls::MAX_RANGE`]), so no controls are refused. A centre that is NaN reads
    /// as the lower edge of the band and a threshold, knee or range that is NaN as 0 dB. Controls
    /// that [`retarget`](Self::retarget) accepts take effect as they do there. Allocates nothing.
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
    }

    /// The design of `controls` whose threshold and knee are in range, with the centre, `Q` and range
    /// (dB) checked or clamped.
    fn design_of(&self, controls: &DynamicEqControls, centre: Hz, q: Q, range: f64) -> Design<F> {
        // A centre is inside the rate's range, so it has a period.
        let tau = centre.period().map_or(DETECTOR_MAX, |period| {
            (period * DETECTOR_PERIODS).min(DETECTOR_MAX)
        });
        Design {
            mode: controls.mode,
            centre,
            q,
            threshold: F::from_unit(controls.threshold),
            knee: F::from_unit(controls.knee),
            ratio: ratio_in(controls.ratio),
            range: F::from_design(range),
            follower: Follower::new(controls.times, self.rate),
            mean: OnePole::from_time_constant(Some(tau), self.rate),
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
    fn bell_stays(&self) -> bool {
        if self.bell.coefficients.is_moving() {
            return false;
        }
        let target = self.bell.coefficients.target();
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
        self.designed = Some(gain);
    }

    /// No latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the signal goes silent the band keeps moving, to `floor`: the longer of the
    /// bell's ring-out at the largest boost or cut the range allows, and the band's movement
    /// coming to rest. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// The movement starts when the detector's level, falling from a key at full scale (0 dB),
    /// reaches the level at which the curve stops changing: under the threshold less half the knee
    /// for [`Downward`](DynamicMode::Downward), where the cut ends, and under the threshold less
    /// the range over the curve's slope and half the knee for [`Upward`](DynamicMode::Upward),
    /// where the lift reaches its greatest (no lower than [`Db::FLOOR`]). The mean square falls with
    /// the slower of its own pole and the key's band-pass ring (twice the band-pass's
    /// spectral radius, in power), so the level falls by `-10 log10` of that decay in dB a
    /// frame. The follower then takes `ceil(ln(floor) / ln(decay))` frames and one more of its
    /// release (the slower of the attack and the release for an upward band, which moves toward
    /// more), as [`Dynamics::tail`](crate::Dynamics::tail) counts them, and the bell takes up to
    /// two intervals more to follow the movement (the design lands at the next interval and ramps
    /// over one). A band with a range of 0 dB or a ratio of 1 does not move. A key that is quieter than full scale
    /// reaches the level sooner. The figure is an upper bound, which a band whose follower is
    /// slow overstates by up to one release tail.
    ///
    /// The answer is [`Tail::Unknown`] while the bell can still move on silence: while its
    /// coefficients ramp, before new controls are designed, and while the movement or the
    /// detector's level would still design other coefficients than silence does. A section whose
    /// coefficients change from frame to frame is a different system at each frame, and no frozen
    /// design bounds its ring-out. A movement falling to 0 dB designs the coefficients of 0 dB, bit
    /// for bit, after up to about 45 release time constants.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if !self.bell_stays() {
            return Tail::Unknown;
        }
        self.tail_of(&self.design, floor)
    }

    /// The tail [`tail`](Self::tail) reports once `controls` are taken and the bell has come to
    /// rest, without changing the band. [`Tail::Unknown`] for a centre, `Q` or range that [`retarget`](Self::retarget) would
    /// refuse.
    ///
    /// # Examples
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
        self.tail_of(
            &self.design_of(controls, controls.centre, controls.q, range),
            floor,
        )
    }

    fn tail_of(&self, design: &Design<F>, floor: Db) -> Tail {
        let range: f64 = design.range.into();
        let ring = {
            let at = |gain: f64| {
                let bell =
                    Svf::<F>::peaking_clamped(design.centre, design.q, Db::new(gain), self.rate);
                SvfCoefficients::from(bell).tail(floor)
            };
            at(range).max(at(-range))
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
        let follow = match design.mode {
            DynamicMode::Downward => design.follower.release_tail(floor),
            DynamicMode::Upward => design
                .follower
                .release_tail(floor)
                .max(design.follower.attack_tail(floor)),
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

    /// Runs the block's input into its output through the bell, the detector listening to `key`
    /// (`block.input()` for the band's own signal). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the band's width or the key has channels
    /// at another frame count than the block. Nothing is processed then.
    pub fn process(
        &mut self,
        key: Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.bell.width;
        block.check_channels(width, width)?;
        expect_key(block, &key)?;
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
            self.key.levels(&key, start..end, levels);
            for &level in levels.iter() {
                self.frame(level);
            }
            let ran = self.bell.process(&mut block.slice_mut(start..end));
            debug_assert!(ran.is_ok(), "the slice is the bell's width");
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
