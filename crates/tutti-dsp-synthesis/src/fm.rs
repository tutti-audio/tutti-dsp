use tutti_buffers::{BlockMismatch, ChannelCount, Float, MaxBlock, PlanesMut};
use tutti_dsp_fir::FirError;
use tutti_dsp_fir::{BlockTooLong, Oversampler, OversamplerError, Oversampling, OversamplingPlan};
use tutti_dsp_interpolation::{Modulation, Offset, Ramp};
use tutti_units::{
    Amplitude, FrequencyRatio, Hz, ModulationIndex, PhaseIncrement, PhaseStep, Real, RunningPhase,
    SampleRate, SampleSpan, Samples, Unit,
};

/// The most operators an algorithm has.
pub const MAX_OPERATORS: usize = 6;

/// How many operators an [`Algorithm`] has: `1..=6`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 6))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct OperatorCount(u8);

/// An operator's place in an [`Algorithm`]: `0..=5`. Operators are evaluated in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 0, max = 5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Operator(u8);

/// One operator modulating another: the output of `modulator` moves the phase of `target`. A
/// route from an operator to itself is its feedback.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Route {
    /// The operator whose output modulates.
    pub modulator: Operator,
    /// The operator whose phase it moves; not below the modulator.
    pub target: Operator,
}

/// Why an [`Algorithm`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum AlgorithmError {
    /// A route or a carrier names an operator the algorithm does not have.
    #[error("operator {} is not one of the {} operators", .operator.get(), .count.get())]
    NoSuchOperator {
        /// The operator named.
        operator: Operator,
        /// How many operators the algorithm has.
        count: OperatorCount,
    },
    /// A route runs from an operator to one evaluated before it.
    #[error("operator {} cannot modulate operator {}, which is evaluated first", .route.modulator.get(), .route.target.get())]
    Backwards {
        /// The route.
        route: Route,
    },
    /// No operator is a carrier, so the voice would be silent.
    #[error("an algorithm needs a carrier")]
    NoCarrier,
}

/// Which operator modulates which, and which are carriers.
///
/// A modulator reaches only operators at its own index or above (the same index is feedback), so
/// evaluating the operators in index order evaluates every modulator before its target.
///
/// # Serde
///
/// With the `serde` feature an algorithm saves as its `count`, its `routes` (by target, then
/// modulator) and its `carriers`, and is read back through the [`TryFrom`] of those, so a route or
/// carrier past the count, a route running backwards and an algorithm with no carrier are refused
/// with their [`AlgorithmError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Algorithm {
    count: OperatorCount,
    /// Bit `j` of entry `k` is set when operator `j` modulates operator `k`.
    modulated_by: [u8; MAX_OPERATORS],
    /// Bit `k` is set when operator `k` is a carrier.
    carriers: u8,
}

impl Algorithm {
    /// Operator 0 modulates 1, which modulates 2, and so on; the last is the only carrier.
    #[must_use]
    pub fn chain(count: OperatorCount) -> Self {
        let mut modulated_by = [0u8; MAX_OPERATORS];
        for (k, routed) in modulated_by
            .iter_mut()
            .enumerate()
            .take(usize::from(count.get()))
            .skip(1)
        {
            *routed = 1 << (k - 1);
        }
        Self {
            count,
            modulated_by,
            carriers: 1 << (count.get() - 1),
        }
    }

    /// No operator modulates another and every one is a carrier: an additive sum of sines.
    #[must_use]
    pub fn parallel(count: OperatorCount) -> Self {
        Self {
            count,
            modulated_by: [0; MAX_OPERATORS],
            carriers: ((1u16 << count.get()) - 1) as u8,
        }
    }

    /// How many operators it has.
    #[must_use]
    pub const fn count(&self) -> OperatorCount {
        self.count
    }

    /// Whether `modulator` modulates `target` (the same operator is its feedback).
    #[must_use]
    pub fn has_route(&self, modulator: Operator, target: Operator) -> bool {
        self.modulated_by[usize::from(target.get())] >> modulator.get() & 1 == 1
    }

    /// Returns whether `operator` is a carrier: its output goes to the voice's output and does not
    /// only modulate others.
    #[must_use]
    pub fn is_carrier(&self, operator: Operator) -> bool {
        self.carriers >> operator.get() & 1 == 1
    }
}

/// An algorithm of `count` operators with modulation `routes`, whose operators in `carriers` are
/// the carriers: those whose output is part of the voice's sound.
///
/// # Errors
///
/// A route or carrier naming an operator at or past `count`, a route running to an operator below
/// its modulator, or no carrier.
impl TryFrom<(OperatorCount, &[Route], &[Operator])> for Algorithm {
    type Error = AlgorithmError;

    fn try_from(
        (count, routes, carriers): (OperatorCount, &[Route], &[Operator]),
    ) -> Result<Self, AlgorithmError> {
        let check = |operator: Operator| {
            if operator.get() < count.get() {
                Ok(())
            } else {
                Err(AlgorithmError::NoSuchOperator { operator, count })
            }
        };
        let mut modulated_by = [0u8; MAX_OPERATORS];
        for &route in routes {
            check(route.modulator)?;
            check(route.target)?;
            if route.modulator > route.target {
                return Err(AlgorithmError::Backwards { route });
            }
            modulated_by[usize::from(route.target.get())] |= 1 << route.modulator.get();
        }
        let mut heard = 0u8;
        for &carrier in carriers {
            check(carrier)?;
            heard |= 1 << carrier.get();
        }
        if heard == 0 {
            return Err(AlgorithmError::NoCarrier);
        }
        Ok(Self {
            count,
            modulated_by,
            carriers: heard,
        })
    }
}

/// The saved form of an [`Algorithm`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Algorithm")]
struct AlgorithmForm {
    count: OperatorCount,
    routes: alloc::vec::Vec<Route>,
    carriers: alloc::vec::Vec<Operator>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Algorithm {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let operators = (0..self.count.get()).filter_map(Operator::new);
        let routes = operators
            .clone()
            .flat_map(|target| {
                operators
                    .clone()
                    .map(move |modulator| Route { modulator, target })
            })
            .filter(|route| self.has_route(route.modulator, route.target))
            .collect();
        AlgorithmForm {
            count: self.count,
            routes,
            carriers: operators
                .filter(|&operator| self.is_carrier(operator))
                .collect(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Algorithm {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let AlgorithmForm {
            count,
            routes,
            carriers,
        } = AlgorithmForm::deserialize(deserializer)?;
        Self::try_from((count, routes.as_slice(), carriers.as_slice()))
            .map_err(serde::de::Error::custom)
    }
}

/// How an operator's frequency follows the voice's.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OperatorFrequency {
    /// A multiple of the voice's frequency.
    Ratio(FrequencyRatio),
    /// A frequency of its own, whatever the voice plays.
    Fixed(Hz),
}

/// One operator's frequency and level.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperatorSpec {
    /// How the operator's frequency follows the voice's.
    pub frequency: OperatorFrequency,
    /// A carrier's gain in the output, and a modulator's share of the index.
    /// As a modulator's share of the index, one past `1e6` is taken as `1e6`.
    pub level: Amplitude,
}

impl OperatorSpec {
    /// An operator at `frequency`, unity level.
    #[must_use]
    pub const fn new(frequency: OperatorFrequency) -> Self {
        Self {
            frequency,
            level: Amplitude::UNITY,
        }
    }
}

/// An [`Algorithm`] and each of its operators' [`OperatorSpec`]: what a voice is made from.
///
/// # Serde
///
/// With the `serde` feature a patch saves as its `algorithm` and the specs of its operators, one
/// for each the algorithm has, and is read back refusing any other number of specs: the specs past
/// the count are not part of the patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmPatch {
    algorithm: Algorithm,
    operators: [OperatorSpec; MAX_OPERATORS],
}

/// The saved form of an [`FmPatch`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "FmPatch")]
struct FmPatchForm {
    algorithm: Algorithm,
    operators: alloc::vec::Vec<OperatorSpec>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for FmPatch {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        FmPatchForm {
            algorithm: self.algorithm,
            operators: self.operators[..usize::from(self.algorithm.count.get())].to_vec(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for FmPatch {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let FmPatchForm {
            algorithm,
            operators,
        } = FmPatchForm::deserialize(deserializer)?;
        if operators.len() != usize::from(algorithm.count.get()) {
            return Err(serde::de::Error::invalid_length(
                operators.len(),
                &"one spec for each operator of the algorithm",
            ));
        }
        Ok(Self::new(algorithm).with_operators(&operators))
    }
}

impl FmPatch {
    /// A patch of `algorithm`, every operator at the voice's frequency (a ratio of 1) and unity
    /// level.
    #[must_use]
    pub const fn new(algorithm: Algorithm) -> Self {
        Self {
            algorithm,
            operators: [OperatorSpec::new(OperatorFrequency::Ratio(FrequencyRatio::UNISON));
                MAX_OPERATORS],
        }
    }

    /// The first operators' specs, in order: `operators[k]` is operator `k`'s. Specs past the
    /// algorithm's count are not used, and an operator without one keeps its default.
    #[must_use]
    pub fn with_operators(mut self, operators: &[OperatorSpec]) -> Self {
        let count = usize::from(self.algorithm.count.get());
        for (slot, spec) in self.operators[..count].iter_mut().zip(operators) {
            *slot = *spec;
        }
        self
    }

    /// The algorithm.
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// A voice of this patch at `rate`, oversampled as `oversampling` says, for blocks of at most
    /// `max_block` frames, at the default controls with every phase at 0. A new
    /// [`level`](FmControls::level), [`index`](FmControls::index) or
    /// [`feedback`](FmControls::feedback) takes `steps` base-rate frames to arrive; 0 steps is at
    /// once.
    ///
    /// # Errors
    ///
    /// When no half-band filter fits the rate ([`Oversampling::plan`]).
    pub fn voice<F: Float>(
        &self,
        oversampling: Oversampling,
        rate: SampleRate,
        max_block: MaxBlock,
        steps: Samples,
    ) -> Result<FmVoice<F>, FirError> {
        FmVoice::new(*self, oversampling, rate, max_block, steps)
    }
}

/// The deepest modulation a voice plays, in radians: an index, a feedback, a modulator's level and
/// an index with its offset are each taken as no more than it. It is far past any use, and keeps
/// every sum of modulations finite in `f32`.
const MAX_DEPTH: f64 = 1e6;

/// The live controls of an [`FmVoice`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmControls {
    /// The voice's frequency, which an operator's [`Ratio`](OperatorFrequency::Ratio) multiplies.
    /// One that is not finite plays at 0 Hz; one past the oversampled Nyquist runs the phase at
    /// the Nyquist.
    pub frequency: Hz,
    /// The output's gain; the voice moves to a new one in a line over its `steps`.
    pub level: Amplitude,
    /// The index of modulation `I`, in radians, of a modulator at unity level; it moves like
    /// [`level`](Self::level). One past `1e6` rad plays as `1e6`.
    pub index: ModulationIndex,
    /// The feedback `beta`, in radians, of every operator the algorithm routes to itself; it moves
    /// like [`level`](Self::level). One past `1e6` rad plays as `1e6`.
    pub feedback: ModulationIndex,
}

impl FmControls {
    /// 440 Hz at unity level, with no modulation and no feedback.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
        level: Amplitude::UNITY,
        index: ModulationIndex::MIN,
        feedback: ModulationIndex::MIN,
    };
}

impl Default for FmControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The signals of [`FmVoice::process_modulated`]: an offset of the voice's frequency and one of
/// the index, one value per frame of the output's rate. Both are required; a signal of zeros moves
/// nothing.
#[derive(Clone, Copy, Debug)]
pub struct FmSignals<'a, F> {
    /// The offset of [`FmControls::frequency`], in Hz ([`Offset::Linear`]) or octaves
    /// ([`Offset::Octaves`]). An operator at a [`Fixed`](OperatorFrequency::Fixed) frequency does
    /// not follow it.
    pub frequency: Modulation<'a, F>,
    /// The offset of [`FmControls::index`], in radians; the sum is taken between 0 and `1e6`.
    pub index: Modulation<'a, F>,
}

/// Why [`FmVoice::process_modulated`] rendered nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum FmProcessError {
    /// The block is longer than the voice was built for.
    #[error(transparent)]
    TooLong(#[from] BlockTooLong),
    /// A signal is shorter than the block.
    #[error(transparent)]
    Signal(#[from] BlockMismatch),
}

/// The operators at the oversampled rate, one sample at a time, and the ramps of the controls that
/// move.
#[derive(Clone, Debug)]
struct Stack<F: Real> {
    patch: FmPatch,
    /// The voice's frequency as last set, which a signal offsets.
    frequency: Hz,
    /// The phase step of each operator at the oversampled rate.
    steps: [PhaseStep; MAX_OPERATORS],
    phases: [RunningPhase; MAX_OPERATORS],
    /// Each operator's last two outputs, newest first.
    history: [[F; 2]; MAX_OPERATORS],
    /// An operator's level, the share of the index its output swings the phases by.
    share: [F; MAX_OPERATORS],
    /// The level of each carrier's output; 0 for a modulator.
    gain: [F; MAX_OPERATORS],
    /// The voice's level, the index and the feedback, each over `steps` oversampled frames.
    level: Ramp<F>,
    index: Ramp<F>,
    feedback: Ramp<F>,
}

impl<F: Real> Stack<F> {
    /// The stack of `patch`, whose ramps take `steps` oversampled frames.
    fn new(patch: FmPatch, steps: Samples) -> Self {
        Self {
            patch,
            frequency: FmControls::DEFAULT.frequency,
            steps: [PhaseStep::ZERO; MAX_OPERATORS],
            phases: [RunningPhase::ZERO; MAX_OPERATORS],
            history: [[F::ZERO; 2]; MAX_OPERATORS],
            share: [F::ZERO; MAX_OPERATORS],
            gain: [F::ZERO; MAX_OPERATORS],
            level: Ramp::new(F::from_unit(FmControls::DEFAULT.level)).with_steps(steps),
            index: Ramp::new(F::from_unit(FmControls::DEFAULT.index)).with_steps(steps),
            feedback: Ramp::new(F::from_unit(FmControls::DEFAULT.feedback)).with_steps(steps),
        }
    }

    fn retarget(&mut self, controls: &FmControls, rate: SampleRate) {
        let algorithm = self.patch.algorithm;
        self.frequency = controls.frequency;
        self.steps = self.steps_at(controls.frequency, rate);
        for k in 0..usize::from(algorithm.count.get()) {
            let spec = self.patch.operators[k];
            let level = F::from_unit(spec.level);
            self.share[k] = F::from_design(spec.level.get().min(MAX_DEPTH));
            self.gain[k] = if algorithm.carriers >> k & 1 == 1 {
                level
            } else {
                F::ZERO
            };
        }
        self.level.retarget(F::from_unit(controls.level));
        let depth = |index: ModulationIndex| F::from_design(index.get().min(MAX_DEPTH));
        self.index.retarget(depth(controls.index));
        self.feedback.retarget(depth(controls.feedback));
    }

    /// The phase step of each operator at the oversampled `rate` for a voice at `voice` Hz.
    fn steps_at(&self, voice: Hz, rate: SampleRate) -> [PhaseStep; MAX_OPERATORS] {
        let mut steps = [PhaseStep::ZERO; MAX_OPERATORS];
        let count = usize::from(self.patch.algorithm.count.get());
        for (step, spec) in steps.iter_mut().zip(&self.patch.operators).take(count) {
            let frequency = match spec.frequency {
                OperatorFrequency::Ratio(ratio) => voice * ratio,
                OperatorFrequency::Fixed(hz) => hz,
            };
            let cycles = PhaseIncrement::from_frequency(
                Hz::finite(frequency.get()).unwrap_or(Hz::ZERO),
                rate,
            )
            .clamp(PhaseIncrement::ZERO, PhaseIncrement::NYQUIST);
            *step = PhaseStep::from(cycles);
        }
        steps
    }

    fn jump_to_target(&mut self) {
        self.level.jump_to_target();
        self.index.jump_to_target();
        self.feedback.jump_to_target();
    }

    /// Silences the recursion: every operator's output history. The phases run on.
    fn silence(&mut self) {
        self.history = [[F::ZERO; 2]; MAX_OPERATORS];
    }

    fn restart(&mut self) {
        self.phases = [RunningPhase::ZERO; MAX_OPERATORS];
        self.silence();
    }

    /// Whether every word of the recursion is finite.
    fn is_finite(&self) -> bool {
        self.history.iter().flatten().all(|y| y.is_finite())
    }

    /// The next output sample at the voice's `level`, the `index` of modulation and the
    /// `feedback`.
    #[inline]
    fn tick(&mut self, level: F, index: F, feedback: F) -> F {
        let algorithm = self.patch.algorithm;
        let half = F::lit(0.5);
        let mut out = F::ZERO;
        let mut y = [F::ZERO; MAX_OPERATORS];
        for k in 0..usize::from(algorithm.count.get()) {
            let routed = algorithm.modulated_by[k];
            let mut modulation = F::ZERO;
            for (j, &yj) in y.iter().enumerate().take(k) {
                if routed >> j & 1 == 1 {
                    modulation += self.share[j] * index * yj;
                }
            }
            if routed >> k & 1 == 1 {
                let [y1, y2] = self.history[k];
                modulation += feedback * half * (y1 + y2);
            }
            let angle = F::TAU * F::from_phase(self.phases[k]) + modulation;
            y[k] = angle.sin();
            self.history[k] = [y[k], self.history[k][0]];
            self.phases[k] = self.phases[k].wrapping_add(self.steps[k]);
            out += self.gain[k] * y[k];
        }
        level * out
    }
}

/// A phase-modulation (FM) voice: operators that modulate one another's phase, an [`FmPatch`] run
/// at a multiple of the rate through an [`Oversampler`] and brought back to the base rate.
///
/// J. Chowning, "The Synthesis of Complex Audio Spectra by Means of Frequency Modulation" (1973),
/// and Julius O. Smith, *Spectral Audio Signal Processing*, "Frequency Modulation (FM) Synthesis".
/// An operator is a sine at a frequency whose phase a modulation `m`, in radians, moves:
/// `y = sin(2 pi phi + m)`, the form of the DX7's operators. A modulator `j` of an operator `k`
/// adds `I level_j y_j` to `m_k`, for the index of modulation `I` ([`FmControls::index`]) and the
/// modulator's `level` ([`OperatorSpec::level`]); an operator that modulates itself adds its
/// feedback `beta (y[n-1] + y[n-2]) / 2`, the average of its last two outputs
/// ([`FmControls::feedback`]), which damps the period-2 oscillation a one-sample feedback falls
/// into. The output is the sum of the carriers, each at `level y`, scaled by the voice's own level.
///
/// A two-operator voice with a carrier at `fc` and a sine modulator at `fm` of unit level has the
/// line spectrum `sum_k J_k(I) sin(2 pi (fc + k fm) t)`, where `J_k` is the Bessel function of the
/// first kind of order `k` (Chowning): the index is the modulation depth in radians and the
/// width of the sidebands follows it. The sidebands reach well past the carrier, so the voice runs at a
/// multiple of the rate through an [`Oversampler`] and comes back to the base rate through its
/// half-band filters, which leave what folds back at the level of their stopband.
///
/// The [`Algorithm`] fixes which operator modulates which and which are carriers. Operators are
/// evaluated in index order and an operator is modulated only by those below it (or by itself), so
/// a loop between operators cannot be written.
///
/// Built on the control side for one rate and block size, where it allocates (so does a
/// `clone`); nothing it holds grows. The block it renders is delayed by
/// [`delay`](Self::delay) base frames, the half-band filters' linear-phase delay. The phases run on
/// across a [`retarget`](Self::retarget), so a change of frequency does not click on the phase.
/// The voice owns the ramps of its [`level`](FmControls::level), [`index`](FmControls::index) and
/// [`feedback`](FmControls::feedback): each moves in a line, one step per oversampled frame, and
/// reaches a new value on the last of the `steps` base-rate frames the voice was built with,
/// whatever the blocks' cuts; do not smooth them again outside.
///
/// # Examples
///
/// ```
/// use tutti_buffers::MaxBlock;
/// use tutti_dsp_fir::{Oversampling, OversamplingFactor};
/// use tutti_dsp_synthesis::{Algorithm, FmControls, FmPatch, OperatorCount, OperatorFrequency,
///     OperatorSpec};
/// use tutti_units::{FrequencyRatio, Hz, ModulationIndex, SampleRate, Samples};
///
/// // A modulator at the voice's frequency into a carrier at ten times it.
/// let ratio = |r| OperatorFrequency::Ratio(FrequencyRatio::new(r).unwrap());
/// let patch = FmPatch::new(Algorithm::chain(OperatorCount::new(2).unwrap()))
///     .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(10.0))]);
/// let mut voice = patch
///     .voice::<f32>(
///         Oversampling::new(OversamplingFactor::X2),
///         SampleRate::HZ_48000,
///         MaxBlock::new(Samples::new(64)).unwrap(),
///         Samples::new(480),
///     )
///     .unwrap();
/// voice.retarget(&FmControls {
///     frequency: Hz::new(1_000.0),
///     index: ModulationIndex::new(2.0).unwrap(),
///     ..FmControls::DEFAULT
/// });
/// let mut block = [0.0f32; 64];
/// voice.process(&mut block).unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct FmVoice<F: Float> {
    stack: Stack<F>,
    oversampler: Oversampler<F>,
    high_rate: SampleRate,
}

impl<F: Float> FmVoice<F> {
    fn new(
        patch: FmPatch,
        oversampling: Oversampling,
        rate: SampleRate,
        max_block: MaxBlock,
        steps: Samples,
    ) -> Result<Self, FirError> {
        let plan: OversamplingPlan = oversampling.plan(rate)?;
        // A ramp steps once per oversampled frame, so it takes the factor's multiple of the steps.
        let high_steps = Samples::new(steps.get().saturating_mul(plan.factor().get()));
        let mut voice = Self {
            stack: Stack::new(patch, high_steps),
            high_rate: plan.high_rate(),
            oversampler: plan.oversampler(ChannelCount::MONO, max_block),
        };
        voice.retarget(&FmControls::DEFAULT);
        Ok(voice)
    }

    /// The delay of the output behind the operators' own phase, in base frames: the half-band
    /// filters' linear-phase delay ([`OversamplingPlan::down_delay`]).
    #[must_use]
    pub fn delay(&self) -> SampleSpan {
        self.oversampler.plan().down_delay()
    }

    /// Sets the controls the next block renders from: the level, the index and the feedback move
    /// from where they are to the new ones over the voice's steps. Allocates nothing.
    pub fn retarget(&mut self, controls: &FmControls) {
        self.stack.retarget(controls, self.high_rate);
    }

    /// Moves the level, the index and the feedback to their targets immediately, skipping the
    /// transition. Call it after the first `retarget` so the voice starts at its settings and does
    /// not fade in.
    pub fn jump_to_target(&mut self) {
        self.stack.jump_to_target();
    }

    /// Back to the start: every phase at 0 and every history silent. Allocates nothing.
    pub fn restart(&mut self) {
        self.stack.restart();
        self.oversampler.reset();
    }

    /// Renders `output.len()` frames, overwriting `output`, and silences the recursion (the
    /// operators' feedback and the half-band filters, not the phases) if a NaN or an infinity
    /// reached it: the block that wrote one is passed on and the next starts from silence. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockTooLong`] when `output` is longer than the block the voice was built for; nothing
    /// is rendered.
    pub fn process(&mut self, output: &mut [F]) -> Result<(), BlockTooLong> {
        self.render(output, |_| (None, None))
    }

    /// [`process`](Self::process) with the frequency and the index moved by `signals`, frame `i` of
    /// a signal at frame `i` of `output` (before the [`delay`](Self::delay), as a note's onset is).
    /// The offsets are added to the controls every frame and are not ramped: the frequency's to the
    /// frequency last set, the index's to the index as it ramps. The phases run on, so a moving
    /// frequency does not click. An offset is kept for the oversampled frames of its frame, and
    /// the output does not depend on where the stream is cut into blocks. With signals of zeros it
    /// is `process`, bit for bit. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`FmProcessError::TooLong`] as `process`, and [`FmProcessError::Signal`] when a signal is
    /// shorter than `output`; nothing is rendered then.
    pub fn process_modulated(
        &mut self,
        signals: FmSignals<'_, F>,
        output: &mut [F],
    ) -> Result<(), FmProcessError> {
        let frames = Samples::new(output.len());
        signals.frequency.check(frames)?;
        signals.index.check(frames)?;
        self.render(output, |i| {
            let offset = signals.frequency.offset(i);
            let frequency = (offset != 0.0).then_some((signals.frequency.law, offset));
            let by = signals.index.offset(i);
            let index = (by != 0.0).then_some((signals.index.law, by));
            (frequency, index)
        })?;
        Ok(())
    }

    /// Renders `output`; `moved` gives a frame's offset of the frequency, with its law, and of the
    /// index.
    fn render(
        &mut self,
        output: &mut [F],
        moved: impl Fn(usize) -> (Option<(Offset, f64)>, Option<(Offset, f64)>),
    ) -> Result<(), BlockTooLong> {
        let frames = Samples::new(output.len());
        let factor = self.oversampler.plan().factor().get();
        let mut high = self.oversampler.open(frames)?;
        let plane = high.plane_mut(0);
        let n = Samples::new(plane.len());
        let (level, index, feedback) = (
            self.stack.level.block(n),
            self.stack.index.block(n),
            self.stack.feedback.block(n),
        );
        let set = self.stack.steps;
        let mut index_by = None;
        for (i, y) in plane.iter_mut().enumerate() {
            if i % factor == 0 {
                let (frequency, by) = moved(i / factor);
                index_by = by;
                self.stack.steps = frequency.map_or(set, |(law, by)| {
                    let voice = Hz::new(law.apply(self.stack.frequency.get(), by));
                    self.stack.steps_at(voice, self.high_rate)
                });
            }
            let mut depth = index.value_at(i);
            if let Some((law, by)) = index_by {
                let base: f64 = depth.into();
                // `max` first, so a NaN sum is 0; `clamp` would keep it.
                let sum = law.apply(base, by).max(0.0);
                depth = F::from_design(sum.min(MAX_DEPTH));
            }
            *y = self
                .stack
                .tick(level.value_at(i), depth, feedback.value_at(i));
        }
        self.stack.steps = set;
        // The block is `frames` long and the oversampler is mono: the only refusal is a length
        // past the maximum, which `open` already refused.
        let mut view = PlanesMut::mono(output);
        if let Err(OversamplerError::TooLong(refused)) = self.oversampler.downsample(&mut view) {
            return Err(refused);
        }
        if !self.stack.is_finite() {
            self.stack.silence();
            self.oversampler.reset();
        }
        Ok(())
    }
}

// Hashable, as the other errors are.
const _: () = {
    const fn hash<T: core::hash::Hash>() {}
    hash::<FmProcessError>();
};

#[cfg(test)]
mod tests;
