use tutti_buffers::{BlockMismatch, ChannelCount, Float, MaxBlock, PlanesMut};
use tutti_dsp_fir::FirError;
use tutti_dsp_fir::{BlockTooLong, Oversampler, OversamplerError, Oversampling, OversamplingPlan};
use tutti_dsp_interpolation::{Modulation, Offset, Ramp};
use tutti_units::{
    Amplitude, FrequencyRatio, Hz, ModulationIndex, PhaseIncrement, PhaseStep, Real, RunningPhase,
    SampleRate, SampleSpan, Samples, Unit,
};

/// The most operators an algorithm can have.
pub const MAX_OPERATORS: usize = 6;

/// A number of operators, from 1 to 6.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::OperatorCount;
///
/// assert_eq!(OperatorCount::new(2).map(OperatorCount::get), Some(2));
/// assert_eq!(OperatorCount::new(7), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 6))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct OperatorCount(u8);

/// The number of an operator in an [`Algorithm`], from 0 to 5.
///
/// Operators are computed in this order.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::Operator;
///
/// assert!(Operator::new(5).is_some());
/// assert!(Operator::new(6).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 0, max = 5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Operator(u8);

/// A connection: the output of `modulator` moves the phase of `target`.
///
/// A route from an operator to itself is its *feedback*.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Route {
    /// The operator whose output modulates.
    pub modulator: Operator,
    /// The operator whose phase it moves. It is not numbered below the modulator.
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

/// The wiring of an FM voice: which operator modulates which, and which you hear.
///
/// An *operator* is one sine oscillator. A *modulator* bends the phase of another, which adds
/// harmonics to it. A *carrier* is an operator whose output is part of the sound.
///
/// A modulator reaches only operators numbered at or above its own (its own number is feedback). So
/// computing them in order computes each modulator before its target.
///
/// # Examples
///
/// Two common wirings, and a custom one:
///
/// ```
/// use tutti_dsp_synthesis::{Algorithm, Operator, OperatorCount, Route};
///
/// let two = OperatorCount::new(2).unwrap();
/// let (first, second) = (Operator::new(0).unwrap(), Operator::new(1).unwrap());
/// assert!(Algorithm::chain(two).has_route(first, second));
/// assert!(Algorithm::parallel(two).is_carrier(first));
///
/// let routes = [Route { modulator: first, target: second }];
/// let custom = Algorithm::try_from((two, &routes[..], &[second][..])).unwrap();
/// assert_eq!(custom, Algorithm::chain(two));
/// ```
///
/// # Errors
///
/// `try_from` takes the operator count, the routes and the carriers. It returns an
/// [`AlgorithmError`] if one of them names an operator at or past the count, if a route runs to a
/// lower-numbered operator, or if there is no carrier.
///
/// # Serde
///
/// With the `serde` feature an algorithm is saved as its `count`, its `routes` (by target, then
/// modulator) and its `carriers`. Loading goes through `try_from`, so the same things are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Algorithm {
    count: OperatorCount,
    /// Bit `j` of entry `k` is set when operator `j` modulates operator `k`.
    modulated_by: [u8; MAX_OPERATORS],
    /// Bit `k` is set when operator `k` is a carrier.
    carriers: u8,
}

impl Algorithm {
    /// Returns a chain: operator 0 modulates 1, which modulates 2, and so on. The last is the only
    /// carrier.
    ///
    /// See [`Algorithm`] for an example.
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

    /// Returns a wiring with no modulation, where every operator is a carrier. It is a sum of
    /// sines.
    ///
    /// See [`Algorithm`] for an example.
    #[must_use]
    pub fn parallel(count: OperatorCount) -> Self {
        Self {
            count,
            modulated_by: [0; MAX_OPERATORS],
            carriers: ((1u16 << count.get()) - 1) as u8,
        }
    }

    /// Returns how many operators it has.
    #[must_use]
    pub const fn count(&self) -> OperatorCount {
        self.count
    }

    /// Returns `true` if `modulator` modulates `target`. The same operator twice asks about
    /// feedback.
    ///
    /// See [`Algorithm`] for an example.
    #[must_use]
    pub fn has_route(&self, modulator: Operator, target: Operator) -> bool {
        self.modulated_by[usize::from(target.get())] >> modulator.get() & 1 == 1
    }

    /// Returns `true` if `operator` is a carrier: you hear its output.
    ///
    /// See [`Algorithm`] for an example.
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

/// How an operator's frequency follows the note.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OperatorFrequency {
    /// A multiple of the voice's frequency.
    Ratio(FrequencyRatio),
    /// A frequency of its own, whatever note the voice plays.
    Fixed(Hz),
}

/// One operator's frequency and level.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperatorSpec {
    /// How the operator's frequency follows the voice's.
    pub frequency: OperatorFrequency,
    /// For a carrier, its volume in the output. For a modulator, how strongly it modulates, as a
    /// share of the index; a share past `1e6` is taken as `1e6`.
    pub level: Amplitude,
}

impl OperatorSpec {
    /// Returns an operator at `frequency` and full level.
    ///
    /// See [`FmVoice`] for an example.
    #[must_use]
    pub const fn new(frequency: OperatorFrequency) -> Self {
        Self {
            frequency,
            level: Amplitude::UNITY,
        }
    }
}

/// The sound of an FM voice: an [`Algorithm`] and the settings of each of its operators.
///
/// [`voice`](Self::voice) makes a playable [`FmVoice`] from it. See that type for an example.
///
/// # Serde
///
/// With the `serde` feature a patch is saved as its `algorithm` and one [`OperatorSpec`] for each
/// operator it has. Loading refuses any other number of them.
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
    /// Creates a patch with every operator at the voice's frequency and full level.
    ///
    /// See [`FmVoice`] for an example.
    #[must_use]
    pub const fn new(algorithm: Algorithm) -> Self {
        Self {
            algorithm,
            operators: [OperatorSpec::new(OperatorFrequency::Ratio(FrequencyRatio::UNISON));
                MAX_OPERATORS],
        }
    }

    /// Returns the patch with `operators[k]` as operator `k`'s settings.
    ///
    /// Settings past the algorithm's count are not used, and an operator without one keeps its
    /// default.
    ///
    /// See [`FmVoice`] for an example.
    #[must_use]
    pub fn with_operators(mut self, operators: &[OperatorSpec]) -> Self {
        let count = usize::from(self.algorithm.count.get());
        for (slot, spec) in self.operators[..count].iter_mut().zip(operators) {
            *slot = *spec;
        }
        self
    }

    /// Returns the algorithm.
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Creates a voice of this patch, ready to play.
    ///
    /// It runs at `rate`, computes internally at the multiple of it that `oversampling` asks for,
    /// and takes blocks of at most `max_block` frames. It starts at the
    /// [default settings](FmControls::DEFAULT) with every phase at 0. A new level, index or
    /// feedback takes `steps` frames to arrive; 0 means at once.
    ///
    /// # Errors
    ///
    /// Returns an error if no filter for the oversampling fits the rate ([`Oversampling::plan`]).
    ///
    /// See [`FmVoice`] for an example.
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

/// The settings of an [`FmVoice`] that you change while it plays.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmControls {
    /// The note's frequency, which an operator's [`Ratio`](OperatorFrequency::Ratio) multiplies.
    ///
    /// One that is not finite plays at 0 Hz. One past the Nyquist frequency of the internal rate
    /// runs at that frequency.
    pub frequency: Hz,
    /// The output volume. A new value arrives over the voice's `steps`.
    pub level: Amplitude,
    /// The *modulation index* `I`: how far, in radians, a modulator at full level swings the phase
    /// it moves. The higher it is, the brighter the sound.
    ///
    /// It glides like [`level`](Self::level). Past `1e6` it plays as `1e6`.
    pub index: ModulationIndex,
    /// How far, in radians, an operator routed to itself bends its own phase.
    ///
    /// It glides like [`level`](Self::level). Past `1e6` it plays as `1e6`.
    pub feedback: ModulationIndex,
}

impl FmControls {
    /// 440 Hz at full level, with no modulation and no feedback.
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

/// Per-frame changes for [`FmVoice::process_modulated`], at the output's rate.
///
/// Both are required. A signal of zeros changes nothing.
#[derive(Clone, Copy, Debug)]
pub struct FmSignals<'a, F> {
    /// Added to [`FmControls::frequency`], in hertz ([`Offset::Linear`]) or octaves
    /// ([`Offset::Octaves`]). Operators at a [`Fixed`](OperatorFrequency::Fixed) frequency ignore
    /// it.
    pub frequency: Modulation<'a, F>,
    /// Added to [`FmControls::index`], in radians. The sum is kept between 0 and `1e6`.
    pub index: Modulation<'a, F>,
}

/// Why [`FmVoice::process_modulated`] produced nothing.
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

/// A voice made by *frequency modulation*: sine waves that bend each other's phase.
///
/// This is the sound of electric pianos and bells from 1980s synthesizers. Two sines are enough for
/// a rich tone, and the [`index`](FmControls::index) says how rich.
///
/// # Examples
///
/// A modulator at the note's frequency into a carrier ten times higher:
///
/// ```
/// use tutti_buffers::MaxBlock;
/// use tutti_dsp_fir::{Oversampling, OversamplingFactor};
/// use tutti_dsp_synthesis::{
///     Algorithm, FmControls, FmPatch, OperatorCount, OperatorFrequency, OperatorSpec,
/// };
/// use tutti_units::{FrequencyRatio, Hz, ModulationIndex, SampleRate, Samples};
///
/// // 1. The patch: which operators there are and how they connect.
/// let ratio = |r| OperatorFrequency::Ratio(FrequencyRatio::new(r).unwrap());
/// let patch = FmPatch::new(Algorithm::chain(OperatorCount::new(2).unwrap()))
///     .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(10.0))]);
///
/// // 2. A voice of it, computing at twice the sample rate.
/// let mut voice = patch
///     .voice::<f32>(
///         Oversampling::new(OversamplingFactor::X2),
///         SampleRate::HZ_48000,
///         MaxBlock::new(Samples::new(64)).unwrap(),
///         Samples::new(480),
///     )
///     .unwrap();
///
/// // 3. The note, and play.
/// voice.retarget(&FmControls {
///     frequency: Hz::new(440.0),
///     index: ModulationIndex::new(2.0).unwrap(),
///     ..FmControls::DEFAULT
/// });
/// voice.jump_to_target();
/// let mut block = [0.0f32; 64];
/// voice.process(&mut block).unwrap();
/// assert!(block.iter().any(|&y| y != 0.0));
/// ```
///
/// # Aliasing and latency
///
/// Modulation makes many harmonics, some above half the sample rate, where they would come out as
/// wrong pitches (aliasing). So the voice computes at a multiple of the rate and filters on the way
/// down, through an [`Oversampler`]. What still folds back is at the level of the filter's
/// stopband.
///
/// The filter delays the output by [`delay`](Self::delay) frames.
///
/// # Changing settings while playing
///
/// A new frequency does not click, because every operator carries on from its phase. Level, index
/// and feedback move in a straight line and arrive on the last of the `steps` frames given at
/// creation, however the stream is cut into blocks. Do not smooth them again yourself.
///
/// # Memory
///
/// Creating and cloning a voice allocate. Nothing else does.
///
/// # Algorithm
///
/// An operator is `y = sin(2 pi phi + m)`, the form of the DX7's operators, for its phase `phi` and
/// a modulation `m` in radians. A modulator `j` of operator `k` adds `I level_j y_j` to `m_k`.
///
/// An operator that modulates itself adds `beta (y[n-1] + y[n-2]) / 2`, the average of its last two
/// outputs, which damps the oscillation a one-sample feedback falls into. The output is the sum of
/// `level y` over the carriers, times the voice's level.
///
/// With a carrier at `fc` and a modulator at `fm` of full level, the spectrum is
/// `sum_k J_k(I) sin(2 pi (fc + k fm) t)`, where `J_k` is the Bessel function of the first kind.
///
/// # Background
///
/// J. Chowning, "The Synthesis of Complex Audio Spectra by Means of Frequency Modulation" (1973),
/// and Julius O. Smith, *Spectral Audio Signal Processing*, "Frequency Modulation (FM) Synthesis".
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

    /// Returns how many frames the output lags behind: the delay of the half-band filters
    /// ([`OversamplingPlan::down_delay`]).
    #[must_use]
    pub fn delay(&self) -> SampleSpan {
        self.oversampler.plan().down_delay()
    }

    /// Sets the frequency, level, index and feedback for the next block. This never allocates.
    ///
    /// See [`FmVoice`] for an example.
    pub fn retarget(&mut self, controls: &FmControls) {
        self.stack.retarget(controls, self.high_rate);
    }

    /// Moves level, index and feedback to their new values at once.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so that the voice does not fade in.
    pub fn jump_to_target(&mut self) {
        self.stack.jump_to_target();
    }

    /// Returns every phase to 0 and empties the filters.
    pub fn restart(&mut self) {
        self.stack.restart();
        self.oversampler.reset();
    }

    /// Fills `output` with the next samples, replacing what was in it.
    ///
    /// If a NaN or an infinity gets into the feedback or the filters, the block that has it is
    /// passed on and the next one starts from silence. The phases run on. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockTooLong`] if `output` is longer than the voice's `max_block`. Nothing is
    /// produced then.
    ///
    /// See [`FmVoice`] for an example.
    pub fn process(&mut self, output: &mut [F]) -> Result<(), BlockTooLong> {
        self.render(output, |_| (None, None))
    }

    /// Like [`process`](Self::process), with the frequency and index moved frame by frame.
    ///
    /// Frame `i` of a signal belongs to frame `i` of `output` before the [`delay`](Self::delay), as
    /// a note's onset does. The offsets are added to the settings and are not smoothed.
    ///
    /// The output does not depend on how the stream is cut into blocks. With signals of zeros it is
    /// `process`, bit for bit. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`FmProcessError::TooLong`] as `process` does, and [`FmProcessError::Signal`] if a
    /// signal is shorter than `output`. Nothing is produced then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::MaxBlock;
    /// use tutti_dsp_fir::{Oversampling, OversamplingFactor};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_dsp_synthesis::{Algorithm, FmPatch, FmSignals, OperatorCount};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let patch = FmPatch::new(Algorithm::chain(OperatorCount::new(2).unwrap()));
    /// let mut voice = patch
    ///     .voice::<f32>(
    ///         Oversampling::new(OversamplingFactor::X2),
    ///         SampleRate::HZ_48000,
    ///         MaxBlock::new(Samples::new(64)).unwrap(),
    ///         Samples::new(0),
    ///     )
    ///     .unwrap();
    /// // One octave up for the whole block.
    /// let octave = [1.0f32; 64];
    /// let zeros = [0.0f32; 64];
    /// let signals = FmSignals {
    ///     frequency: Modulation { law: Offset::Octaves, frames: &octave },
    ///     index: Modulation { law: Offset::Linear, frames: &zeros },
    /// };
    /// let mut block = [0.0f32; 64];
    /// voice.process_modulated(signals, &mut block).unwrap();
    /// ```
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
