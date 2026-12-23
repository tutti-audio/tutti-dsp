use alloc::boxed::Box;
use alloc::vec;

use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{
    Amplitude, FrequencyRatio, Hz, OutOfRange, Phase, Real, SampleRate, Samples, Unit,
};

/// The most partials a bank has.
pub const MAX_PARTIALS: usize = 256;

/// How many partials a bank has: `1..=256`.
///
/// `new` refuses a count outside the range and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 256))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PartialCount(u16);

/// One partial: a multiple of the played frequency at an amplitude and a starting phase.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Partial {
    /// The partial's frequency over the bank's.
    pub ratio: FrequencyRatio,
    /// The amplitude of its sine.
    pub amplitude: Amplitude,
    /// Where its sine starts, in cycles of the partial itself: 0 is `sin`, 0.5 is `-sin`, 0.25 is
    /// `cos`.
    pub phase: Phase,
}

impl Partial {
    /// A sine at `ratio` of the played frequency, at `amplitude`, starting at phase 0.
    #[must_use]
    pub const fn new(ratio: FrequencyRatio, amplitude: Amplitude) -> Self {
        Self {
            ratio,
            amplitude,
            phase: Phase::START,
        }
    }

    /// The partial starting at `phase` (in cycles of the partial itself).
    #[must_use]
    pub const fn with_phase(self, phase: Phase) -> Self {
        Self { phase, ..self }
    }
}

/// A waveform whose Fourier series [`Partials::harmonics`] builds.
///
/// Each series is the waveform of peak 1, so its partial amplitudes are the Fourier coefficients
/// `b_n = (1/pi) integral_{-pi}^{pi} f(x) sin(n x) dx` of the sine series of `f`, and its mean
/// square is the Parseval sum `sum b_n^2 / 2` that the waveform's own mean square bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HarmonicSeries {
    /// The falling ramp `f(x) = (pi - x) / pi` on `0 < x < 2 pi`: every harmonic `n` at
    /// `2 / (pi n)`. Its mean square is 1/3. The rising ramp is its negative.
    Sawtooth,
    /// The square wave `f = 1` on `0 < x < pi` and `-1` on `pi < x < 2 pi`: the odd harmonics `n`
    /// at `4 / (pi n)`. Its mean square is 1.
    Square,
    /// The triangle `f(x) = 2 x / pi` on `|x| <= pi/2`, peaking at `x = pi/2`: the odd harmonics
    /// `n = 2 k + 1` at `8 / (pi^2 n^2)`, the ones with odd `k` negative (a phase of half a
    /// cycle). Its mean square is 1/3.
    Triangle,
}

impl HarmonicSeries {
    /// The harmonic number of the `k`th partial, counting from 0.
    fn harmonic(self, k: usize) -> usize {
        match self {
            Self::Sawtooth => k + 1,
            Self::Square | Self::Triangle => 2 * k + 1,
        }
    }

    /// How many partials of the series lie below the Nyquist when its fundamental is `frequency`
    /// at `rate`, at most [`MAX_PARTIALS`]; `None` when not even the fundamental does, or when
    /// `frequency` is not finite and above zero.
    #[must_use]
    pub fn count_below_nyquist(self, frequency: Hz, rate: SampleRate) -> Option<PartialCount> {
        let f = frequency.get();
        if !(f.is_finite() && f > 0.0) {
            return None;
        }
        // The harmonics `n` with `n f < rate / 2`; counted down from the cap so no float rounds a
        // count.
        let below = |n: usize| (n as f64) * f < rate.get() / 2.0;
        let count = (0..MAX_PARTIALS)
            .take_while(|&k| below(self.harmonic(k)))
            .count();
        PartialCount::new(count as u16)
    }
}

/// A half cycle: the phase of `-sin`.
const HALF_CYCLE: Phase = match Phase::new(0.5) {
    Some(phase) => phase,
    None => Phase::START,
};

/// The partials of an [`AdditiveBank`]: between 1 and [`MAX_PARTIALS`] of them.
///
/// # Serde
///
/// With the `serde` feature the partials save as a sequence and are read back through
/// [`TryFrom`], so an empty sequence or one longer than [`MAX_PARTIALS`] is refused.
#[derive(Clone, Debug, PartialEq)]
pub struct Partials(Box<[Partial]>);

/// The bank's partials, in order.
///
/// # Errors
///
/// When the slice is empty or longer than [`MAX_PARTIALS`]; the error carries the count that was
/// refused (saturated at `u16::MAX`).
impl TryFrom<&[Partial]> for Partials {
    type Error = OutOfRange<PartialCount>;

    fn try_from(partials: &[Partial]) -> Result<Self, Self::Error> {
        PartialCount::try_from(u16::try_from(partials.len()).unwrap_or(u16::MAX))?;
        Ok(Self(partials.into()))
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Partials {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Partials {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let partials = <alloc::vec::Vec<Partial> as serde::Deserialize>::deserialize(deserializer)?;
        Self::try_from(partials.as_slice()).map_err(serde::de::Error::custom)
    }
}

impl Partials {
    /// The first `count` partials of `series`, at the amplitudes of its Fourier series (see
    /// [`HarmonicSeries`]), each starting at the phase the series gives it. Allocates.
    #[must_use]
    pub fn harmonics(series: HarmonicSeries, count: PartialCount) -> Self {
        use core::f64::consts::PI;
        let partials: Box<[Partial]> = (0..usize::from(count.get()))
            .map(|k| {
                let n = series.harmonic(k) as f64;
                let (amplitude, phase) = match series {
                    HarmonicSeries::Sawtooth => (2.0 / (PI * n), Phase::START),
                    HarmonicSeries::Square => (4.0 / (PI * n), Phase::START),
                    HarmonicSeries::Triangle => (
                        8.0 / (PI * PI * n * n),
                        // `(-1)^k` is the sign of the series: a half cycle on the odd `k`.
                        if k % 2 == 1 { HALF_CYCLE } else { Phase::START },
                    ),
                };
                Partial::new(
                    // `n` is at least 1 and at most 511, and the amplitude is positive and
                    // finite, so both are in range.
                    FrequencyRatio::new(n).unwrap_or(FrequencyRatio::UNISON),
                    Amplitude::new(amplitude).unwrap_or(Amplitude::UNITY),
                )
                .with_phase(phase)
            })
            .collect();
        Self(partials)
    }

    /// How many partials there are.
    #[must_use]
    pub fn count(&self) -> PartialCount {
        // The length was checked against the range when the partials were built.
        PartialCount::new(self.0.len() as u16).unwrap_or(PartialCount::MAX)
    }

    /// The partials, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[Partial] {
        &self.0
    }
}

impl AsRef<[Partial]> for Partials {
    fn as_ref(&self) -> &[Partial] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a Partials {
    type Item = &'a Partial;
    type IntoIter = core::slice::Iter<'a, Partial>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// The live controls of an [`AdditiveBank`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdditiveControls {
    /// The frequency each partial's ratio multiplies; one that is not finite plays nothing.
    pub frequency: Hz,
    /// The output's gain: the bank moves to a new one in a line over its `steps`.
    pub level: Amplitude,
}

impl AdditiveControls {
    /// 440 Hz at unity level.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
        level: Amplitude::UNITY,
    };
}

impl Default for AdditiveControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Additive synthesis: a bank of sine partials at one rate, each a ratio of the played frequency at
/// an amplitude, summed.
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Additive Synthesis": a sound is a sum of
/// sinusoids, each with its own frequency and amplitude. Each partial here is an exact
/// [`Oscillator`] sine, so the output holds the partials and nothing else, and the spectrum of a
/// block of whole periods has a line at each partial's frequency of exactly its amplitude. A
/// partial at or above the Nyquist is not played, so no partial folds back.
///
/// Built on the control side, where it allocates (so does a `clone`); nothing it holds grows. A
/// partial that is dropped for being at or above the Nyquist keeps its phase while it is silent,
/// so it resumes in phase when the frequency drops, and the phases run on across a
/// [`retarget`](Self::retarget), so a change of frequency does not click; only
/// [`restart`](Self::restart) returns the phases to where the partials start.
///
/// The bank owns the ramp of its [`level`](AdditiveControls::level), which moves in a line over
/// the `steps` frames the bank was built with and reaches the new level on the last of them,
/// whatever the blocks' cuts; do not smooth the level again outside. A change of the set of
/// partials played (a partial crossing the Nyquist) takes effect at the start of the next block,
/// all at once.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{AdditiveBank, AdditiveControls, Partial, Partials};
/// use tutti_units::{Amplitude, FrequencyRatio, Hz, SampleRate, Samples};
///
/// // A square wave's first two partials: odd harmonics at 1/n.
/// let partials = [
///     Partial::new(FrequencyRatio::new(1.0).unwrap(), Amplitude::new(1.0).unwrap()),
///     Partial::new(FrequencyRatio::new(3.0).unwrap(), Amplitude::new(1.0 / 3.0).unwrap()),
/// ];
/// let mut bank = AdditiveBank::<f32>::new(
///     Partials::try_from(&partials[..]).unwrap(),
///     SampleRate::HZ_48000,
///     Samples::new(480),
/// );
/// bank.retarget(&AdditiveControls { frequency: Hz::new(1_000.0), ..AdditiveControls::DEFAULT });
/// let mut block = [0.0f32; 48];
/// bank.process(&mut block);
/// assert_eq!(block[0], 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct AdditiveBank<F: Real> {
    partials: Partials,
    rate: SampleRate,
    oscillators: Box<[Oscillator]>,
    /// Each partial's phase step and amplitude; an amplitude of 0 is a partial that is not played.
    steps: Box<[(OscillatorStep<F>, F)]>,
    /// The output gain, which moves toward the level of the controls.
    level: Ramp<F>,
}

impl<F: Real> AdditiveBank<F> {
    /// A bank of `partials` at `rate`, at the default controls, every partial at its starting
    /// phase. A new [`level`](AdditiveControls::level) takes `steps` frames to arrive; 0 steps is
    /// at once. Allocates, so call it when setting up and not from a real-time audio callback.
    #[must_use]
    pub fn new(partials: Partials, rate: SampleRate, steps: Samples) -> Self {
        let n = partials.0.len();
        let oscillators = Self::oscillators(&partials);
        let mut bank = Self {
            partials,
            rate,
            oscillators,
            steps: vec![(OscillatorStep::new(Hz::ZERO, rate), F::ZERO); n].into(),
            level: Ramp::new(F::from_unit(AdditiveControls::DEFAULT.level)).with_steps(steps),
        };
        bank.retarget(&AdditiveControls::DEFAULT);
        bank
    }

    /// A sine for each partial, at the phase the partial starts at.
    fn oscillators(partials: &Partials) -> Box<[Oscillator]> {
        partials
            .0
            .iter()
            .map(|p| Oscillator::with_phase(OscillatorWave::Sine, p.phase))
            .collect()
    }

    /// The partials the bank plays.
    #[must_use]
    pub fn partials(&self) -> &Partials {
        &self.partials
    }

    /// Sets the controls the next block renders from: the level moves from where it is to the new
    /// one over the bank's steps, and a partial at or above the Nyquist, or at a frequency that
    /// is not finite, gets an amplitude of 0. Allocates nothing.
    pub fn retarget(&mut self, controls: &AdditiveControls) {
        self.level.retarget(F::from_unit(controls.level));
        let nyquist = self.rate.get() / 2.0;
        for (slot, partial) in self.steps.iter_mut().zip(&*self.partials.0) {
            let frequency = controls.frequency * partial.ratio;
            let played = frequency.get().is_finite() && frequency.get() < nyquist;
            *slot = (
                OscillatorStep::new(frequency, self.rate),
                if played {
                    F::from_unit(partial.amplitude)
                } else {
                    F::ZERO
                },
            );
        }
    }

    /// Moves the level to its target immediately, skipping the transition. Call it after the first
    /// `retarget` so the bank starts at its settings and does not fade in.
    pub fn jump_to_target(&mut self) {
        self.level.jump_to_target();
    }

    /// Back to the start: every partial at the phase it starts at. Allocates nothing.
    pub fn restart(&mut self) {
        for (oscillator, partial) in self.oscillators.iter_mut().zip(&*self.partials.0) {
            *oscillator = Oscillator::with_phase(OscillatorWave::Sine, partial.phase);
        }
    }

    /// Renders `output.len()` frames, overwriting `output`: the partials' sum, at the level's
    /// ramp. The samples do not depend on how a stream is cut into blocks. Allocates nothing.
    pub fn process(&mut self, output: &mut [F]) {
        let level = self.level.block(Samples::new(output.len()));
        output.fill(F::ZERO);
        for (oscillator, &(step, amplitude)) in self.oscillators.iter_mut().zip(&*self.steps) {
            if amplitude == F::ZERO {
                continue;
            }
            for y in output.iter_mut() {
                *y += amplitude * oscillator.tick(step);
            }
        }
        if level.blended() == Samples::ZERO {
            let gain = level.target();
            for y in output.iter_mut() {
                *y *= gain;
            }
        } else {
            for (i, y) in output.iter_mut().enumerate() {
                *y *= level.value_at(i);
            }
        }
    }
}

#[cfg(test)]
mod tests;
