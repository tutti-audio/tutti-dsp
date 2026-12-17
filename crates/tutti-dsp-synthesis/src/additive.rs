//! Additive synthesis: a bank of sine partials, each a ratio of the played frequency at an
//! amplitude, summed.

use alloc::boxed::Box;
use alloc::vec;

use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Amplitude, FrequencyRatio, Hz, OutOfRange, Real, SampleRate, Unit};

/// The most partials a bank has.
pub const MAX_PARTIALS: usize = 256;

/// How many partials a bank has: `1..=256`.
///
/// `new` refuses a count outside the range and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 256))]
pub struct PartialCount(u16);

/// One partial: a multiple of the played frequency at an amplitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Partial {
    /// The partial's frequency over the bank's.
    pub ratio: FrequencyRatio,
    /// The amplitude of its sine.
    pub amplitude: Amplitude,
}

impl Partial {
    /// A partial at `ratio` of the played frequency, at `amplitude`.
    #[must_use]
    pub const fn new(ratio: FrequencyRatio, amplitude: Amplitude) -> Self {
        Self { ratio, amplitude }
    }
}

/// The partials of an [`AdditiveBank`]: between 1 and [`MAX_PARTIALS`] of them.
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

impl Partials {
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

/// The live controls of an [`AdditiveBank`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdditiveControls {
    /// The frequency each partial's ratio multiplies; one that is not finite plays nothing.
    pub frequency: Hz,
    /// The output's gain.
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

/// A bank of sine partials at one rate.
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Additive Synthesis": a sound is a sum of
/// sinusoids, each with its own frequency and amplitude. Each partial here is an exact
/// [`Oscillator`] sine, so the output holds the partials and nothing else, and the spectrum of a
/// block of whole periods has a line at each partial's frequency of exactly its amplitude. A
/// partial at or above the Nyquist is not played, so no partial folds back.
///
/// Built on the control side, where it allocates (so does a `clone`); nothing it holds grows. A
/// partial that is dropped for being at or above the Nyquist keeps its phase while it is silent,
/// so it resumes in phase when the frequency drops, and the phases run on across a [`retarget`](Self::retarget), so a change of frequency
/// does not click; only [`reset`](Self::reset) returns the phases to 0. A change of
/// [`level`](AdditiveControls::level) or of the set of partials played takes effect at the start
/// of the next block, all at once: ramp the level yourself to avoid a click.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{AdditiveBank, AdditiveControls, Partial, Partials};
/// use tutti_units::{Amplitude, FrequencyRatio, Hz, SampleRate};
///
/// // A square wave's first two partials: odd harmonics at 1/n.
/// let partials = [
///     Partial::new(FrequencyRatio::new(1.0).unwrap(), Amplitude::new(1.0).unwrap()),
///     Partial::new(FrequencyRatio::new(3.0).unwrap(), Amplitude::new(1.0 / 3.0).unwrap()),
/// ];
/// let mut bank = AdditiveBank::<f32>::new(
///     Partials::try_from(&partials[..]).unwrap(),
///     SampleRate::HZ_48000,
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
    /// Each partial's phase step and gain; a gain of 0 is a partial that is not played.
    steps: Box<[(OscillatorStep<F>, F)]>,
}

impl<F: Real> AdditiveBank<F> {
    /// A bank of `partials` at `rate`, at the default controls, every phase at 0.
    #[must_use]
    pub fn new(partials: Partials, rate: SampleRate) -> Self {
        let n = partials.0.len();
        let mut bank = Self {
            partials,
            rate,
            oscillators: vec![Oscillator::new(OscillatorWave::Sine); n].into(),
            steps: vec![(OscillatorStep::new(Hz::ZERO, rate), F::ZERO); n].into(),
        };
        bank.retarget(&AdditiveControls::DEFAULT);
        bank
    }

    /// The partials the bank plays.
    #[must_use]
    pub fn partials(&self) -> &Partials {
        &self.partials
    }

    /// Sets the controls the next block renders from: a partial at or above the Nyquist, or at a
    /// frequency that is not finite, gets a gain of 0. No allocation.
    pub fn retarget(&mut self, controls: &AdditiveControls) {
        let nyquist = self.rate.get() / 2.0;
        for (slot, partial) in self.steps.iter_mut().zip(&*self.partials.0) {
            let frequency = controls.frequency * partial.ratio;
            let played = frequency.get().is_finite() && frequency.get() < nyquist;
            *slot = (
                OscillatorStep::new(frequency, self.rate),
                if played {
                    F::from_unit(partial.amplitude * controls.level)
                } else {
                    F::ZERO
                },
            );
        }
    }

    /// Back to the start: every phase at 0. No allocation.
    pub fn reset(&mut self) {
        for oscillator in &mut self.oscillators {
            oscillator.reset();
        }
    }

    /// Renders `output.len()` frames, overwriting `output`. No allocation.
    pub fn process(&mut self, output: &mut [F]) {
        output.fill(F::ZERO);
        for (oscillator, &(step, gain)) in self.oscillators.iter_mut().zip(&*self.steps) {
            if gain == F::ZERO {
                continue;
            }
            for y in output.iter_mut() {
                *y += gain * oscillator.tick(step);
            }
        }
    }
}

#[cfg(test)]
mod tests;
