use tutti_units::{PhaseStep, Real, RunningPhase};

use crate::oscillator::{HALF, OscillatorStep, at_count, sine};

/// `step` in cycles a sample, from the exact integer count.
#[inline]
fn cycles_of(step: PhaseStep) -> f64 {
    step.get() as f64 / CYCLE
}

/// The phase count of a full cycle, as a float.
const CYCLE: f64 = 18_446_744_073_709_551_616.0;

/// The harmonic count's integer arithmetic and the train at `phase`. See [`Blit`]. It is
/// computed in `f64` from the integer step whatever the width of the output, so the train's mean
/// is the step's `f` to the last bit and the integrators' DC input cancels.
#[inline]
fn train(phase: RunningPhase, step: PhaseStep) -> f64 {
    let inc = step.get();
    if inc == 0 {
        return 0.0;
    }
    // A harmonic `k` is below Nyquist when `k * (inc + slack) < 2^63`. The step was rounded from
    // a frequency in `f64`, so it is off by up to `2^-53` of itself; `slack` is `2^-50` of it
    // (and one count), so a frequency such as 1 kHz at 48 kHz, whose harmonic 24 is at Nyquist
    // and whose step is not exact, never gets that harmonic. `inc >= 1`, so `2 m + 1 < 2^64`.
    let harmonics = (HALF - 1) / (inc + (inc >> 50) + 1);
    let odd = 2 * harmonics + 1;
    let count = phase.get();
    let denominator = count >> 1;
    if denominator == 0 {
        // The impulse itself: the sum of `M` unit harmonics.
        return odd as f64 * cycles_of(step);
    }
    // `M x / 2` in cycles, from `(M * count) mod 2^65`, exact.
    let product = (u128::from(odd) * u128::from(count)) & ((1u128 << 65) - 1);
    let numerator = (product >> 1) as u64;
    cycles_of(step) * sine::<f64>(at_count(numerator)) / sine::<f64>(at_count(denominator))
}

/// A train of sharp clicks, with every harmonic below half the sample rate equally loud.
///
/// The name is short for *band-limited impulse train*. It is a building block: filter or integrate
/// it to get other waves.
///
/// # Examples
///
/// At a quarter of the sample rate only one harmonic fits, so the train is
/// `1/4 + 1/2 cos(2 pi x)`, read here at the phases 0, 1/4, 1/2 and 3/4:
///
/// ```
/// use tutti_dsp_oscillator::{Blit, OscillatorStep};
/// use tutti_units::{Hz, SampleRate};
///
/// let mut blit = Blit::new();
/// let step = OscillatorStep::<f64>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
/// let cycle: Vec<f64> = (0..4).map(|_| blit.tick(step)).collect();
/// for (got, want) in cycle.iter().zip([0.75, 0.25, -0.25, 0.25]) {
///     assert!((got - want).abs() < 1e-12);
/// }
/// ```
///
/// # What is in the train
///
/// With `f` the frequency in cycles per sample, `x` the phase and `m` the number of harmonics
/// `k` with `k f < 1/2`, each sample is `f (1 + 2 sum_{k=1}^{m} cos(2 pi k x))`. It peaks at
/// `f (2 m + 1)`, close to 1, at phase 0, and its mean over a cycle is `f`.
///
/// At the Nyquist frequency `m` is 0 and the train is a constant `1/2`. A stopped phase gives 0. A
/// copy continues from the same phase.
///
/// A harmonic exactly at half the sample rate is never added. The step is taken as larger than it
/// is by `2^-50` of itself, to cover its rounding from a frequency in `f64`.
///
/// # Integrating it
///
/// The train less its mean, integrated through a leaky pole, is a saw. The difference of two trains
/// half a cycle apart is a square.
///
/// The integrator keeps an offset across a change of pitch. With a pole at 0.9999 such a wave
/// reaches 1.8 times its steady peak on a jump of an octave, and 2.7 times on one of four. For
/// pitches that jump, use [`Oscillator`](crate::Oscillator) or
/// [`MinBlepOscillator`](crate::MinBlepOscillator).
///
/// # Background
///
/// T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog Waveforms", ICMC 1996.
/// A train of impulses every `P` samples, band-limited at the Nyquist frequency, is (section 3.7,
/// equation 3)
///
/// ```text
/// y(n) = (M / P) sin(pi M n / P) / (M sin(pi n / P)),    n a sample index,
/// ```
///
/// with `M = 2m + 1`. With the phase `x = n / P` and `f = 1 / P` that is
/// `f sin(pi M x) / sin(pi x)`, which the discrete summation formula
/// `sum_{k=-m}^{m} cos(k w) = sin((2m + 1) w / 2) / sin(w / 2)` turns into the sum above. Section
/// 4.1 covers the integration. The paper takes `M = 2 floor(P / 2) + 1`, which for an even `P`
/// counts a harmonic at exactly the Nyquist frequency. The paper's own text excludes that harmonic,
/// and so does this type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Blit {
    phase: RunningPhase,
}

impl Blit {
    /// Creates a train at phase 0, where its first click is.
    ///
    /// See [`Blit`] for an example.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: RunningPhase::ZERO,
        }
    }

    /// Returns the phase to 0.
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
    }

    /// Returns the next sample and moves the phase on by `step`.
    ///
    /// See [`Blit`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let step = step.forward();
        let y = train(self.phase, step.step);
        self.phase = self.phase.wrapping_add(step.step);
        F::from_design(y)
    }
}

#[cfg(test)]
mod tests;
