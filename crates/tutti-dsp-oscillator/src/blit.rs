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

/// A band-limited impulse train: `m` harmonics of equal amplitude, every one below Nyquist, and
/// the DC term, with unit area a cycle.
///
/// The method is T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog
/// Waveforms", ICMC 1996. A train of unit impulses with a period of `P` samples, low-passed at
/// Nyquist and sampled, is (section 3.7, equation 3)
///
/// ```text
/// y(n) = (M / P) sin(pi M n / P) / (M sin(pi n / P)),    n a sample index,
/// ```
///
/// with `M` the number of harmonics counted from `-m` to `m`, `M = 2m + 1`. With `x = n / P` the
/// phase in cycles and `f = 1 / P` the frequency in cycles per sample, this is `f sin(pi M x) /
/// sin(pi x)`: by the discrete summation formula `sum_{k=-m}^{m} cos(k w) = sin((2m+1) w / 2) /
/// sin(w / 2)` it is the sum `f (1 + 2 sum_{k=1}^{m} cos(2 pi k x))` of `m` harmonics of equal
/// amplitude and a DC term. Its mean over a cycle is `f`, the area of one impulse a cycle.
///
/// The paper writes `M = 2 floor(P / 2) + 1`, which at an even `P` counts a harmonic at exactly
/// Nyquist, a harmonic the paper's own text excludes ("provided no harmonic is allowed at exactly
/// `Fs/2`"). Here `m` is the number of harmonics `k` with `k f < 1/2`, counted from the integer
/// phase step (taken as larger than it is by `2^-50` of itself, for the rounding of the step from
/// a frequency in `f64`), so a harmonic at Nyquist is never added and `M` is the largest odd
/// integer below `P` that keeps it out. A step of 0 has no period and gives 0.
///
/// The numerator and the denominator are evaluated from the exact 64-bit phase: `M x` is a
/// 128-bit product reduced modulo 2 cycles-of-`pi`, so the argument of the numerator carries no
/// rounding however large `M` is, and the sines are taken as [`Oscillator`](crate::Oscillator)
/// takes its sine, with full relative precision near each impulse.
///
/// The sum is `f (1 + 2 sum_{k=1}^{m} cos(2 pi k x))` with `f` the frequency in cycles per
/// sample and `x` the phase in cycles; it peaks at `f (2 m + 1)`, close to 1, at phase 0, and
/// its mean over a cycle is `f`. At Nyquist `m` is 0 and the train is the constant `1/2`; a
/// stopped phase gives 0. The train is `Copy`, so a copy continues from the same phase.
///
/// **Integrating it.** The train less its mean, integrated through a leaky pole, is a saw, and the
/// difference of two trains half a cycle apart a square (section 4.1), but the integrator's state
/// carries an offset across a change of pitch: with a pole at 0.9999 such a wave reaches 1.8 times
/// its steady peak on a jump of an octave and 2.7 times on one of four. For a pitch that jumps use
/// [`Oscillator`](crate::Oscillator) or [`MinBlepOscillator`](crate::MinBlepOscillator), which have
/// no integrator.
///
/// # Examples
///
/// A quarter of the sample rate has one harmonic below Nyquist (the second is Nyquist itself),
/// so the train is `1/4 + 1/2 cos(2 pi x)` at the phases 0, 1/4, 1/2 and 3/4:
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Blit {
    phase: RunningPhase,
}

impl Blit {
    /// A train at phase 0, where its first impulse is.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: RunningPhase::ZERO,
        }
    }

    /// Sets the phase back to 0.
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
    }

    /// Returns the next sample of the train and advances the phase by `step`, in `F`.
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
