//! [`PulseOscillator`], a band-limited pulse wave whose width changes on every sample.

use tutti_units::{Normalized, Real, RunningPhase};

use crate::oscillator::{OscillatorStep, blep, near};

/// The phase count of a full cycle, as a float.
const CYCLE: f64 = 18_446_744_073_709_551_616.0;

/// A pulse wave: `+1` for the first `width` of a cycle and `-1` for the rest, with PolyBLEP at both
/// edges, so the width (the duty cycle) may change on every sample.
///
/// The mean over a cycle is `2 width - 1`, from -1 at a width of 0 to +1 at a width of 1, and 0 at
/// the 50% of a square. The rising edge is at phase 0 and the falling edge at the phase `width`;
/// each is corrected by the polynomial band-limited step of the plain oscillator (after
/// V. Välimäki and A. Huovilainen, "Antialiasing Oscillators in Subtractive Synthesis", IEEE Signal
/// Processing Magazine, 2007, who sweep the width of a pulse the same way). A pulse narrower than two
/// samples has both edges in the same two samples, and their corrections add: it is the sum of
/// two band-limited steps, which is a band-limited pulse, but a width that moves faster than the
/// kernel is long makes the figure approximate.
///
/// The width is the argument of each [`tick`](Self::tick), like the [`OscillatorStep`], and nothing
/// smooths it: a caller that moves it by a control smooths the control. A width of 0 or 1 has no
/// edge and is a constant -1 or +1. The oscillator is `Copy`, so a copy continues from the same
/// phase.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::{OscillatorStep, PulseOscillator};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let mut pulse = PulseOscillator::new();
/// let step = OscillatorStep::<f64>::new(Hz::new(1_000.0), SampleRate::HZ_48000);
/// let quarter = Normalized::new(0.25).unwrap();
/// // 48 samples a cycle: high for the first 12 and low for the rest, away from the edges.
/// let cycle: Vec<f64> = (0..48).map(|_| pulse.tick(step, quarter)).collect();
/// assert!((cycle[6] - 1.0).abs() < 1e-9 && (cycle[30] + 1.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PulseOscillator {
    phase: RunningPhase,
}

impl PulseOscillator {
    /// A pulse oscillator at phase 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: RunningPhase::ZERO,
        }
    }

    /// Sets the phase back to 0.
    pub fn reset(&mut self) {
        self.phase = RunningPhase::ZERO;
    }

    /// Returns the next sample at `width` and advances the phase by `step`, in `F`.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>, width: Normalized) -> F {
        let phase = self.phase;
        self.phase = phase.wrapping_add(step.step);
        let one = F::ONE;
        let width = width.get();
        if width <= 0.0 {
            return -one;
        }
        if width >= 1.0 {
            return one;
        }
        // `width < 1`, so the product is under `2^64` and the cast is exact to the count.
        let edge = (width * CYCLE) as u64;
        let mut y = if phase.get() < edge { one } else { -one };
        if let Some(x) = near(phase, 0, step.step) {
            y += F::lit(2.0) * blep(x);
        }
        if let Some(x) = near(phase, edge, step.step) {
            y -= F::lit(2.0) * blep(x);
        }
        y
    }
}

#[cfg(test)]
mod tests;
