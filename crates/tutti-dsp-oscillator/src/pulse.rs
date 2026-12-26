use tutti_units::{Normalized, Real, RunningPhase};

use crate::oscillator::{OscillatorStep, blep, near};

/// The phase count of a full cycle, as a float.
const CYCLE: f64 = 18_446_744_073_709_551_616.0;

/// A square wave whose high part you can widen or narrow.
///
/// It is `+1` for the first `width` of each cycle and `-1` for the rest. The width is the *duty
/// cycle*; 0.5 is a square. Both edges are smoothed as in [`Oscillator`](crate::Oscillator).
///
/// The mean over a cycle is `2 width - 1`: -1 at a width of 0, +1 at 1 and 0 for a square. Widths
/// of 0 and 1 have no edge and are a constant.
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
///
/// # Moving the width
///
/// The width is given to each [`tick`](Self::tick) and nothing smooths it, so smooth a control
/// yourself.
///
/// A pulse narrower than two samples has both edges in the same two samples, and their corrections
/// add. The result is still band-limited, but a width that moves faster than that makes the figure
/// approximate. The sweep follows Välimäki and Huovilainen, cited under
/// [`Oscillator`](crate::Oscillator#antialiasing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PulseOscillator {
    phase: RunningPhase,
}

impl PulseOscillator {
    /// Creates a pulse oscillator at phase 0.
    ///
    /// See [`PulseOscillator`] for an example.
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

    /// Returns the next sample at `width` and moves the phase on by `step`.
    ///
    /// See [`PulseOscillator`] for an example.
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
