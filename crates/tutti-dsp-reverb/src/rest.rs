//! What it takes for a loop to be exactly at rest: its stored values snap to 0 under
//! [`negligible()`](tutti_dsp_section::negligible), and a line counts its consecutive exact-zero writes.

use tutti_dsp_delay_line::DelayLine;
use tutti_dsp_section::negligible;
use tutti_units::Real;

/// The frames past a line's capacity that a read of it can reach: a read takes up to four taps beyond its
/// delay, and the buffer keeps a few spare words.
const REACH: usize = 16;

/// `x`, or exactly 0 when its magnitude is under [`negligible()`](tutti_dsp_section::negligible) (1e-19
/// in `f32`, 1e-150 in `f64`): the level and the rule of the sections' own snap. Under flush-to-zero a
/// loop through an interpolated or filtered read can otherwise keep a cycle near the smallest normal
/// float. A value at or above the level, a NaN and an infinity keep their bits.
#[inline]
pub(crate) fn snap<F: Real>(x: F) -> F {
    if x.abs() < negligible::<F>() {
        F::ZERO
    } else {
        x
    }
}

/// The count of consecutive exact-zero writes to a line, saturating at what fills it: when it has
/// saturated every word a read can reach is exactly 0.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Quiet {
    zeros: usize,
    full: usize,
}

impl Quiet {
    /// A silent line of `line`'s capacity.
    pub(crate) fn of<F: Real>(line: &DelayLine<F>) -> Self {
        let full = line.capacity().get() + REACH;
        Self { zeros: full, full }
    }

    /// Writes `x`, snapped, to `line` and counts it.
    #[inline]
    pub(crate) fn push<F: Real>(&mut self, line: &mut DelayLine<F>, x: F) {
        let x = snap(x);
        self.zeros = if x == F::ZERO {
            (self.zeros + 1).min(self.full)
        } else {
            0
        };
        line.push(x);
    }

    /// Whether every word the line holds is exactly 0.
    #[inline]
    pub(crate) fn is_silent(&self) -> bool {
        self.zeros >= self.full
    }

    /// The line was reset: it holds only zeros.
    pub(crate) fn reset(&mut self) {
        self.zeros = self.full;
    }
}

#[cfg(test)]
mod tests;
