//! The capped Newton-Raphson solve a nonlinear kernel runs per sample.
//!
//! [`newton`] and [`newton_warm`] solve `f(u) = 0` from a start with exactly `CAP` Newton steps
//! (Zavalishin, *The Art of VA Filter Design*, 6.5 "Iterative methods"): no tolerance is tested and
//! nothing exits early, so the cost per sample is fixed and the output is a function of the inputs
//! alone, which keeps a parallel render bit-identical to a serial one. A kernel states the residual
//! its cap leaves from the convergence of its own equation: a seed's distance from the root, and
//! the Newton recurrence `e' <= (M / 2m) e^2` for `|f''| <= M` and `|f'| >= m`.

use core::ops::{Div, Sub};

use tutti_units::Real;

/// The Newton steps a solve takes when its kernel has no reason to take another count. Two
/// squares an error twice: a seed within `e` of the root leaves under `e^4 / 8` when
/// `|f''| <= |f'|`, which a kernel with a closed-form seed already has far below the float's
/// rounding; a third step would only repeat the rounding.
///
/// On the diode clipper's step equation `a u + g beta sinh u = q`, from the closed-form seed of
/// [`wright_omega`](crate::wright_omega), two steps leave an error under `1e-24` at every
/// prewarped `g` ([`DiodeClipper`](crate::DiodeClipper) states it), below the rounding of `f64`.
pub const NEWTON_CAP: usize = 2;

/// A root of `f` after exactly `CAP` Newton steps from `start`: for a kernel whose closed-form
/// seed is the whole starting guess.
///
/// `f` returns the value and the slope at a point, and the slope must not be zero on the path.
/// The type is any that subtracts and divides, so a kernel written over the lanes of a SIMD
/// vector solves with it too. `f` is evaluated `CAP` times: the first step takes the value and
/// the slope of the start, not a second evaluation of them.
///
/// ```
/// use tutti_dsp_nonlinear::newton;
///
/// // Two steps of `u <- (u + 2 / u) / 2` from 3/2: 17/12, then 577/408.
/// let root = newton::<f64, 2>(|u| (u * u - 2.0, 2.0 * u), 1.5);
/// assert!((root - 577.0 / 408.0).abs() < 1e-15);
/// ```
#[inline]
#[must_use]
pub fn newton<F: Copy + Sub<Output = F> + Div<Output = F>, const CAP: usize>(
    f: impl Fn(F) -> (F, F),
    start: F,
) -> F {
    let at_start = f(start);
    steps_from::<F, CAP>(f, start, at_start)
}

/// A root of `f` after exactly `CAP` Newton steps from the better of two starts: `seed`, a
/// closed-form guess for this input, and `warm`, the previous sample's solution.
///
/// The start is the one with the smaller `|f|` (the seed when they tie or when `f(warm)` is NaN),
/// so a seed that misses where the signal is slow loses to the solution it follows, and a warm
/// start that a jump left behind loses to the seed. The choice adds one evaluation of `f` to the
/// `CAP` of the steps. `f` is as in [`newton`].
///
/// ```
/// use tutti_dsp_nonlinear::{NEWTON_CAP, newton_warm};
///
/// // `e^u = 1000`: the warm start 6.9 is next to the root, the seed 0 is far from it.
/// let f = |u: f64| (u.exp() - 1000.0, u.exp());
/// let root = newton_warm::<f64, NEWTON_CAP>(f, 0.0, 6.9);
/// assert!((root - 1000f64.ln()).abs() < 1e-8);
/// ```
#[inline]
#[must_use]
pub fn newton_warm<F: Real, const CAP: usize>(f: impl Fn(F) -> (F, F), seed: F, warm: F) -> F {
    let at_seed = f(seed);
    let at_warm = f(warm);
    let (start, at_start) = if at_seed.0.abs() <= at_warm.0.abs() || at_warm.0.is_nan() {
        (seed, at_seed)
    } else {
        (warm, at_warm)
    };
    steps_from::<F, CAP>(f, start, at_start)
}

/// The step loop both forms share: `CAP` steps from `start`, whose value and slope are
/// `at_start`, so the first step does not evaluate `f` again.
#[inline(always)]
fn steps_from<F: Copy + Sub<Output = F> + Div<Output = F>, const CAP: usize>(
    f: impl Fn(F) -> (F, F),
    start: F,
    at_start: (F, F),
) -> F {
    let mut u = start;
    let (mut value, mut slope) = at_start;
    for step in 0..CAP {
        if step > 0 {
            (value, slope) = f(u);
        }
        u = u - value / slope;
    }
    u
}

#[cfg(test)]
mod tests;
