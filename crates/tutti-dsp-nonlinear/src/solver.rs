use core::ops::{Div, Sub};

use tutti_units::Real;

/// Two Newton steps: enough when the starting guess is already close to the root.
///
/// Each step roughly squares the error, so a guess within `e` of the root ends within about
/// `e^4 / 8` when `|f''| <= |f'|`. Pass it as the `CAP` of [`newton`] and [`newton_warm`] when your
/// guess comes from a formula, as [`DiodeClipper`](crate::DiodeClipper)'s does.
///
/// See [`newton_warm`] for an example.
pub const NEWTON_CAP: usize = 2;

/// Finds a root of `f` with exactly `CAP` steps of Newton's method from `start`.
///
/// A nonlinear circuit model has an equation to solve for every sample. A fixed number of steps
/// costs the same each time, and depends only on the arguments, so two renders of the same input
/// match exactly.
///
/// `f` returns the value and the slope at a point, and is called `CAP` times. No tolerance is
/// tested. A zero slope gives an infinite or NaN result, which is not checked. `F` is any type that
/// can subtract and divide.
///
/// See Zavalishin, *The Art of VA Filter Design*, 6.5.
///
/// # Examples
///
/// Two steps toward the square root of 2, from 3/2, give 17/12 and then 577/408:
///
/// ```
/// use tutti_dsp_nonlinear::newton;
///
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

/// Finds a root of `f` like [`newton`], starting from the better of two guesses.
///
/// `seed` is a formula's guess for this input and `warm` the previous sample's answer. The one
/// where `|f|` is smaller is used (`seed` on a tie or when `f(warm)` is NaN). A good `warm` beats a
/// poor seed, and after a jump the seed wins. It calls `f` `CAP + 1` times.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::{NEWTON_CAP, newton_warm};
///
/// // e^u = 1000: the warm start 6.9 is next to the root, the seed 0 is far from it.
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
