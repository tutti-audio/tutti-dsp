use tutti_units::{Normalized, ReadPosition, Real, Samples};

/// Linearly interpolates from `a` to `b`: returns `a` at `t = 0` and `b` at `t = 1`.
///
/// It is computed as `a (1 - t) + b t`, which is exact at both ends, for finite `a` and `b`, where
/// `a + (b - a) t` can round off `b`. `t` is not clamped.
///
/// ```
/// use tutti_dsp_interpolation::lerp;
///
/// assert_eq!(lerp(0.1_f32, 0.7, 0.0), 0.1);
/// assert_eq!(lerp(0.1_f32, 0.7, 1.0), 0.7);
/// assert_eq!(lerp(2.0_f64, 4.0, 0.5), 3.0);
/// ```
#[inline]
#[must_use]
pub fn lerp<F: Real>(a: F, b: F, t: F) -> F {
    a * (F::ONE - t) + b * t
}

/// A value that a [`Ramp`](crate::Ramp) can move in a straight line: a float, a read position, or
/// a set of coefficients, for any two of which every point on the line between them is also a
/// valid value. A type for which that is false does not implement it. [`lerp()`] is the same
/// interpolation of two floats.
///
/// The step form (`k` of `n`) rather than a fraction lets an implementation interpolate in exact
/// arithmetic: [`ReadPosition`] interpolates integer counts, so step `n` is `to` exactly and no
/// rounding enters between the steps.
///
/// # Examples
///
/// A pair of gains, moved together, whose distance is the sum of the two changes:
///
/// ```
/// use tutti_dsp_interpolation::{Lerp, Ramp};
/// use tutti_units::Samples;
///
/// #[derive(Clone, Copy, Debug, PartialEq)]
/// struct Pair(f64, f64);
///
/// impl Lerp for Pair {
///     fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
///         Pair(self.0.lerp(&to.0, k, n), self.1.lerp(&to.1, k, n))
///     }
///     fn distance(&self, to: &Self) -> f64 {
///         self.0.distance(&to.0) + self.1.distance(&to.1)
///     }
/// }
///
/// let mut ramp = Ramp::new(Pair(0.0, 1.0)).steps(Samples::new(2));
/// ramp.retarget(Pair(1.0, 0.0));
/// assert_eq!(ramp.block(Samples::new(2)).collect::<Vec<_>>(), [Pair(0.5, 0.5), Pair(1.0, 0.0)]);
/// ```
pub trait Lerp: Copy + PartialEq + core::fmt::Debug {
    /// Returns the point `k/n` of the way from `self` to `to`. It is computed from the two ends
    /// rather than by accumulating, so `k == n` returns `to` exactly. `k` and `n` are counts so
    /// that an implementation may interpolate in exact arithmetic.
    ///
    /// With `n == 0`, `k == 0` gives `self` and any larger `k` gives `to`.
    #[must_use]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self;

    /// Returns how far `to` is from `self`, never negative, in the value's own unit: the absolute
    /// difference of two floats, or the frames between two read positions. A value made of several
    /// numbers gives the sum of the distances of its parts.
    ///
    /// A [`Steps::Rate`](crate::Steps::Rate) divides it by the rate to count the steps. It is NaN
    /// or infinite when either value is not finite, and a [`Ramp`](crate::Ramp) ignores a target
    /// for which it is.
    #[must_use]
    fn distance(&self, to: &Self) -> f64;
}

/// `k / n` of the way along a ramp of `n` steps, as data of the width `F`.
#[inline]
fn along<F: Real>(k: u32, n: u32) -> F {
    F::from_unit(Normalized::from_ratio(
        Samples::new(k as usize),
        Samples::new(n as usize),
    ))
}

/// Returns the point `k/n` of the way from `from` to `to`, for any float width: the same value as
/// [`Lerp::lerp`] of `f32` or `f64`, which call it. It is computed from the two ends, so `k == n`
/// returns `to` exactly; with `n == 0`, `k == 0` gives `from` and any larger `k` gives `to`.
///
/// A set of coefficients generic over `F: Real` blends each coefficient with it, and so
/// implements [`Lerp`] without a `Lerp` bound on `F`.
///
/// ```
/// use tutti_dsp_interpolation::lerp_step;
///
/// assert_eq!(lerp_step(2.0_f64, 4.0, 1, 2), 3.0);
/// assert_eq!(lerp_step(0.1_f32, 0.7, 4, 4), 0.7);
/// ```
#[inline]
#[must_use]
pub fn lerp_step<F: Real>(from: F, to: F, k: u32, n: u32) -> F {
    lerp(from, to, along(k, n))
}

/// Returns the absolute difference of two floats of any width, as `f64`: the same value as
/// [`Lerp::distance`] of `f32` or `f64`, which call it.
///
/// ```
/// use tutti_dsp_interpolation::step_distance;
///
/// assert_eq!(step_distance(1.0_f32, 3.5), 2.5);
/// ```
#[inline]
#[must_use]
pub fn step_distance<F: Real>(from: F, to: F) -> f64 {
    let (from, to): (f64, f64) = (from.into(), to.into());
    <f64 as Real>::abs(to - from)
}

impl Lerp for f32 {
    #[inline]
    fn lerp(&self, to: &f32, k: u32, n: u32) -> f32 {
        lerp_step(*self, *to, k, n)
    }

    #[inline]
    fn distance(&self, to: &f32) -> f64 {
        step_distance(*self, *to)
    }
}

impl Lerp for f64 {
    #[inline]
    fn lerp(&self, to: &f64, k: u32, n: u32) -> f64 {
        lerp_step(*self, *to, k, n)
    }

    #[inline]
    fn distance(&self, to: &f64) -> f64 {
        step_distance(*self, *to)
    }
}

impl Lerp for ReadPosition {
    /// Interpolates the integer position counts exactly, with no floating-point rounding,
    /// rounding toward `from`. A `k` past `n` gives `to`.
    #[inline]
    fn lerp(&self, to: &ReadPosition, k: u32, n: u32) -> ReadPosition {
        let from = i128::from(self.get());
        let end = i128::from(to.get());
        let at = from + (end - from) * i128::from(k) / i128::from(n.max(1));
        // In `u64`: it is between two values that are.
        ReadPosition::new(at.clamp(from.min(end), from.max(end)) as u64)
    }

    /// The frames between the two positions.
    #[inline]
    fn distance(&self, to: &ReadPosition) -> f64 {
        to.get().abs_diff(self.get()) as f64 / ReadPosition::COUNTS_PER_FRAME
    }
}

#[cfg(test)]
mod tests;
