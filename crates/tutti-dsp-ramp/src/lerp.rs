//! Linear interpolation: the blend [`lerp`] of two floats, and [`Lerp`], the trait of a value that a
//! [`Ramp`](crate::Ramp) can interpolate.

use tutti_units::{Normalized, ReadPosition, Real, Samples};

/// The linear blend of `a` toward `b` at `t`, `a (1 - t) + b t`: exactly `a` at `t = 0` and exactly
/// `b` at `t = 1`, where `a + (b - a) t` rounds off `b`. Monotone between the ends for `t` in
/// `0..=1`. One expression, so every blend rounds the same way.
///
/// ```
/// use tutti_dsp_ramp::lerp;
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

/// A value that can be blended toward another.
///
/// A [`Ramp`] assumes the space is affine: a blend of two values is a value the reader can use.
/// A set of coefficients for which that is not true has no `Lerp`.
///
/// The step form (`k` of `n`) rather than a fraction lets an implementor blend in exact
/// arithmetic: [`ReadPosition`] interpolates in integers, so step `n` is `to` to the bit and no
/// rounding enters between the steps.
pub trait Lerp: Copy + PartialEq + core::fmt::Debug {
    /// The value `k` of `n` steps of the way from `self` to `to`, computed from the two ends and
    /// the step, never accumulated, so step `n` is `to` to the bit. Each type computes its own
    /// `k / n`, in the precision it runs in.
    #[must_use]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self;
}

/// `k / n` of the way along a ramp of `n` steps, as data of the width `F`.
#[inline]
fn along<F: Real>(k: u32, n: u32) -> F {
    F::from_unit(Normalized::from_ratio(
        Samples::new(k as usize),
        Samples::new(n as usize),
    ))
}

impl Lerp for f32 {
    #[inline]
    fn lerp(&self, to: &f32, k: u32, n: u32) -> f32 {
        lerp(*self, *to, along(k, n))
    }
}

impl Lerp for f64 {
    #[inline]
    fn lerp(&self, to: &f64, k: u32, n: u32) -> f64 {
        lerp(*self, *to, along(k, n))
    }
}

impl Lerp for ReadPosition {
    /// `from + (to - from) * k / n` in integers, truncated toward `from` to the quantum, and
    /// between the two ends for any `k`: a `k` past `n` reads the far end, never a wrap.
    #[inline]
    fn lerp(&self, to: &ReadPosition, k: u32, n: u32) -> ReadPosition {
        let from = i128::from(self.get());
        let end = i128::from(to.get());
        let at = from + (end - from) * i128::from(k) / i128::from(n.max(1));
        // In `u64`: it is between two values that are.
        ReadPosition::new(at.clamp(from.min(end), from.max(end)) as u64)
    }
}

#[cfg(test)]
mod tests;
