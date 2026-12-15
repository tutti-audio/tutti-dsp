//! Interpolation: the linear blend [`lerp`] and the Catmull-Rom cubic [`cubic_hermite`] a delay
//! line and a sampler read between taps with.

use tutti_units::Real;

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

/// Catmull-Rom cubic Hermite interpolation (Catmull and Rom, 1974) across four consecutive taps.
///
/// `y1` is the sample at the integer position, `y0` one behind it, `y2` and `y3` ahead; `t` is the
/// fractional offset in `[0, 1)` between `y1` and `y2`.
///
/// The operation order is part of the contract: a delay line and a sampler render bit for bit what
/// this expression gives, so a re-association changes their output.
///
/// ```
/// use tutti_dsp_ramp::cubic_hermite;
///
/// // Along a line the cubic is the line.
/// assert_eq!(cubic_hermite(0.0, 1.0, 2.0, 3.0, 0.5), 1.5);
/// ```
#[inline]
#[must_use]
pub fn cubic_hermite<F: Real>(y0: F, y1: F, y2: F, y3: F, t: F) -> F {
    let (half, two, two_and_half, one_and_half) =
        (F::lit(0.5), F::lit(2.0), F::lit(2.5), F::lit(1.5));
    let c0 = y1;
    let c1 = half * (y2 - y0);
    let c2 = y0 - two_and_half * y1 + two * y2 - half * y3;
    let c3 = half * (y3 - y0) + one_and_half * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

#[cfg(test)]
mod tests;
