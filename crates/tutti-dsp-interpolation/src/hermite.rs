//! Cubic Hermite interpolation with Catmull-Rom tangents.

use tutti_units::Real;

/// Interpolates with the cubic Hermite spline that has Catmull-Rom tangents (E. Catmull and
/// R. Rom, "A class of local interpolating splines", 1974) through four consecutive samples.
///
/// The curve passes through `y1` at `t = 0` and through `y2` at `t = 1`; `y0` and `y3` are the
/// samples before and after them, and set the slopes. `t` is the fractional offset from `y1`,
/// from 0 to 1. The result is exactly `y1` at `t = 0` and exactly `y2` at `t = 1`.
///
/// ```
/// use tutti_dsp_interpolation::cubic_hermite;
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
