//! Cubic Hermite interpolation with Catmull-Rom tangents.

use tutti_units::Real;

/// Returns the value at `t` of the Catmull-Rom cubic through four consecutive samples: the cubic
/// Hermite spline whose tangents at the inner samples are half the difference of their neighbours
/// (after E. Catmull and R. Rom, "A class of local interpolating splines", 1974).
///
/// The curve passes through `y1` at `t = 0` and through `y2` at `t = 1`; `y0` and `y3` are the
/// samples before and after them, and set the slopes. `t` is the fractional offset from `y1`, from
/// 0 to 1. It is evaluated in the Hermite basis, whose weights at `t = 0` and `t = 1` are exactly
/// 0 and 1, so the result is exactly `y1` at `t = 0` and exactly `y2` at `t = 1` for finite
/// samples, in `f32` and in `f64`.
///
/// ```
/// use tutti_dsp_interpolation::cubic_hermite;
///
/// // Along a line the cubic is the line.
/// assert_eq!(cubic_hermite(0.0, 1.0, 2.0, 3.0, 0.5), 1.5);
/// // The ends are the inner samples exactly, however the outer ones tilt the curve.
/// assert_eq!(cubic_hermite(0.3, 0.1, 0.7, -0.9, 0.0), 0.1);
/// assert_eq!(cubic_hermite(0.3, 0.1, 0.7, -0.9, 1.0), 0.7);
/// ```
#[inline]
#[must_use]
pub fn cubic_hermite<F: Real>(y0: F, y1: F, y2: F, y3: F, t: F) -> F {
    let (half, two, three) = (F::lit(0.5), F::lit(2.0), F::lit(3.0));
    let (t2, m1, m2) = (t * t, half * (y2 - y0), half * (y3 - y1));
    let t3 = t2 * t;
    // The weights of `y1`, its slope, `y2` and its slope.
    let h00 = two * t3 - three * t2 + F::ONE;
    let h10 = t3 - two * t2 + t;
    let h01 = three * t2 - two * t3;
    let h11 = t3 - t2;
    h00 * y1 + h10 * m1 + h01 * y2 + h11 * m2
}

#[cfg(test)]
mod tests;
