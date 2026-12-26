use tutti_units::Real;

/// Returns the value between two samples on a smooth curve through four (cubic interpolation).
///
/// The four samples are consecutive, and `t` is the offset from `y1` toward `y2`, from 0 to 1. `y0`
/// and `y3`, the samples before and after, set how the curve slopes. Reading a recording this way
/// sounds cleaner than [`lerp`](crate::lerp()), for a few more multiplications.
///
/// The result is exactly `y1` at `t = 0` and exactly `y2` at `t = 1`, for finite samples.
///
/// # Examples
///
/// Along a straight line the curve is that line:
///
/// ```
/// use tutti_dsp_interpolation::cubic_hermite;
///
/// assert_eq!(cubic_hermite(0.0, 1.0, 2.0, 3.0, 0.5), 1.5);
/// // The ends are the inner samples, however the outer ones tilt the curve.
/// assert_eq!(cubic_hermite(0.3, 0.1, 0.7, -0.9, 0.0), 0.1);
/// assert_eq!(cubic_hermite(0.3, 0.1, 0.7, -0.9, 1.0), 0.7);
/// ```
///
/// # Algorithm
///
/// This is the Catmull-Rom cubic: a cubic Hermite spline whose slope at each inner sample is half
/// the difference of its two neighbours (E. Catmull and R. Rom, "A class of local interpolating
/// splines", 1974). It is evaluated in the Hermite basis.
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
