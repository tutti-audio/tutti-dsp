//! Cubic Hermite interpolation with Catmull-Rom tangents.

use tutti_units::Real;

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
