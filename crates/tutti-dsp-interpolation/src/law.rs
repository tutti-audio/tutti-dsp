use tutti_units::{Normalized, Real};

use crate::{Curvature, Exponent};

/// The shape of a move from one value to another.
///
/// A law is a function `g` that takes the progress `t` (0 to 1) to a fraction `g(t)` (0 to 1) of
/// the distance travelled, with `g(0) = 0` and `g(1) = 1`; the value is
/// `from + (to - from) * g(t)`. Every law is monotone, so a value never leaves the range between
/// its start and end. A law is a small `Copy` value, and evaluating it does not allocate.
/// Results are bit for bit the same on every platform, because the powers and exponentials use a
/// pure-Rust maths library.
///
/// A variant's parameter is a checked type ([`Exponent`], [`Curvature`]) that cannot hold a
/// value the law cannot evaluate, so evaluating a law never gives NaN.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Exponent, Law};
/// use tutti_units::Normalized;
/// let normalized = |t| Normalized::new(t).unwrap();
/// assert_eq!(Law::Linear.eval(normalized(0.25)), normalized(0.25));
/// assert_eq!(Law::PowerIn(Exponent::new(2.0).unwrap()).eval(normalized(0.5)), normalized(0.25));
/// assert_eq!(Law::PowerOut(Exponent::new(2.0).unwrap()).eval(normalized(0.5)), normalized(0.75));
/// assert_eq!(Law::Hold.eval(normalized(0.99)), normalized(0.0));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Law {
    /// `t`: a constant speed. The default.
    #[default]
    Linear,
    /// `0` for every progress below 1 and `1` at progress 1: the value stays at the start and
    /// jumps to the end value at the end.
    Hold,
    /// `t^p`: an ease-in. `p > 1` starts slow (`2` is a quadratic),
    /// `p < 1` starts fast (`0.5` is a square root).
    PowerIn(Exponent),
    /// `1 - (1 - t)^p`: the ease-out mirror of
    /// [`PowerIn`](Self::PowerIn).
    PowerOut(Exponent),
    /// [`PowerIn`](Self::PowerIn) over the first half and
    /// [`PowerOut`](Self::PowerOut) over the second, `p > 0`: an S-curve (`2`
    /// is the quadratic S-curve).
    PowerInOut(Exponent),
    /// `(e^(k·t) - 1) / (e^k - 1)`: a true exponential with curvature `k`
    /// (`|k| <= 64`, see [`Curvature`]). `k > 0` starts slow, `k < 0` starts fast;
    /// `k` near 0 is linear. `k = ln(to / from)` makes the value geometric (a
    /// frequency sweep linear in pitch).
    Exp(Curvature),
    /// `6t^5 - 15t^4 + 10t^3` (Ken Perlin's "smootherstep"): an S-curve with zero slope and zero
    /// curvature at both ends.
    Smootherstep,
}

impl Law {
    /// Returns `g(t)`.
    ///
    /// A progress outside 0 to 1 cannot be built as a [`Normalized`] without being clamped, and
    /// the result is clamped to 0 to 1 once more, which trims the rounding overshoot of the
    /// polynomial and exponential forms.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Law;
    /// use tutti_units::Normalized;
    ///
    /// let half = Normalized::new(0.5).unwrap();
    /// assert_eq!(Law::Smootherstep.eval(half), half);
    /// ```
    #[inline]
    #[must_use]
    pub fn eval(self, t: Normalized) -> Normalized {
        Normalized::clamped(self.eval_in(t.get()))
    }

    /// Returns `g(t)` for plain floats of either width, `f32` or `f64`, computing in that width.
    /// A `t` below 0 or NaN is treated as 0, and above 1 as 1; the result is clamped to 0 to 1.
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Exponent, Law};
    ///
    /// assert_eq!(Law::PowerIn(Exponent::new(2.0).unwrap()).eval_in(0.5_f32), 0.25);
    /// assert_eq!(Law::Linear.eval_in(f32::NAN), 0.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn eval_in<R: Real>(self, t: R) -> R {
        let zero = R::ZERO;
        let one = R::ONE;
        let t = if t.is_nan() { zero } else { t.clamp(zero, one) };
        let g = match self {
            Self::Linear => t,
            Self::Hold => {
                if t < one {
                    zero
                } else {
                    one
                }
            }
            Self::PowerIn(p) => pow(t, R::from_unit(p)),
            Self::PowerOut(p) => one - pow(one - t, R::from_unit(p)),
            Self::PowerInOut(p) => {
                let p: R = R::from_unit(p);
                let two = R::lit(2.0);
                let half = R::lit(0.5);
                // `2^(p-1) · t^p` is `(2t)^p / 2`, which keeps the integer
                // exponents on multiplications.
                if t < half {
                    pow(two * t, p) / two
                } else {
                    one - pow(two - two * t, p) / two
                }
            }
            Self::Smootherstep => t * t * t * (t * (t * R::lit(6.0) - R::lit(15.0)) + R::lit(10.0)),
            Self::Exp(k) => {
                let k: R = R::from_unit(k);
                // `expm1` is accurate down to the smallest `k`; only 0 is `0 / 0`.
                if k == zero {
                    t
                } else {
                    (k * t).exp_m1() / k.exp_m1()
                }
            }
        };
        if g.is_nan() { zero } else { g.clamp(zero, one) }
    }
}

// `x^p` for `x` in `[0, 1]`: the integer exponents up to 5 and the square root by exact
// operations, anything else through `Real::powf`.
#[inline]
fn pow<R: Real>(x: R, p: R) -> R {
    if p == R::lit(1.0) {
        x
    } else if p == R::lit(2.0) {
        x * x
    } else if p == R::lit(3.0) {
        x * x * x
    } else if p == R::lit(4.0) {
        let x2 = x * x;
        x2 * x2
    } else if p == R::lit(5.0) {
        let x2 = x * x;
        x2 * x2 * x
    } else if p == R::lit(0.5) {
        x.sqrt()
    } else {
        x.powf(p)
    }
}

#[cfg(test)]
mod tests;
