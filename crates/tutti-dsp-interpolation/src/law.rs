use tutti_units::{Normalized, Real};

use crate::{Curvature, Decades, Exponent};

/// The shape of a move from one value to another: straight, eased, exponential and more.
///
/// A law turns the *progress* of a move, from 0 (start) to 1 (end), into how far the value has
/// travelled, also from 0 to 1. The value is then `from + (to - from) * law.eval(progress)`. Use
/// one for a fade, an envelope or a curve of automation.
///
/// # Examples
///
/// Halfway through, an ease-in has gone a quarter of the way and an ease-out three quarters:
///
/// ```
/// use tutti_dsp_interpolation::{Exponent, Law};
/// use tutti_units::Normalized;
///
/// let at = |t| Normalized::new(t).unwrap();
/// let squared = Exponent::new(2.0).unwrap();
/// assert_eq!(Law::Linear.eval(at(0.25)), at(0.25));
/// assert_eq!(Law::PowerIn(squared).eval(at(0.5)), at(0.25));
/// assert_eq!(Law::PowerOut(squared).eval(at(0.5)), at(0.75));
/// assert_eq!(Law::Hold.eval(at(0.99)), at(0.0));
/// ```
///
/// # Guarantees
///
/// Every law starts at 0, ends at 1 and never turns back, so a value stays between its start and
/// end. A variant's parameter is a checked type ([`Exponent`], [`Curvature`], [`Decades`]), so a
/// law never gives NaN.
///
/// A law is a small `Copy` value, and evaluating it does not allocate. Results are the same bits on
/// every platform, because powers and exponentials use a pure-Rust maths library.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Law {
    /// `t`: a constant speed. The default.
    #[default]
    Linear,
    /// Stays at the start value and jumps to the end value at the end (progress 1).
    Hold,
    /// `t^p`, an ease-in.
    ///
    /// `p > 1` starts slow (`2` is a quadratic), and `p < 1` starts fast (`0.5` is a square root).
    PowerIn(Exponent),
    /// `1 - (1 - t)^p`, the ease-out: [`PowerIn`](Self::PowerIn) mirrored.
    PowerOut(Exponent),
    /// An S-curve: ease in over the first half, ease out over the second (`2` is quadratic).
    PowerInOut(Exponent),
    /// `(e^(k t) - 1) / (e^k - 1)`, a true exponential with curvature `k`.
    ///
    /// `k > 0` starts slow, `k < 0` starts fast, and `k` near 0 is straight. With
    /// `k = ln(to / from)` the value is geometric: a frequency sweep that is even in pitch.
    Exp(Curvature),
    /// `6t^5 - 15t^4 + 10t^3` (Ken Perlin's "smootherstep"): a smooth S-curve, flat at both ends.
    ///
    /// Its slope and its curvature are both 0 there.
    Smootherstep,
    /// `max(0, 1 + log10(t) / d)`, with 0 at `t = 0`: how loud `t` is on a scale of decibels.
    ///
    /// The scale spans `d` *decades* (factors of ten) below 1, so it is 0 up to `t = 10^-d` and
    /// then rises fast, then ever more slowly. On a scale of `R` decibels it is the level of an
    /// amplitude `t` for `d = R / 20`, and of an amplitude `t^2` for `d = R / 40`.
    ///
    /// # SoundFont 2.04
    ///
    /// SoundFont, a format of sampled instruments, calls this curve *convex*, and its mirror
    /// `1 - g(1 - t)`, which is `min(1, -log10(1 - t) / d)`, *concave*. The mirror is this law read
    /// backwards, so it has no variant of its own.
    ///
    /// ## The modulator source types: `d = 96 / 40`
    ///
    /// §8.2.4 says of the concave type that it "follows variations of the mathematical equation:
    /// `output = log(sqrt(value^2)/(max value)^2)`", and of the convex type that it "is the same
    /// curve as the concave curve, except the start and end points are reversed". The equation as
    /// printed does not run from 0 to 1, so it is not clear by itself.
    ///
    /// The reading here takes the rest from the specification. The glossary says a concave source's
    /// shape "is that of the amplitude squared characteristic". The default modulator of §8.4.1
    /// gives the concave curve a full scale of "960 cB (or 96 dB) of attenuation".
    ///
    /// So the concave output is `-(20 / 96) * log10(value^2 / max^2)`, clipped to 1. That is the
    /// mirror of this law with `d = 96 / 40 = 2.4`, and the convex output is this law itself.
    ///
    /// ## The envelope attack: `d = 96 / 20`
    ///
    /// §9.1.7 says an envelope "rises in a convex curve to a value of one during the attack phase".
    /// §8.1.2, `attackModEnv`, says of that curve: "the attack is “convex”; the curve is nominally
    /// such that when applied to a decibel or semitone parameter, the result is linear in amplitude
    /// or Hz respectively" (`attackVolEnv` says the same of the decibel volume).
    ///
    /// Linear in amplitude on a decibel parameter of 96 dB full scale (§9.1.7) is
    /// `1 + 20 * log10(t) / 96`, which is this law with `d = 4.8`. That is half the decades of the
    /// modulator source type of the same name. The semitone half of the sentence holds only
    /// nominally: no one curve makes a pitch linear in Hz at every depth of modulation.
    Logarithmic(Decades),
}

impl Law {
    /// Returns how far the value has travelled at progress `t`.
    ///
    /// The result is clamped to 0 to 1, which trims rounding overshoot.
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

    /// Returns the same as [`eval`](Self::eval), for plain floats of `f32` or `f64`.
    ///
    /// A `t` below 0 or NaN counts as 0, and above 1 as 1.
    ///
    /// # Examples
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
            Self::Logarithmic(decades) => {
                // A `d` too small for `R` is 0 in it, and `log10(1) / 0` is not a number.
                if t == one {
                    one
                } else {
                    // At `t = 0` this is minus infinity, which the clamp below makes 0.
                    one + t.log10() / R::from_unit(decades)
                }
            }
            Self::Exp(k) => {
                let k: R = R::from_unit(k);
                // Under the epsilon the law is `t` to rounding, and `k * t` can underflow to 0.
                if k.abs() < R::EPSILON {
                    t
                } else {
                    (k * t).exp_m1() / k.exp_m1()
                }
            }
        };
        if g.is_nan() { zero } else { g.clamp(zero, one) }
    }

    /// Returns the progress at which the law first reaches `y`: [`eval_in`](Self::eval_in)
    /// backwards.
    ///
    /// It is the least `t` with `g(t) >= y`. A `y` at or below 0, or NaN, gives 0, and one at or
    /// above 1 gives 1. Where the law is flat or jumps ([`Hold`](Self::Hold), the start of
    /// [`Logarithmic`](Self::Logarithmic)) the answer is the first progress past `y`.
    ///
    /// [`Smootherstep`](Self::Smootherstep) is solved by bisection, and every other law by a
    /// formula.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Exponent, Law};
    ///
    /// assert_eq!(Law::PowerIn(Exponent::new(2.0).unwrap()).inverse_in(0.25_f64), 0.5);
    /// assert_eq!(Law::Hold.inverse_in(0.5_f64), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn inverse_in<R: Real>(self, y: R) -> R {
        let zero = R::ZERO;
        let one = R::ONE;
        if y.is_nan() || y <= zero {
            return zero;
        }
        if y >= one {
            return one;
        }
        let two = R::lit(2.0);
        let half = R::lit(0.5);
        let t = match self {
            Self::Linear => y,
            Self::Hold => one,
            Self::PowerIn(p) => pow(y, one / R::from_unit(p)),
            Self::PowerOut(p) => one - pow(one - y, one / R::from_unit(p)),
            Self::PowerInOut(p) => {
                let q = one / R::from_unit(p);
                if y < half {
                    pow(two * y, q) / two
                } else {
                    one - pow(two - two * y, q) / two
                }
            }
            Self::Smootherstep => {
                let (mut low, mut high) = (zero, one);
                // Each step halves the bracket, until its middle is one of its ends.
                loop {
                    let mid = (low + high) * half;
                    if mid <= low || mid >= high {
                        break high;
                    }
                    if self.eval_in(mid) < y {
                        low = mid;
                    } else {
                        high = mid;
                    }
                }
            }
            Self::Logarithmic(decades) => pow(R::lit(10.0), (y - one) * R::from_unit(decades)),
            Self::Exp(k) => {
                let k: R = R::from_unit(k);
                if k.abs() < R::EPSILON {
                    y
                } else {
                    (y * k.exp_m1()).ln_1p() / k
                }
            }
        };
        if t.is_nan() { zero } else { t.clamp(zero, one) }
    }
}

// `x^p` for `x` in `[0, 1]`: the integer exponents up to 5 and the square root by exact
// operations, anything else through `Real::powf`. A zero base is 0 at every exponent: an exponent
// too small for `R` is 0 in it, and `powf(0, 0)` is 1.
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
    } else if x == R::ZERO {
        x
    } else {
        x.powf(p)
    }
}

#[cfg(test)]
mod tests;
