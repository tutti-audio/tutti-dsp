use tutti_units::Unit;

/// The power `p` in the curve `t^p` of [`Law::PowerIn`](crate::Law::PowerIn) and its relatives:
/// any finite number above 0. `2.0` is a quadratic, `0.5` a square root.
///
/// [`new`](Self::new) returns `None` for anything else (NaN, infinity, zero, negatives).
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Exponent, Law};
/// use tutti_units::Normalized;
/// assert_eq!(
///     Law::PowerIn(Exponent::new(2.0).unwrap()).eval(Normalized::new(0.5).unwrap()),
///     Normalized::new(0.25).unwrap()
/// );
/// assert!(Exponent::new(f64::NAN).is_none());
/// assert!(Exponent::new(0.0).is_none());
/// assert!(Exponent::new(-2.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(Serde(feature = "serde"))]
#[unit(range(
    what = "a finite exponent above 0",
    valid = |raw| raw.is_finite() && raw > 0.0
))]
pub struct Exponent(f64);

/// The curvature `k` of [`Law::Exp`](crate::Law::Exp), the exponent in `e^(k t)`: a finite number
/// from -64 to 64 inclusive. `k > 0` starts slow, `k < 0` starts fast, `0` is linear.
///
/// [`new`](Self::new) returns `None` for anything else.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Curvature, Law};
/// use tutti_units::Normalized;
/// assert!(Law::Exp(Curvature::new(3.0).unwrap()).eval(Normalized::new(0.5).unwrap()) < Normalized::new(0.5).unwrap());
/// assert!(Curvature::new(100.0).is_none());
/// assert!(Curvature::new(f64::INFINITY).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(Serde(feature = "serde"))]
#[unit(range(
    what = "a finite curvature within -64..=64",
    valid = |raw| raw.is_finite() && raw >= -64.0 && raw <= 64.0
))]
pub struct Curvature(f64);

/// The span `d` of [`Law::Logarithmic`](crate::Law::Logarithmic), in decades (factors of ten)
/// below 1: any finite number above 0. A range of `R` decibels of amplitude is `R / 20` decades.
///
/// [`new`](Self::new) returns `None` for anything else (NaN, infinity, zero, negatives).
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Decades, Law};
/// use tutti_units::Normalized;
/// let law = Law::Logarithmic(Decades::new(2.0).unwrap());
/// assert_eq!(law.eval(Normalized::new(0.1).unwrap()), Normalized::new(0.5).unwrap());
/// assert!(Decades::new(0.0).is_none());
/// assert!(Decades::new(f64::INFINITY).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(Serde(feature = "serde"))]
#[unit(range(
    what = "a finite number of decades above 0",
    valid = |raw| raw.is_finite() && raw > 0.0
))]
pub struct Decades(f64);

#[cfg(test)]
mod tests;
