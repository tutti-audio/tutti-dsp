use tutti_units::Unit;

/// The power `p` in an ease curve `t^p` ([`Law::PowerIn`](crate::Law::PowerIn)), above 0.
///
/// `2.0` is a quadratic and `0.5` a square root. [`new`](Self::new) returns `None` for zero,
/// negatives, NaN and infinity.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Exponent, Law};
/// use tutti_units::Normalized;
///
/// let law = Law::PowerIn(Exponent::new(2.0).unwrap());
/// assert_eq!(law.eval(Normalized::new(0.5).unwrap()), Normalized::new(0.25).unwrap());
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

/// How curved an exponential is ([`Law::Exp`](crate::Law::Exp)), from -64 to 64.
///
/// Above 0 starts slow, below 0 starts fast, and 0 is straight. [`new`](Self::new) returns `None`
/// for anything outside the range, NaN and infinity included.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Curvature, Law};
/// use tutti_units::Normalized;
///
/// let half = Normalized::new(0.5).unwrap();
/// assert!(Law::Exp(Curvature::new(3.0).unwrap()).eval(half) < half);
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

/// The span of a [logarithmic curve](crate::Law::Logarithmic), in factors of ten, above 0.
///
/// A range of `R` decibels of amplitude is `R / 20` decades. [`new`](Self::new) returns `None` for
/// zero, negatives, NaN and infinity.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Decades, Law};
/// use tutti_units::Normalized;
///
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
