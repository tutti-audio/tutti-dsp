//! [`Stopband`]: the attenuation a FIR design reaches in its stopband.

use tutti_units::{Db, Unit};

/// How far below the passband a design's stopband sits: above 0 dB and at most 300 dB.
///
/// A design's passband ripple is about `10^(-attenuation / 20)`. The top is [`MAX`](Self::MAX): `f64`
/// taps resolve about 313 dB below the passband (their epsilon), so a deeper stopband is not
/// representable, and past it the window's Bessel term overflows. [`new`](Self::new) refuses anything
/// else and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::Stopband;
/// use tutti_units::Db;
///
/// assert!(Stopband::new(Db::new(60.0)).is_some());
/// assert_eq!(Stopband::new(Db::new(0.0)), None);
/// assert_eq!(Stopband::new(Db::new(300.1)), None);
/// assert_eq!(Stopband::MAX.get(), Db::new(300.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a stopband attenuation above 0 dB and at most 300 dB",
    valid = |raw| raw.get().is_finite() && raw.get() > 0.0 && raw.get() <= 300.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Stopband(Db);

impl Stopband {
    /// The deepest stopband a design takes, 300 dB.
    pub const MAX: Self = Self(Db::new(300.0));
}

#[cfg(test)]
mod tests;
