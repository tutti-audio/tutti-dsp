use tutti_units::{Db, Unit};

/// How far down the removed frequencies are, in decibels: above 0 and at most 300.
///
/// 60 dB leaves a thousandth of the level. The passed frequencies ripple by about the same
/// fraction, `10^(-attenuation / 20)`.
///
/// The limit is [`MAX`](Self::MAX): `f64` taps cannot express much more than 300 dB.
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
    /// The deepest attenuation a design takes, 300 dB.
    pub const MAX: Self = Self(Db::new(300.0));
}

#[cfg(test)]
mod tests;
