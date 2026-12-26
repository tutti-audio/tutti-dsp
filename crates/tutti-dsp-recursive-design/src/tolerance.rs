use tutti_units::{Db, Real, Unit};

/// How much the passed band of a filter may waver, in decibels: above 0 and at most 20.
///
/// It is the gap between the highest and lowest level there. [`new`](Self::new) refuses other
/// values and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::PassbandRipple;
/// use tutti_units::Db;
///
/// assert!(PassbandRipple::new(Db::new(1.0)).is_some());
/// assert!(PassbandRipple::new(Db::new(0.0)).is_none());
/// assert!(PassbandRipple::new(Db::new(21.0)).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a ripple above 0 dB and at most 20 dB",
    valid = |raw| raw.get() > 0.0 && raw.get() <= 20.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PassbandRipple(Db);

/// How far down the removed band of a filter stays, in decibels: above 0 and at most 150.
///
/// [`new`](Self::new) refuses other values and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::StopbandAttenuation;
/// use tutti_units::Db;
///
/// assert!(StopbandAttenuation::new(Db::new(60.0)).is_some());
/// assert!(StopbandAttenuation::new(Db::new(-3.0)).is_none());
/// assert!(StopbandAttenuation::new(Db::new(151.0)).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "an attenuation above 0 dB and at most 150 dB",
    valid = |raw| raw.get() > 0.0 && raw.get() <= 150.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct StopbandAttenuation(Db);

/// The ripple factor `e = sqrt(10^(db / 10) - 1)` of a ripple or an attenuation of `db` decibels.
pub(crate) fn epsilon(db: Db) -> f64 {
    let amplitude = db.to_amplitude().get();
    let power = amplitude * amplitude;
    <f64 as Real>::sqrt(power - 1.0)
}

#[cfg(test)]
mod tests;
