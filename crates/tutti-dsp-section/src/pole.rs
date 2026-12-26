use tutti_units::Unit;

/// The pole `p` of a one-pole low-pass `(1 - p) / (1 - p z^-1)`: from 0 up to but not including 1.
///
/// 0 passes everything (the filter is a gain of one) and a pole near 1 smooths heavily; at 1 the
/// filter holds its input out and the gain at DC is no longer 1, so 1 is refused with the rest of
/// what is not in `0..1`. [`new`](Self::new) never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::Pole;
///
/// assert_eq!(Pole::new(0.5).map(Pole::get), Some(0.5));
/// assert_eq!(Pole::new(1.0), None);
/// assert_eq!(Pole::ZERO.get(), 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a pole from 0 up to but not including 1",
    valid = |raw| raw.is_finite() && raw >= 0.0 && raw < 1.0
))]
/// The feedback factor of a one-pole low-pass: from 0 up to, but not including, 1.
///
/// The filter is `(1 - p) / (1 - p z^-1)`. At 0 the input passes unchanged, and near 1 it is
/// smoothed heavily.
///
/// 1 is refused, because the filter would no longer pass a constant. [`new`](Self::new) returns
/// `None` for anything outside the range and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::Pole;
///
/// assert_eq!(Pole::new(0.5).map(Pole::get), Some(0.5));
/// assert_eq!(Pole::new(1.0), None);
/// ```
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Pole(f64);

impl Pole {
    /// No smoothing: the input passes unchanged.
    pub const ZERO: Self = Self(0.0);
}

#[cfg(test)]
mod tests;
