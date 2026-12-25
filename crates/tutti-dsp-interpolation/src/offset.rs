use tutti_units::Real;

use crate::db_to_gain;

/// How a control signal moves a control: the value read off the signal is an offset in the
/// control's own unit, applied to the value the control holds.
///
/// Every variant maps the offset 0 to the value itself, bit for bit, so a signal of zeros moves
/// nothing and a caller never needs to know whether anything is driving it.
///
/// ```
/// use tutti_dsp_interpolation::Offset;
///
/// // A cutoff of 1 kHz with a signal at +1 octave is 2 kHz.
/// assert_eq!(Offset::Octaves.apply(1_000.0, 1.0), 2_000.0);
/// // A mix of 0.25 with a signal at +0.5 is 0.75.
/// assert_eq!(Offset::Linear.apply(0.25, 0.5), 0.75);
/// // A gain of 0.5 with a signal at +20 dB is 5.
/// assert_eq!(Offset::Decibels.apply(0.5, 20.0), 5.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Offset {
    /// The offset is added to the value: `value + offset`. For a mix, a pan or a time.
    Linear,
    /// The offset is in octaves: `value * 2^offset`. For a frequency.
    Octaves,
    /// The offset is in decibels: `value * 10^(offset / 20)`. For a gain.
    Decibels,
}

impl Offset {
    /// The value moved by `offset`, in the unit of `value`.
    ///
    /// An offset that is not finite (NaN or an infinity) moves nothing, and neither does one whose
    /// result is not finite (an offset of 2000 octaves overflows): the result is `value`. The
    /// result is not clamped: the range a value may take is the caller's.
    #[must_use]
    pub fn apply(self, value: f64, offset: f64) -> f64 {
        if !offset.is_finite() {
            return value;
        }
        let moved = match self {
            Self::Linear => value + offset,
            Self::Octaves => value * <f64 as Real>::exp2(offset),
            Self::Decibels => value * db_to_gain(offset),
        };
        if moved.is_finite() { moved } else { value }
    }
}

#[cfg(test)]
mod tests;
