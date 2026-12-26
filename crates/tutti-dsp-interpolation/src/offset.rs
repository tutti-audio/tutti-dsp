use tutti_units::Real;

use crate::db_to_gain;

/// How a modulating signal moves a setting: added to it, or in octaves or decibels.
///
/// A *modulating* signal wobbles or sweeps a setting while the sound plays, as an LFO (a slow
/// oscillator) does for vibrato. An offset of 0 gives back the setting exactly, whichever variant
/// you use.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::Offset;
///
/// // A filter cutoff of 1 kHz, one octave up.
/// assert_eq!(Offset::Octaves.apply(1_000.0, 1.0), 2_000.0);
/// // A dry/wet mix of 0.25, plus 0.5.
/// assert_eq!(Offset::Linear.apply(0.25, 0.5), 0.75);
/// // A gain of 0.5, up by 20 dB (ten times).
/// assert_eq!(Offset::Decibels.apply(0.5, 20.0), 5.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Offset {
    /// The offset is added: `value + offset`. For a mix, a pan or a time.
    Linear,
    /// The offset is in octaves (each one doubles): `value * 2^offset`. For a frequency.
    Octaves,
    /// The offset is in decibels, a logarithmic measure of level: `value * 10^(offset / 20)`. For a
    /// gain.
    Decibels,
}

impl Offset {
    /// Returns `value` moved by `offset`.
    ///
    /// An offset that is NaN or infinite moves nothing. So does one whose result is not finite,
    /// such as 2000 octaves. The result is not clamped to any range.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Offset;
    ///
    /// assert_eq!(Offset::Octaves.apply(440.0, -1.0), 220.0);
    /// // Not finite, or too big to represent: the value is unchanged.
    /// assert_eq!(Offset::Octaves.apply(440.0, f64::NAN), 440.0);
    /// assert_eq!(Offset::Octaves.apply(440.0, 2_000.0), 440.0);
    /// ```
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
