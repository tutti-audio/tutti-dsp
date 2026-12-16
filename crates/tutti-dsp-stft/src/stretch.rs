//! [`StretchFactor`]: the time-scale modification factor of a phase vocoder.

use tutti_units::Unit;

/// How much longer a phase vocoder makes its input: output duration over input duration, from
/// 0.25 to 4.0.
///
/// Smith, *Spectral Audio Signal Processing*, "Time Scale Modification": the analysis hop `Ra`
/// and the synthesis hop `Rs` give the factor `Rs / Ra`. 2.0 plays the input at half speed and
/// leaves its pitch where it was; 0.5 plays it at double speed.
///
/// [`new`](Self::new) refuses a value outside the range and a NaN, and never clamps;
/// [`clamped`](Self::clamped) limits it instead.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::StretchFactor;
///
/// assert_eq!(StretchFactor::new(2.0).map(StretchFactor::get), Some(2.0));
/// assert_eq!(StretchFactor::new(8.0), None);
/// assert_eq!(StretchFactor::clamped(8.0), StretchFactor::MAX);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.25, max = 4.0, neutral = 1.0))]
pub struct StretchFactor(f64);

impl StretchFactor {
    /// No stretch: the output is as long as the input.
    pub const UNITY: Self = Self::NEUTRAL;
}
