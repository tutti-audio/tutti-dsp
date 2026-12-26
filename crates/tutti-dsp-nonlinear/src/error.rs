use core::fmt;

/// The error returned when a setting is NaN or infinite.
///
/// `retarget` refuses such a value and changes nothing. A value read every frame has no caller to
/// refuse, so it is moved into range instead (for example by
/// [`ClipperDrive::clamped`](crate::ClipperDrive::clamped)).
///
/// # Examples
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
/// use tutti_units::{Drive, Samples};
///
/// let mut shaper =
///     Waveshaper::<f32>::new(ChannelCount::MONO, Waveshape::new(Curve::Tanh), Samples::new(64));
/// let error = shaper
///     .retarget(&WaveshaperControls { drive: Drive::new(f64::NAN) })
///     .unwrap_err();
/// assert_eq!(error.control, "drive");
/// assert_eq!(error.to_string(), "the control `drive` is NaN, which is not a finite number");
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonFiniteControl {
    /// The name of the field that was refused.
    pub control: &'static str,
    /// The value given.
    pub value: f64,
}

impl NonFiniteControl {
    /// `value` if it is finite, else the refusal naming `control`.
    pub(crate) fn check(control: &'static str, value: f64) -> Result<f64, Self> {
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Self { control, value })
        }
    }
}

impl fmt::Display for NonFiniteControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the control `{}` is {}, which is not a finite number",
            self.control, self.value
        )
    }
}

impl core::error::Error for NonFiniteControl {}
