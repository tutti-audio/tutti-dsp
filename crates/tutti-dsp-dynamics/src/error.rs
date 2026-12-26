use tutti_dsp_section::DesignError;

/// The error returned when a processor or a curve refuses a setting.
///
/// Every setting is checked before any is changed, so a refused set leaves the processor as it was.
///
/// # Examples
///
/// A threshold that is not a number is refused, and the error names it:
///
/// ```
/// use tutti_dsp_dynamics::{CompressorCurve, ControlsError};
/// use tutti_units::{CompressionRatio, Db};
///
/// let error = CompressorCurve::new(Db::new(f64::NAN), Some(CompressionRatio::new(4.0).unwrap()), Db::new(0.0))
///     .unwrap_err();
/// assert!(matches!(error, ControlsError::NotFinite { control: "threshold", .. }));
/// assert_eq!(error.to_string(), "the control `threshold` is NaN, which is not a finite number");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ControlsError {
    /// A setting that must be a number is NaN or infinite.
    #[error("the control `{control}` is {value}, which is not a finite number")]
    NotFinite {
        /// The name of the field that was refused.
        control: &'static str,
        /// The value given.
        value: f64,
    },
    /// A setting is outside the range it has.
    #[error("the control `{control}` is {value}: it must be {requirement}")]
    OutOfRange {
        /// The name of the field that was refused.
        control: &'static str,
        /// The value given.
        value: f64,
        /// A description of the allowed range, for the message.
        requirement: &'static str,
    },
    /// A filter in the settings cannot be built at this sample rate.
    ///
    /// This happens to a key filter, a bell or an envelope filter, usually because its frequency is
    /// not between 0 Hz and the Nyquist frequency (half the sample rate). The [`DesignError`] says
    /// which.
    #[error("a filter cannot be designed at the rate: {0}")]
    Design(#[from] DesignError),
}

/// `value` if it is finite, else the refusal naming `control`.
pub(crate) fn finite(control: &'static str, value: f64) -> Result<f64, ControlsError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ControlsError::NotFinite { control, value })
    }
}

/// `value` if it is finite and within `min..=max`, else the refusal naming `control`.
pub(crate) fn within(
    control: &'static str,
    value: f64,
    min: f64,
    max: f64,
    requirement: &'static str,
) -> Result<f64, ControlsError> {
    let value = finite(control, value)?;
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(ControlsError::OutOfRange {
            control,
            value,
            requirement,
        })
    }
}
