//! What a processor refuses when it is given controls.

use tutti_dsp_section::DesignError;

/// A control that cannot be run: a value that is not finite, a value outside the range the control
/// has, or a filter the rate cannot design.
///
/// A processor checks all of its controls before it changes any, so a refused set leaves it as it
/// was.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ControlsError {
    /// A control that must be a number is NaN or infinite.
    #[error("the control `{control}` is {value}, which is not a finite number")]
    NotFinite {
        /// The name of the control, as its field is named.
        control: &'static str,
        /// The value given.
        value: f64,
    },
    /// A control outside the range it has.
    #[error("the control `{control}` is {value}: it must be {must}")]
    OutOfRange {
        /// The name of the control, as its field is named.
        control: &'static str,
        /// The value given.
        value: f64,
        /// The range, in words.
        must: &'static str,
    },
    /// A filter of the controls (the key filter, a bell, an envelope filter) has no design at the rate: its
    /// frequency is not above 0 Hz and below Nyquist.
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
    must: &'static str,
) -> Result<f64, ControlsError> {
    let value = finite(control, value)?;
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(ControlsError::OutOfRange {
            control,
            value,
            must,
        })
    }
}
