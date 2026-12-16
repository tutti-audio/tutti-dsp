//! What a processor refuses when it is given controls.

use tutti_dsp_section::DesignError;

/// A control value that a processor refuses: one that is not finite, one outside the range the
/// control has, or a filter the rate cannot design.
///
/// A processor checks all of its controls before it changes any, so a refused set leaves it as it
/// was.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::{Compressor, CompressorControls, ControlsError, GAIN_RAMP};
/// use tutti_buffers::ChannelCount;
/// use tutti_units::{Db, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut compressor =
///     Compressor::<f32>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate));
/// let error = compressor
///     .retarget(&CompressorControls { threshold: Db::new(f64::NAN), ..CompressorControls::default() })
///     .unwrap_err();
/// assert!(matches!(error, ControlsError::NotFinite { control: "threshold", .. }));
/// assert_eq!(error.to_string(), "the control `threshold` is NaN, which is not a finite number");
/// ```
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
        /// A description of the allowed range, for the message.
        must: &'static str,
    },
    /// A filter in the controls (a key filter, a bell, an envelope filter) cannot be built at this
    /// sample rate, usually because its frequency is not between 0 Hz and the Nyquist frequency;
    /// [`DesignError`] says which.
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
