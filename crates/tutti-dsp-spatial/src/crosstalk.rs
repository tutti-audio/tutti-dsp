mod shadow;

pub use shadow::{ShadowCanceller, ShadowDelayError, ShadowGain, ShadowSetting};

#[cfg(feature = "fft")]
mod regularised;

#[cfg(feature = "fft")]
pub use regularised::{CrosstalkDesign, CrosstalkError, CrosstalkFilters, Regularisation};
