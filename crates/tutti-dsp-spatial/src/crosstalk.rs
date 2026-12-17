//! Crosstalk cancellation: loudspeaker feeds that make a binaural pair arrive at the ears alone.
//!
//! Two loudspeakers heard by a listener reach each ear by two paths, the near one and the far one
//! across the head. A binaural signal played over them is smeared by the far paths. Writing the
//! ears' signals `w = C v` for the loudspeaker feeds `v` and the 2 by 2 plant `C` (the path of
//! speaker `j` to ear `i` in row `i`, column `j`), a canceller is a matrix `K` placed ahead of the
//! loudspeakers so that `C K` is a delay of the identity.
//!
//! - [`ShadowCanceller`] is the recursive form, the exact inverse of the symmetric plant of a head's
//!   shadow: a delay and a gain on each side.
//! - With the `fft` feature, `CrosstalkFilters` is the regularised inversion of a measured plant, as
//!   the impulse responses a `MatrixConvolver` runs.

mod shadow;

pub use shadow::{ShadowCanceller, ShadowDelayError, ShadowGain, ShadowSetting};

#[cfg(feature = "fft")]
mod regularised;

#[cfg(feature = "fft")]
pub use regularised::{CrosstalkDesign, CrosstalkError, CrosstalkFilters, Regularisation};
