//! Spectral denoising: a noise source (a profile the caller captures, or a tracker that follows
//! the noise), and a gain rule that turns a noisy magnitude and the noise into a gain per bin.
//!
//! A [`GainRule`] is a kind of denoiser, so it is a type, as `GainCurve` is in `tutti-dsp-dynamics`:
//! [`SpectralSubtraction`] (Boll, 1979) is the first and [`Wiener`] (with the decision-directed
//! estimate of Ephraim and Malah, 1984) the second, and [`LogSpectralAmplitude`] (Ephraim and Malah, 1985)
//! the third, which shares the decision-directed estimate. The profile is a [`NoiseProfile`], the average
//! magnitude per bin of frames of noise that a [`NoiseAverager`] collects. The profile is a
//! [`NoiseSource`] that never changes; [`MinimumStatistics`] (Martin, 2001) is one that follows the
//! noise.

mod exponential_integral;
mod log_spectral;
mod priori;
mod profile;
mod rule;
#[cfg(feature = "stft")]
mod runner;
mod source;
mod subtraction;
#[cfg(test)]
mod tests;
mod tracker;
mod wiener;

use tutti_spectrum::{Bin, GridError, Spectrum, SpectrumMut};
use tutti_units::Real;

use crate::hpss::{MaskError, is_magnitude};
pub use log_spectral::{LogSpectralAmplitude, LogSpectralLaw};
pub use priori::Smoothing;
pub use profile::{NoiseAverager, NoiseProfile};
pub use rule::{DecisionRule, GainLaw};
#[cfg(feature = "stft")]
pub use runner::Denoiser;
pub use source::NoiseSource;
pub use subtraction::{OverSubtraction, SpectralFloor, SpectralSubtraction};
pub use tracker::{MinimumStatistics, SearchWindow, SearchWindowError};
pub use wiener::{Wiener, WienerLaw};

/// A rule that gives the gain of each bin of a noisy frame from its magnitude and the noise's.
///
/// Every gain is from 0 to 1 and finite for a finite, non-negative input; a bin with no noise has
/// gain 1. A rule that keeps state across frames (a smoothed estimate) owns it, sized when the rule
/// is built, and clears it in [`reset`](Self::reset).
pub trait GainRule {
    /// Writes to `gains` the gain of each bin of the frame whose magnitudes are `noisy`, against
    /// the noise magnitudes `noise` of the same bins. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when the three frames, or the rule's own bins, are not the same
    /// width, and [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite magnitude.
    /// Nothing is written and no state moves then.
    fn gains<F: Real>(
        &mut self,
        noisy: Spectrum<'_, F, Bin>,
        noise: Spectrum<'_, F, Bin>,
        gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError>;

    /// Forgets the state of earlier frames.
    fn reset(&mut self);
}

/// The three frames of a call have `bins` bins and hold magnitudes.
pub(crate) fn check_frames<F: Real>(
    bins: usize,
    noisy: &Spectrum<'_, F, Bin>,
    noise: &Spectrum<'_, F, Bin>,
    gains: &SpectrumMut<'_, F, Bin>,
) -> Result<(), MaskError> {
    for found in [noisy.len().get(), noise.len().get(), gains.len().get()] {
        if found != bins {
            return Err(GridError::Width {
                axis: "bin",
                expected: bins,
                found,
            }
            .into());
        }
    }
    for frame in [noisy, noise] {
        if let Some(bin) = frame.iter().position(|&v| !is_magnitude(v)) {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
    }
    Ok(())
}
