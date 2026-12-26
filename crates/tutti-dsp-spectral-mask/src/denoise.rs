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
pub use log_spectral::LogSpectralAmplitude;
pub use priori::Smoothing;
pub use profile::{NoiseAverager, NoiseProfile};
#[cfg(feature = "stft")]
pub use runner::Denoiser;
pub use source::NoiseSource;
pub use subtraction::{OverSubtraction, SpectralFloor, SpectralSubtraction};
pub use tracker::{MinimumStatistics, SearchWindow, SearchWindowError};
pub use wiener::Wiener;

/// Decides how much of each frequency to keep in a noisy frame.
///
/// A rule reads the size of each bin in the frame and the size expected from noise alone. It writes
/// a gain from 0 to 1 for each bin: near 1 where the bin stands well above the noise, lower where
/// it does not. A bin with no noise gets gain 1.
///
/// The rules are [`SpectralSubtraction`], the simplest, then [`Wiener`] and
/// [`LogSpectralAmplitude`]. The noise comes from a [`NoiseSource`].
///
/// A rule that remembers earlier frames sizes that memory when it is built, and clears it in
/// [`reset`](Self::reset). See each rule for an example.
pub trait GainRule {
    /// Writes to `gains` the gain of each bin, from the frame's magnitudes `noisy` and the noise's
    /// `noise`. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when the three frames, or the rule's own memory, differ in bin
    /// count. Returns [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value.
    /// Nothing is written and no state changes then.
    ///
    /// See [`SpectralSubtraction`] for an example.
    fn gains<F: Real>(
        &mut self,
        noisy: Spectrum<'_, F, Bin>,
        noise: Spectrum<'_, F, Bin>,
        gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError>;

    /// Forgets earlier frames.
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
