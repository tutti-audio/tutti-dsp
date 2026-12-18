//! Where a denoiser takes its noise from: a fixed profile, or a tracker that follows the noise.

use tutti_spectrum::{Bin, ColumnCount, Spectrum};
use tutti_units::Real;

use super::NoiseProfile;
use crate::hpss::MaskError;

/// The noise a [`GainRule`](super::GainRule) takes each noisy frame against.
///
/// A source is a kind of noise knowledge, so it is a type, as a gain rule is: a
/// [`NoiseProfile`] is a source that never changes (the noise a caller captured), and
/// [`MinimumStatistics`](super::MinimumStatistics) is one that follows the noise from the noisy
/// frames themselves. A source owns its state, sized when it is built.
pub trait NoiseSource<F: Real> {
    /// The bins of every frame the source takes and the profile it writes.
    fn bins(&self) -> ColumnCount<Bin>;

    /// Takes the magnitudes of the next noisy frame, which moves a tracking source's
    /// [`profile`](Self::profile) to this frame. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when the frame is not [`bins`](Self::bins) wide, and
    /// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value. A tracking
    /// source forgets what it knew then; a fixed one is unchanged.
    fn observe(&mut self, noisy: Spectrum<'_, F, Bin>) -> Result<(), MaskError>;

    /// The noise magnitudes as of the last observed frame.
    fn profile(&self) -> &NoiseProfile<F>;

    /// Forgets what the observed frames taught: a tracking source starts again, a fixed one is
    /// unchanged.
    fn reset(&mut self);
}

impl<F: Real> NoiseSource<F> for NoiseProfile<F> {
    fn bins(&self) -> ColumnCount<Bin> {
        NoiseProfile::bins(self)
    }

    fn observe(&mut self, _noisy: Spectrum<'_, F, Bin>) -> Result<(), MaskError> {
        Ok(())
    }

    fn profile(&self) -> &NoiseProfile<F> {
        self
    }

    fn reset(&mut self) {}
}
