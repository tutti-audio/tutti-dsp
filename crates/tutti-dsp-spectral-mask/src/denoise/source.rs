use tutti_spectrum::{Bin, ColumnCount, Spectrum};
use tutti_units::Real;

use super::NoiseProfile;
use crate::hpss::MaskError;

/// Where a gain rule learns how loud the noise is.
///
/// A [`NoiseProfile`] is a fixed source: the noise you measured.
/// [`MinimumStatistics`](super::MinimumStatistics) follows noise that changes. A source sizes its
/// memory when built.
///
/// See [`MinimumStatistics`](super::MinimumStatistics) for an example.
pub trait NoiseSource<F: Real> {
    /// Returns the number of bins of the frames it takes.
    fn bins(&self) -> ColumnCount<Bin>;

    /// Takes the next frame's sizes, updating [`profile`](Self::profile) if the source follows the
    /// noise. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when the frame is not [`bins`](Self::bins) wide, and
    /// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value. A following
    /// source forgets what it knew then. A fixed one is unchanged.
    ///
    /// See [`MinimumStatistics`](super::MinimumStatistics) for an example.
    fn observe(&mut self, noisy: Spectrum<'_, F, Bin>) -> Result<(), MaskError>;

    /// Returns the noise as of the last observed frame.
    fn profile(&self) -> &NoiseProfile<F>;

    /// Forgets what observed frames taught it. A fixed source is unchanged.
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
