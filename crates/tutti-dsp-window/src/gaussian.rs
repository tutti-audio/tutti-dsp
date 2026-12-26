use tutti_units::{Real, Unit};

use crate::Window;

/// The width of a Gaussian window, `σ`, as a share of the block: finite and above 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::GaussianSigma;
///
/// assert_eq!(GaussianSigma::new(0.1).unwrap().get(), 0.1);
/// assert_eq!(GaussianSigma::new(0.0), None);
/// assert_eq!(GaussianSigma::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(
    what = "a finite width above 0, in window lengths",
    valid = |raw| raw.is_finite() && raw > 0.0
))]
pub struct GaussianSigma(f64);

/// A bell-shaped window, centred on the block.
///
/// A tone's spectrum through it is a bell too, with no side peaks while the window is narrow. A
/// narrow window looks short in time and blurred in frequency; a wide one the reverse.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::{GaussianSigma, GaussianWindow, Window};
///
/// let gaussian = GaussianWindow::new(GaussianSigma::new(0.1).unwrap());
/// assert_eq!(gaussian.value_at(0.5), 1.0);
/// // One sigma from the middle the weight is `exp(-1/2)`.
/// assert!((gaussian.value_at(0.6) - (-0.5f64).exp()).abs() < 1e-12);
/// ```
///
/// # The shape
///
/// `w(t) = exp(-((t - 1/2) / σ)² / 2)` for `t` in `[0, 1)`. The weight is a half at `σ √(2 ln 2)`
/// from the middle, so the full width at half maximum is `2.355 σ`.
///
/// The window is cut off at both ends, where its weight is `exp(-1 / 8σ²)`. At a `σ` of 0.1 or less
/// that is 4e-6 or under, close to the ideal bell. A wide window has the side peaks of the cut.
///
/// The window is symmetric, as the Kaiser window is. Its
/// [`coherent_gain`](Window::coherent_gain) is `σ √(2π)` for a narrow window.
///
/// # Background
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Gaussian Window and Transform":
/// `exp(-t² / 2σ²)` has the transform `exp(-ω² σ² / 2)`. No other function has a smaller product of
/// the width of the function and the width of its transform.
///
/// With the `serde` feature it saves as its `sigma`, and a value outside the range is refused on
/// read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianWindow {
    sigma: GaussianSigma,
}

impl GaussianWindow {
    /// Creates the window of width `sigma`.
    ///
    /// See [`GaussianWindow`] for an example.
    #[must_use]
    pub const fn new(sigma: GaussianSigma) -> Self {
        Self { sigma }
    }

    /// Returns the width.
    #[must_use]
    pub const fn sigma(&self) -> GaussianSigma {
        self.sigma
    }
}

impl Window for GaussianWindow {
    #[inline]
    fn value_at(&self, t: f64) -> f64 {
        let x = (t - 0.5) / self.sigma.get();
        <f64 as Real>::exp(-0.5 * x * x)
    }
}

#[cfg(test)]
mod tests;
