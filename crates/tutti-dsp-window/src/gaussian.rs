use tutti_units::{Real, Unit};

use crate::Window;

/// The width `σ` of a Gaussian window, as a fraction of the window's length: finite and above 0.
///
/// [`new`](Self::new) refuses anything else and never clamps.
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

/// The Gaussian window `w(t) = exp(-((t - 1/2) / σ)² / 2)` for `t` in `[0, 1)`, truncated at the ends of
/// the window: a bell of standard deviation `σ` window lengths about the middle. The width `σ` is a
/// [`GaussianSigma`].
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Gaussian Window and Transform": the Gaussian
/// is the one smooth function, known in closed form, that transforms to a function of its own shape:
/// `exp(-t² / 2σ²)` has the transform `exp(-ω² σ² / 2)`, a Gaussian of standard deviation `1/σ`, and
/// it has the least product of the widths of the function and its transform. Its transform has no
/// sidelobes until the truncation shows: the window is cut at `t = 0` and `t = 1`, where its weight
/// is `exp(-1 / 8σ²)`, so a narrow window (`σ` of 0.1 or less, a weight of 4e-6 or under at the ends)
/// is close to the ideal one and a wide window has the sidelobes of the cut. The weight is 1 at the
/// middle, `exp(-1/2)` at `σ` either side and a half at `σ √(2 ln 2)` (the full width at half
/// maximum is `2.355 σ`).
///
/// The window is symmetric about the middle, so, as the Kaiser window, `value_at(i / size)` tiles
/// without repeating a point. The default [`coherent_gain`](Window::coherent_gain) (the sum of 4096
/// samples) and [`cola_overlap`](Window::cola_overlap) apply; the mean is `σ √(2π)` for a narrow window.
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
/// With the `serde` feature it saves as its `sigma`, which refuses a value outside the range on read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianWindow {
    sigma: GaussianSigma,
}

impl GaussianWindow {
    /// The Gaussian window of width `sigma`.
    #[must_use]
    pub const fn new(sigma: GaussianSigma) -> Self {
        Self { sigma }
    }

    /// The width the window was built with.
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
