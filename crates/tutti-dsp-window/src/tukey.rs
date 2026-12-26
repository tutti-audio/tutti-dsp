use tutti_units::{Normalized, Real};

use crate::Window;

/// A window that fades only the ends of a block and keeps the middle at full weight.
///
/// Use it when most samples should count fully but the edges must not jump. The number `α` is the
/// share of the block that fades, half at each end. At 0 nothing fades, and at 1 it is the Hann
/// window.
///
/// # Examples
///
/// Half of the block fades, a quarter at each end:
///
/// ```
/// use tutti_dsp_window::{TukeyWindow, Window};
/// use tutti_units::Normalized;
///
/// let tukey = TukeyWindow::new(Normalized::new(0.5).unwrap());
/// assert_eq!(tukey.value_at(0.0), 0.0);
/// assert_eq!(tukey.value_at(0.5), 1.0);
/// // Halfway up the fade.
/// assert!((tukey.value_at(0.125) - 0.5).abs() < 1e-15);
/// assert_eq!(tukey.coherent_gain(), 0.75);
/// ```
///
/// # The formula
///
/// Let `d = min(t, 1 - t)`, the distance from the nearer end. The weight is
/// `(1 - cos(2π d / α)) / 2` where `d` is under `α / 2`, and 1 elsewhere. Value and slope are
/// continuous where the two meet.
///
/// A `t` outside `[0, 1]` takes the weight of the nearer end. The window is periodic, like
/// [`CosineWindow`](crate::CosineWindow).
///
/// It is the tapered cosine window; see F. J. Harris, "On the Use of Windows for Harmonic Analysis
/// with the Discrete Fourier Transform", Proceedings of the IEEE 66(1), 1978.
///
/// With the `serde` feature it saves as its `alpha`, and a value outside `[0, 1]` is refused on
/// read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TukeyWindow {
    alpha: Normalized,
}

impl TukeyWindow {
    /// Creates the window with the share `alpha` of its length fading.
    ///
    /// See [`TukeyWindow`] for an example.
    #[must_use]
    pub const fn new(alpha: Normalized) -> Self {
        Self { alpha }
    }

    /// Returns the share of the window that fades.
    #[must_use]
    pub const fn alpha(&self) -> Normalized {
        self.alpha
    }
}

impl Window for TukeyWindow {
    #[inline]
    fn value_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let t = t.clamp(0.0, 1.0);
        let distance = t.min(1.0 - t);
        let alpha = self.alpha.get();
        if distance >= alpha / 2.0 {
            1.0
        } else {
            0.5 * (1.0 - <f64 as Real>::cos(core::f64::consts::TAU * distance / alpha))
        }
    }

    /// Returns `1 - α / 2`: the middle counts fully and each fade averages a half.
    #[inline]
    fn coherent_gain(&self) -> f64 {
        1.0 - self.alpha.get() / 2.0
    }
}

#[cfg(test)]
mod tests;
