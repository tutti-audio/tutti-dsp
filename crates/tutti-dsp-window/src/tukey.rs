//! [`TukeyWindow`], the cosine-tapered window.

use tutti_units::{Normalized, Real};

use crate::Window;

/// The Tukey window, or tapered cosine, of taper fraction `α`: a flat top between two half
/// cosines, `w(t) = (1 - cos(2π d / α)) / 2` for the distance `d = min(t, 1 - t)` from the nearer end
/// under `α / 2`, and 1 from there to the middle.
///
/// `α` is the fraction of the window inside the tapers, half of it on each side: 0 is the
/// rectangular window, 1 is the periodic Hann window, and between them the window keeps its middle
/// whole and rolls the ends off smoothly, with the value and the slope continuous where the taper
/// meets the flat. It is the window of a frame that wants most of its samples at full weight but
/// no jump at its edges. The window is the one F. J. Harris, "On the Use of Windows for Harmonic
/// Analysis with the Discrete Fourier Transform", Proceedings of the IEEE 66(1), 1978, pp. 51-83,
/// is cited for by scipy, whose form this is; this crate has not read the paper.
///
/// The window is the periodic form, symmetric about the middle of `[0, 1)` with weight 0 at 0 (for
/// `α > 0`) and so, like [`CosineWindow`](crate::CosineWindow), tiles by overlap. Its
/// [`coherent_gain`](Window::coherent_gain) is `1 - α / 2` in closed form. A `t` outside `[0, 1]`
/// takes the weight of the nearer end.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::{TukeyWindow, Window};
/// use tutti_units::Normalized;
///
/// let tukey = TukeyWindow::new(Normalized::new(0.5).unwrap());
/// assert_eq!(tukey.at(0.0), 0.0);
/// assert_eq!(tukey.at(0.5), 1.0);
/// // A quarter of the way along the taper, `(1 - cos(pi/2)) / 2`.
/// assert!((tukey.at(0.125) - 0.5).abs() < 1e-15);
/// assert_eq!(tukey.coherent_gain(), 0.75);
/// ```
///
/// With the `serde` feature it saves as its `alpha`, which refuses a value outside `[0, 1]` on read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TukeyWindow {
    alpha: Normalized,
}

impl TukeyWindow {
    /// The Tukey window with the fraction `alpha` of its length in the tapers.
    #[must_use]
    pub const fn new(alpha: Normalized) -> Self {
        Self { alpha }
    }

    /// The fraction of the window in the tapers.
    #[must_use]
    pub const fn alpha(&self) -> Normalized {
        self.alpha
    }
}

impl Window for TukeyWindow {
    #[inline]
    fn at(&self, t: f64) -> f64 {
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

    /// Returns `1 - α / 2`: the flat middle is 1 and each taper averages a half.
    #[inline]
    fn coherent_gain(&self) -> f64 {
        1.0 - self.alpha.get() / 2.0
    }
}

#[cfg(test)]
mod tests;
