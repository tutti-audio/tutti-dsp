//! The windowed-sinc kernel: a low-pass impulse response, evaluated at any fractional offset
//! (after Julius O. Smith, *Physical Audio Signal Processing*, "Windowed Sinc Interpolation").
//!
//! This is the kernel of band-limited interpolation, which reads a signal between its samples:
//! `x(t) = sum_m x[m] kernel(t - m)`. A caller that needs a response evaluated at arbitrary
//! offsets (a rate change where each output tap sits at its own fractional input position) owns
//! the loop and the batching and asks this for the weights.

use tutti_dsp_window::CosineWindow;
use tutti_units::Real;

/// A sinc low-pass cut at a fraction of the Nyquist rate, tapered by a [`CosineWindow`] over a
/// fixed number of zero crossings each side.
///
/// Offsets are in input samples. The kernel is centred (`weight(0)` is the peak and
/// `weight(-t) == weight(t)`), so it delays nothing. It is scaled so that the weights at the
/// offsets `t - m`, for every whole number `m`, sum to 1 (to the window's truncation) for a cutoff
/// at or below 1, so a constant signal keeps its level; a cutoff above 1 is accepted, and then the
/// sum is not 1. It is evaluated in `f64`; the sample sums that use it stay in the caller.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::WindowedSinc;
/// use tutti_dsp_window::CosineWindow;
///
/// let kernel = WindowedSinc::new(1.0, 16.0, CosineWindow::BLACKMAN).unwrap();
/// // At a cutoff of Nyquist the kernel is 1 at the centre and 0 at every other sample.
/// assert!((kernel.weight(0.0) - 1.0).abs() < 1e-7);
/// assert!(kernel.weight(3.0).abs() < 1e-7);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowedSinc {
    /// The cutoff as a fraction of Nyquist, in `(0, ∞)`. A plain ratio:
    /// no unit covers it.
    cutoff: f64,
    /// The half-width of the support, in input samples.
    half: f64,
    window: CosineWindow,
}

impl WindowedSinc {
    /// A kernel with `cutoff` (a fraction of Nyquist, so 1.0 passes up to it)
    /// and `crossings` zero crossings of the sinc each side of the centre,
    /// shaped by `window`.
    ///
    /// The support's half-width is `crossings / cutoff` samples: a lower cutoff is a wider kernel.
    /// `crossings` need not be a whole number.
    ///
    /// Returns `None` if `cutoff` or `crossings` is not finite and positive.
    #[must_use]
    pub fn new(cutoff: f64, crossings: f64, window: CosineWindow) -> Option<Self> {
        let ok = |v: f64| v.is_finite() && v > 0.0;
        (ok(cutoff) && ok(crossings)).then(|| Self {
            cutoff,
            half: crossings / cutoff,
            window,
        })
    }

    /// The half-width of the support, in input samples: the kernel is zero
    /// beyond `±half_width`.
    #[inline]
    #[must_use]
    pub fn half_width(&self) -> f64 {
        self.half
    }

    /// The kernel at offset `t` input samples from its centre, or 0 beyond
    /// [`half_width`](Self::half_width).
    #[inline]
    #[must_use]
    pub fn weight(&self, t: f64) -> f64 {
        if t.abs() > self.half {
            return 0.0;
        }
        let x = core::f64::consts::PI * self.cutoff * t;
        let sinc = if x == 0.0 {
            1.0
        } else {
            <f64 as Real>::sin(x) / x
        };
        self.cutoff * sinc * self.window.centred(t / (2.0 * self.half))
    }
}

#[cfg(test)]
mod tests;
