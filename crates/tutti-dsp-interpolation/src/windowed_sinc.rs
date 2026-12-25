use tutti_dsp_window::CosineWindow;
use tutti_units::Real;

/// The windowed-sinc kernel: a sinc low-pass cut at a fraction of the Nyquist rate, tapered by a
/// [`CosineWindow`] over a fixed number of zero crossings each side, evaluated at any fractional
/// offset (after Julius O. Smith, *Physical Audio Signal Processing*, "Windowed Sinc
/// Interpolation").
///
/// This is the kernel of band-limited interpolation, which reads a signal between its samples:
/// `x(t) = sum_m x[m] kernel(t - m)`. A caller that needs a response evaluated at arbitrary
/// offsets (a rate change where each output tap sits at its own fractional input position) owns
/// the loop and the batching and asks this for the weights.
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
///
/// # Serde
///
/// With the `serde` feature a kernel saves as its `cutoff`, `half` (the half-width) and `window`,
/// and is read back under the rule of [`new`](Self::new): a `cutoff` or `half` that is not finite
/// and positive is refused, so a saved kernel reads back bit for bit.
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
        (is_finite_positive(cutoff) && is_finite_positive(crossings)).then(|| Self {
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
        // A cutoff or a half-width near `f64::MAX` takes `x` past the floats: the sinc's limit is
        // 0 there, and `inf * 0` at the centre is 1 like any centre.
        let sinc = if t == 0.0 || x == 0.0 {
            1.0
        } else if x.is_infinite() {
            0.0
        } else {
            <f64 as Real>::sin(x) / x
        };
        self.cutoff * sinc * self.window.centred(t / (2.0 * self.half))
    }
}

fn is_finite_positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

/// The saved form of a [`WindowedSinc`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "WindowedSinc")]
struct WindowedSincForm {
    cutoff: f64,
    half: f64,
    window: CosineWindow,
}

#[cfg(feature = "serde")]
impl serde::Serialize for WindowedSinc {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        WindowedSincForm {
            cutoff: self.cutoff,
            half: self.half,
            window: self.window,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for WindowedSinc {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let WindowedSincForm {
            cutoff,
            half,
            window,
        } = WindowedSincForm::deserialize(deserializer)?;
        if !is_finite_positive(cutoff) {
            return Err(serde::de::Error::custom(
                "the cutoff of a windowed sinc is finite and positive",
            ));
        }
        if !is_finite_positive(half) {
            return Err(serde::de::Error::custom(
                "the half-width of a windowed sinc is finite and positive",
            ));
        }
        Ok(Self {
            cutoff,
            half,
            window,
        })
    }
}

#[cfg(test)]
mod tests;
