use tutti_dsp_window::CosineWindow;
use tutti_units::Real;

/// The most faithful way to read between samples: a windowed sinc.
///
/// Reading a recording at another speed, or converting its sample rate, means working out values
/// between the samples. A *sinc* is the ideal filter for that, and a *window* trims it to a finite
/// length. [`weight`](Self::weight) tells how much a sample at a given distance counts, and you add
/// up `sample * weight` yourself. [`tutti_dsp_sample`] does that for sample playback.
///
/// # Examples
///
/// At a cutoff of 1 the kernel is 1 at its centre and 0 at every other sample, so reading on a
/// sample gives that sample:
///
/// ```
/// use tutti_dsp_interpolation::WindowedSinc;
/// use tutti_dsp_window::CosineWindow;
///
/// let kernel = WindowedSinc::new(1.0, 16.0, CosineWindow::BLACKMAN).unwrap();
/// assert!((kernel.weight(0.0) - 1.0).abs() < 1e-7);
/// assert!(kernel.weight(3.0).abs() < 1e-7);
/// ```
///
/// # The cutoff
///
/// The *cutoff* is the highest frequency kept, as a fraction of the *Nyquist frequency* (half the
/// sample rate, the highest a signal can hold). Lower it below 1 when you read faster than
/// recorded, to remove what would otherwise turn into false tones (*aliasing*).
///
/// The weights at the offsets `t - m`, for every whole number `m`, add to 1 (to the window's
/// truncation) for a cutoff of 1 or less, so a steady signal keeps its level. A cutoff above 1 is
/// accepted, and then they do not add to 1.
///
/// The kernel is centred, so it delays nothing. Offsets are in input samples. It is computed in
/// `f64`.
///
/// # Serde
///
/// With the `serde` feature a kernel saves as its `cutoff`, `half` (the half-width) and `window`.
/// It is read back under the rule of [`new`](Self::new): a `cutoff` or `half` that is not finite
/// and positive is refused. A saved kernel reads back bit for bit.
///
/// # Background
///
/// After Julius O. Smith, *Physical Audio Signal Processing*, "Windowed Sinc Interpolation".
///
/// [`tutti_dsp_sample`]: https://github.com/tutti-audio/tutti-dsp/tree/main/crates/tutti-dsp-sample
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
    /// Creates a kernel with a `cutoff`, `crossings` zero crossings each side, and a `window`.
    ///
    /// A *zero crossing* is where the sinc passes through 0: more of them make a sharper filter and
    /// a longer sum. The half-width is `crossings / cutoff` samples, so a lower cutoff is a wider
    /// kernel. `crossings` need not be a whole number.
    ///
    /// Returns `None` if `cutoff` or `crossings` is not finite and above 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::WindowedSinc;
    /// use tutti_dsp_window::CosineWindow;
    ///
    /// let half_speed = WindowedSinc::new(0.5, 8.0, CosineWindow::BLACKMAN).unwrap();
    /// assert_eq!(half_speed.half_width(), 16.0);
    /// assert!(WindowedSinc::new(0.0, 8.0, CosineWindow::BLACKMAN).is_none());
    /// ```
    #[must_use]
    pub fn new(cutoff: f64, crossings: f64, window: CosineWindow) -> Option<Self> {
        (is_finite_positive(cutoff) && is_finite_positive(crossings)).then(|| Self {
            cutoff,
            half: crossings / cutoff,
            window,
        })
    }

    /// Returns how far the kernel reaches each side of its centre, in input samples.
    ///
    /// The weight is 0 beyond it.
    #[inline]
    #[must_use]
    pub fn half_width(&self) -> f64 {
        self.half
    }

    /// Returns how much a sample `t` input samples from the centre counts, or 0 beyond the reach.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::WindowedSinc;
    /// use tutti_dsp_window::CosineWindow;
    ///
    /// let kernel = WindowedSinc::new(1.0, 8.0, CosineWindow::BLACKMAN).unwrap();
    /// assert_eq!(kernel.weight(2.5), kernel.weight(-2.5));
    /// assert_eq!(kernel.weight(100.0), 0.0);
    /// ```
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
