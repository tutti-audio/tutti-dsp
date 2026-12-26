use crate::Window;
use tutti_units::Real;

/// A window made of a few cosines: Hann, Hamming, Blackman, flat-top and their relatives.
///
/// These are the windows of everyday analysis. Each is a constant, such as [`HANN`](Self::HANN),
/// and [`new`](Self::new) builds another from its coefficients.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::{CosineWindow, Window};
///
/// assert_eq!(CosineWindow::HANN.value_at(0.0), 0.0);
/// assert_eq!(CosineWindow::HANN.value_at(0.5), 1.0);
///
/// // Every member is one formula with other numbers.
/// assert_eq!(CosineWindow::HANN, CosineWindow::new(&[0.5, 0.5]));
/// ```
///
/// # The formula
///
/// `w(t) = Σₖ (−1)ᵏ aₖ cos(2πkt)` for `t` in `[0, 1)`, with the coefficients `a₀, a₁, …`.
///
/// These are the *periodic* forms: a table divides by its size, not by the size minus one.
///
/// Two windows are equal when their coefficients are. The type is `Copy`, but not `Eq` or `Hash`,
/// because `f64` is neither.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosineWindow {
    /// `a₀, a₁, …`, applied with alternating sign. Never empty, every term finite.
    terms: &'static [f64],
}

/// The coefficients of the product of Blackman-Harris with itself.
// The product of `aⱼ cos(jθ)` and `aₖ cos(kθ)` is `½ aⱼ aₖ [cos((j+k)θ) + cos((j−k)θ)]`. The terms
// collect these by harmonic, and the sign `(−1)ᵐ` of harmonic `m` is the product of its factors'
// signs.
const SQUARED_BLACKMAN_HARRIS: [f64; 7] = {
    let a = [0.35875f64, 0.48829, 0.14128, 0.01168];
    let mut b = [0.0f64; 7];
    let mut j = 0;
    while j < 4 {
        let mut k = 0;
        while k < 4 {
            let half = 0.5 * a[j] * a[k];
            b[j + k] += half;
            b[j.abs_diff(k)] += half;
            k += 1;
        }
        j += 1;
    }
    b
};

impl CosineWindow {
    /// Creates the window with the coefficients `terms`, in the order `a₀, a₁, …`.
    ///
    /// It is `const`, so a bad constant fails the build.
    ///
    /// # Panics
    ///
    /// Panics if `terms` is empty, which would silence the signal, or if a term is NaN or infinite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// const FLAT: CosineWindow = CosineWindow::new(&[0.5, 0.5]);
    /// assert_eq!(FLAT.coherent_gain(), 0.5);
    /// ```
    #[must_use]
    pub const fn new(terms: &'static [f64]) -> Self {
        assert!(
            !terms.is_empty(),
            "a cosine window needs at least one coefficient"
        );
        let mut i = 0;
        while i < terms.len() {
            assert!(terms[i].is_finite(), "a cosine window's terms are finite");
            i += 1;
        }
        Self { terms }
    }

    /// The Hann window, the usual choice for analysis: `[0.5, 0.5]`.
    pub const HANN: Self = Self::new(&[0.5, 0.5]);

    /// The Hamming window: `[0.54, 0.46]`.
    ///
    /// It is a Hann window that does not quite reach zero. That lowers the nearest leakage (the
    /// *first sidelobe*), and the far leakage falls more slowly.
    pub const HAMMING: Self = Self::new(&[0.54, 0.46]);

    /// The Blackman window, which leaks less than Hann and blurs a tone more: `[0.42, 0.5, 0.08]`.
    ///
    /// Its [`cola_overlap`](Window::cola_overlap) is 8.
    pub const BLACKMAN: Self = Self::new(&[0.42, 0.5, 0.08]);

    /// The four-term Blackman-Harris window, which leaks less than Blackman.
    ///
    /// Its coefficients are `[0.35875, 0.48829, 0.14128, 0.01168]`, and its
    /// [`cola_overlap`](Window::cola_overlap) is 8.
    pub const BLACKMAN_HARRIS: Self = Self::new(&[0.35875, 0.48829, 0.14128, 0.01168]);

    /// Blackman-Harris multiplied by itself, which leaks still less far from a tone.
    ///
    /// It has seven terms. A tone looks wider than with [`BLACKMAN_HARRIS`](Self::BLACKMAN_HARRIS),
    /// so a filter designed with it has a wider transition from passed to removed frequencies.
    pub const BLACKMAN_HARRIS_SQUARED: Self = Self::new(&SQUARED_BLACKMAN_HARRIS);

    /// The Nuttall window, the four-term window that leaks least.
    ///
    /// Its highest leakage is 98 dB below the tone, against 92 dB for
    /// [`BLACKMAN_HARRIS`](Self::BLACKMAN_HARRIS). Both blur a tone equally: eight points of the
    /// spectrum wide. Its [`cola_overlap`](Window::cola_overlap) is 8.
    ///
    /// The coefficients are `[0.3635819, 0.4891775, 0.1365995, 0.0106411]` (A. H. Nuttall, "Some
    /// windows with very good sidelobe behavior", IEEE Transactions on Acoustics, Speech, and
    /// Signal Processing 29(1), 1981, pp. 84-91). They are the ones scipy gives, which calls this
    /// variation "Nuttall4c" after G. Heinzel et al., 2002.
    pub const NUTTALL: Self = Self::new(&[0.363_581_9, 0.489_177_5, 0.136_599_5, 0.010_641_1]);

    /// The flat-top window, for reading how loud a tone is.
    ///
    /// Its reading is within 0.01 dB wherever the tone falls between two points of the spectrum. A
    /// Hann window can read 1.4 dB low (the *scalloping loss*).
    ///
    /// The price is that a tone looks wide: ten points from null to null, 3.8 at -3 dB. Some
    /// weights are negative, down to -0.07, so it is not a window for overlap-add.
    ///
    /// The weight is 1 in the middle and about `-4.2e-4` at the ends. The
    /// [`coherent_gain`](Window::coherent_gain) is 0.2156 and the
    /// [`cola_overlap`](Window::cola_overlap) 16.
    ///
    /// The coefficients are `[0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]` (G.
    /// D'Antona and A. Ferrero, *Digital Signal Processing for Measurement Systems*, Springer,
    /// 2006, p. 70), as scipy gives them.
    pub const FLAT_TOP: Self = Self::new(&[
        0.215_578_95,
        0.416_631_58,
        0.277_263_158,
        0.083_578_947,
        0.006_947_368,
    ]);

    /// The rectangular window, every weight 1, for a block that needs no fading.
    ///
    /// Its [`cola_overlap`](Window::cola_overlap) is 1.
    pub const RECTANGULAR: Self = Self::new(&[1.0]);

    /// Returns the weight at `x`, counted from the middle of the window instead of its start.
    ///
    /// `x` runs over `[−0.5, 0.5]` and the peak is at 0. Use it to weigh a filter that is symmetric
    /// about its centre. Outside that range the window repeats.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::CosineWindow;
    ///
    /// assert_eq!(CosineWindow::HANN.centred(0.0), 1.0);
    /// assert!(CosineWindow::HANN.centred(0.5).abs() < 1e-15);
    /// // One whole window further on is the same weight.
    /// assert!((CosineWindow::HANN.centred(0.25) - CosineWindow::HANN.centred(1.25)).abs() < 1e-12);
    /// ```
    #[inline]
    #[must_use]
    pub fn centred(&self, x: f64) -> f64 {
        let phase = core::f64::consts::TAU * x;
        self.terms
            .iter()
            .enumerate()
            .map(|(k, &a)| a * <f64 as Real>::cos(k as f64 * phase))
            .sum()
    }

    /// Returns the number of coefficients.
    #[inline]
    #[must_use]
    pub const fn term_count(&self) -> usize {
        self.terms.len()
    }
}

/// The name a [`CosineWindow`] is saved under: one per associated constant.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(rename = "CosineWindow")]
enum CosineName {
    Rectangular,
    Hann,
    Hamming,
    Blackman,
    BlackmanHarris,
    BlackmanHarrisSquared,
    Nuttall,
    FlatTop,
}

#[cfg(feature = "serde")]
impl CosineName {
    const fn window(self) -> CosineWindow {
        match self {
            Self::Rectangular => CosineWindow::RECTANGULAR,
            Self::Hann => CosineWindow::HANN,
            Self::Hamming => CosineWindow::HAMMING,
            Self::Blackman => CosineWindow::BLACKMAN,
            Self::BlackmanHarris => CosineWindow::BLACKMAN_HARRIS,
            Self::BlackmanHarrisSquared => CosineWindow::BLACKMAN_HARRIS_SQUARED,
            Self::Nuttall => CosineWindow::NUTTALL,
            Self::FlatTop => CosineWindow::FLAT_TOP,
        }
    }

    /// The name of `window`, when its coefficients are those of a named window.
    fn from_window(window: &CosineWindow) -> Option<Self> {
        [
            Self::Rectangular,
            Self::Hann,
            Self::Hamming,
            Self::Blackman,
            Self::BlackmanHarris,
            Self::BlackmanHarrisSquared,
            Self::Nuttall,
            Self::FlatTop,
        ]
        .into_iter()
        .find(|name| name.window() == *window)
    }
}

/// A window saves as its name, such as `"Hann"` or `"FlatTop"`.
///
/// A window made by [`new`](CosineWindow::new) from other coefficients has no name, so serializing
/// it is an error.
#[cfg(feature = "serde")]
impl serde::Serialize for CosineWindow {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        CosineName::from_window(self)
            .ok_or_else(|| {
                serde::ser::Error::custom("a cosine window with no name cannot be saved")
            })?
            .serialize(serializer)
    }
}

/// Reads a name and returns that window; an unknown name is an error.
#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CosineWindow {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(CosineName::deserialize(deserializer)?.window())
    }
}

impl Default for CosineWindow {
    /// [`HANN`](Self::HANN).
    fn default() -> Self {
        Self::HANN
    }
}

impl Window for CosineWindow {
    #[inline]
    fn value_at(&self, t: f64) -> f64 {
        let phase = core::f64::consts::TAU * t;
        self.terms
            .iter()
            .enumerate()
            .map(|(k, &a)| {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                sign * a * <f64 as Real>::cos(k as f64 * phase)
            })
            .sum()
    }

    /// Returns `a₀`, the mean of the window: the other cosines average to zero.
    #[inline]
    fn coherent_gain(&self) -> f64 {
        self.terms[0]
    }

    /// Returns the first power of two at or above `2K − 1`, for a window of `K` coefficients.
    ///
    /// It is exact, where the trait's default tests samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// assert_eq!(CosineWindow::HANN.cola_overlap(), 4);
    /// assert_eq!(CosineWindow::BLACKMAN.cola_overlap(), 8);
    /// ```
    ///
    /// # Background
    ///
    /// Squaring a window of `K` terms gives harmonics up to `2(K − 1)`. Adding it at an overlap `R`
    /// cancels every harmonic that is not a multiple of `R`. So the sum is flat when `R ≥ 2K − 1`.
    ///
    /// | terms | `2K − 1` | overlap |
    /// |---|---|---|
    /// | 1 (rectangular) | 1 | 1 |
    /// | 2 (Hann, Hamming) | 3 | 4 |
    /// | 3 (Blackman) | 5 | 8 |
    /// | 4 (Blackman-Harris) | 7 | 8 |
    /// | 7 (Blackman-Harris squared) | 13 | 16 |
    #[inline]
    fn cola_overlap(&self) -> usize {
        (2 * self.terms.len() - 1).next_power_of_two()
    }
}

#[cfg(test)]
pub(crate) mod tests;
