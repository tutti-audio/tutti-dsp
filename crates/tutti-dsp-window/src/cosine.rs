//! [`CosineWindow`], the generalized cosine family.

use crate::Window;
use tutti_units::Real;

/// A window of the generalized cosine family, `w(t) = Σₖ (−1)ᵏ aₖ cos(2πkt)` for `t` in `[0, 1)`.
///
/// The rectangular, Hann, Hamming, Blackman, Blackman-Harris, Nuttall and flat-top windows are this one
/// formula with different coefficients `a₀, a₁, …`; each is an associated constant ([`HANN`](Self::HANN), …),
/// and [`new`](Self::new) builds any other member. They are the periodic forms, divided by the
/// size and not by the size minus one.
///
/// `CosineWindow` is `Copy` and `PartialEq`, so a type that derives them can hold a window by
/// value. Two windows are equal when their coefficients are, wherever the slices live. It is not
/// `Eq` or `Hash`, because `f64` is neither.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::{CosineWindow, Window};
///
/// assert_eq!(CosineWindow::HANN.at(0.5), 1.0);
/// assert_eq!(CosineWindow::HANN.at(0.0), 0.0);
/// assert_eq!(CosineWindow::HANN, CosineWindow::new(&[0.5, 0.5]));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosineWindow {
    /// `a₀, a₁, …`, applied with alternating sign. Never empty, every term finite.
    terms: &'static [f64],
}

/// The coefficients of the product of Blackman-Harris with itself.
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
    /// Builds the window with the coefficients `terms`, `a₀, a₁, …`.
    ///
    /// `const`, so a bad constant fails the build.
    ///
    /// # Panics
    ///
    /// If `terms` is empty (a window with no terms is the zero function, which silences the signal
    /// instead of tapering it), or if a term is NaN or an infinity.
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

    /// The periodic Hann window, `[0.5, 0.5]`.
    pub const HANN: Self = Self::new(&[0.5, 0.5]);

    /// The periodic Hamming window, `[0.54, 0.46]`: the raised cosine on a pedestal, which lowers
    /// the first sidelobe and slows the roll-off of the far ones.
    pub const HAMMING: Self = Self::new(&[0.54, 0.46]);

    /// The periodic Blackman window, `[0.42, 0.5, 0.08]`: three terms, a wider main lobe and
    /// deeper sidelobes than the raised cosines. Its [`cola_overlap`](Window::cola_overlap) is 8.
    pub const BLACKMAN: Self = Self::new(&[0.42, 0.5, 0.08]);

    /// The periodic four-term Blackman-Harris window,
    /// `[0.35875, 0.48829, 0.14128, 0.01168]`, with lower sidelobes than Blackman. Its
    /// [`cola_overlap`](Window::cola_overlap) is 8.
    pub const BLACKMAN_HARRIS: Self = Self::new(&[0.35875, 0.48829, 0.14128, 0.01168]);

    /// The periodic Blackman-Harris window squared: seven terms, the product of
    /// [`BLACKMAN_HARRIS`](Self::BLACKMAN_HARRIS) with itself, with far sidelobes below those of
    /// the window it squares and a wider main lobe. A windowed-sinc low-pass pays that width as a
    /// wider transition band.
    ///
    /// The product of `aⱼ cos(jθ)` and `aₖ cos(kθ)` is `½ aⱼ aₖ [cos((j+k)θ) + cos((j−k)θ)]`; the
    /// terms collect these by harmonic, and the sign `(−1)ᵐ` of harmonic `m` is the product of its
    /// factors' signs.
    pub const BLACKMAN_HARRIS_SQUARED: Self = Self::new(&SQUARED_BLACKMAN_HARRIS);

    /// The periodic minimum four-term Nuttall window, `[0.3635819, 0.4891775, 0.1365995,
    /// 0.0106411]` (A. H. Nuttall, "Some windows with very good sidelobe behavior", IEEE
    /// Transactions on Acoustics, Speech, and Signal Processing 29(1), 1981, pp. 84-91; the
    /// coefficients as scipy gives them, who call this variation "Nuttall4c" after G. Heinzel et al.,
    /// 2002). The four-term window of the lowest sidelobes: the highest is 98 dB under the main lobe's
    /// peak, where [`BLACKMAN_HARRIS`](Self::BLACKMAN_HARRIS) has 92 dB, and the main lobe is as
    /// wide, eight bins from null to null. Its [`cola_overlap`](Window::cola_overlap) is 8.
    pub const NUTTALL: Self = Self::new(&[0.363_581_9, 0.489_177_5, 0.136_599_5, 0.010_641_1]);

    /// The periodic five-term flat-top window, `[0.21557895, 0.41663158, 0.277263158, 0.083578947,
    /// 0.006947368]` (G. D'Antona and A. Ferrero, *Digital Signal Processing for Measurement
    /// Systems*, Springer, 2006, p. 70; the coefficients as scipy gives them): the five terms are
    /// chosen to make the main lobe flat, so the level of a sinusoid reads to within 0.01 dB wherever
    /// it falls between two bins, a scalloping loss that Hann has 1.4 dB of. The price is a main lobe
    /// ten bins wide from null to null (3.8 bins at -3 dB) and weights that dip below 0 (to -0.07)
    /// beside the ends, so it suits a measurement of amplitude and not a window to overlap-add. The weight is 1 at the middle and
    /// about `-4.2e-4` at the ends, and the [`coherent_gain`](Window::coherent_gain) is 0.2156.
    /// Its [`cola_overlap`](Window::cola_overlap), the rule's, is 16.
    pub const FLAT_TOP: Self = Self::new(&[
        0.215_578_95,
        0.416_631_58,
        0.277_263_158,
        0.083_578_947,
        0.006_947_368,
    ]);

    /// The rectangular window, `[1.0]`: every weight is 1, for samples that are already windowed.
    /// Its [`cola_overlap`](Window::cola_overlap) is 1.
    pub const RECTANGULAR: Self = Self::new(&[1.0]);

    /// Returns the weight at `x`, where `x` runs over `[−0.5, 0.5]` and the peak is at `x = 0`.
    ///
    /// This is the window shifted by half a period, `Σₖ aₖ cos(2πkx)`, for a kernel that is
    /// symmetric about its centre: [`at`](Window::at) over `[0, 1)` would put the centre at
    /// `0.5` and round an offset from it. Hann and Blackman are zero at `x = ±0.5`. Outside
    /// `[−0.5, 0.5]` the window repeats with period 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::CosineWindow;
    ///
    /// assert_eq!(CosineWindow::HANN.centred(0.0), 1.0);
    /// assert!(CosineWindow::HANN.centred(0.5).abs() < 1e-15);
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

    /// Returns the number of cosine terms, the length of the coefficient list.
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
    fn of(window: &CosineWindow) -> Option<Self> {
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

/// A window saves by its name (`"Hann"`, `"FlatTop"`, …), one of the associated constants. The
/// coefficients are `&'static`, so a window built by [`new`](CosineWindow::new) from other terms
/// has no name and refuses to serialize with an error; it has no saved form to read back.
#[cfg(feature = "serde")]
impl serde::Serialize for CosineWindow {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        CosineName::of(self)
            .ok_or_else(|| {
                serde::ser::Error::custom("a cosine window with no name cannot be saved")
            })?
            .serialize(serializer)
    }
}

/// Reads a name and gives the window it names; an unknown name is an error.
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
    fn at(&self, t: f64) -> f64 {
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

    /// Returns `a₀`: every cosine term above the first integrates to zero over a period.
    #[inline]
    fn coherent_gain(&self) -> f64 {
        self.terms[0]
    }

    /// Returns the power of two at or above `2K − 1` for a window of `K` terms.
    ///
    /// Squaring a `K`-term window gives harmonics up to `2(K − 1)`. Overlap-adding at overlap `R`
    /// cancels every harmonic that is not a multiple of `R`, so the sum is flat exactly when
    /// `R > 2(K − 1)`, that is `R ≥ 2K − 1`. The result is rounded up to a power of two, as the
    /// default method's is, so it can be larger than that exact bound.
    ///
    /// | terms | `2K − 1` | overlap |
    /// |---|---|---|
    /// | 1 (rectangular) | 1 | 1 |
    /// | 2 (Hann, Hamming) | 3 | 4 |
    /// | 3 (Blackman) | 5 | 8 |
    /// | 4 (Blackman-Harris) | 7 | 8 |
    /// | 7 (Blackman-Harris squared) | 13 | 16 |
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// assert_eq!(CosineWindow::HANN.cola_overlap(), 4);
    /// assert_eq!(CosineWindow::BLACKMAN.cola_overlap(), 8);
    /// ```
    #[inline]
    fn cola_overlap(&self) -> usize {
        (2 * self.terms.len() - 1).next_power_of_two()
    }
}

#[cfg(test)]
pub(crate) mod tests;
