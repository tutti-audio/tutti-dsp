use crate::Window;
use tutti_units::{Db, Real, Unit};

/// The most terms [`bessel_i0`] sums. The series of the largest shape, [`KaiserBeta::MAX`],
/// converges in under half of this.
const I0_MAX_TERMS: usize = 1024;

/// The zeroth-order modified Bessel function of the first kind, `I₀(x) = Σₖ ((x/2)ᵏ / k!)²`, and
/// the number of terms summed. The sum stops when a term falls below `f64` precision.
fn bessel_i0_terms(x: f64) -> (f64, usize) {
    let quarter = x * x / 4.0;
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 1..=I0_MAX_TERMS {
        term *= quarter / (k as f64 * k as f64);
        sum += term;
        if term <= sum * f64::EPSILON * 1e-2 {
            return (sum, k);
        }
    }
    (sum, I0_MAX_TERMS)
}

/// `I₀(x)`.
fn bessel_i0(x: f64) -> f64 {
    bessel_i0_terms(x).0
}

/// The shape parameter `β` of a Kaiser window: finite, from 0 to 700.
///
/// [`new`](Self::new) refuses anything else and never clamps. The upper end keeps `I₀(β)`, which
/// grows like `e^β`, below the largest `f64`: a window of `β` = 700 has a weight of about `1e-304`
/// at its ends. [`kaiser_beta`] gives the `β` for a stopband attenuation.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::KaiserBeta;
///
/// assert_eq!(KaiserBeta::new(5.0).unwrap().get(), 5.0);
/// assert_eq!(KaiserBeta::new(-1.0), None);
/// assert_eq!(KaiserBeta::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(min = 0.0, max = 700.0))]
pub struct KaiserBeta(f64);

/// The Kaiser window of shape `β` (after J. F. Kaiser, 1974):
/// `w(t) = I₀(β √(1 − (2t − 1)²)) / I₀(β)` for `t` in `[0, 1]`, where `I₀` is the zeroth-order
/// modified Bessel function of the first kind.
///
/// The peak is 1 at the middle and `1 / I₀(β)` at the ends. `β = 0` gives the rectangular window,
/// and a larger `β` lowers the sidelobes and widens the main lobe. Choose `β` for a stopband
/// attenuation with [`kaiser_beta`], the design formula. The shape `β` is a [`KaiserBeta`].
///
/// The window is symmetric. As a [`Window`] its [`value_at`](Window::value_at) is that curve over `[0, 1)`;
/// [`centred`](Self::centred) is the same curve over `[−0.5, 0.5]`, which a filter design takes.
/// The default [`coherent_gain`](Window::coherent_gain) and [`cola_overlap`](Window::cola_overlap)
/// apply: a Kaiser window of `β > 0` is not constant-overlap-add at any power of two up to 16, so
/// its overlap is the default's 16, which does not mean that 16 is flat.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::{KaiserBeta, KaiserWindow, Window};
///
/// let rectangular = KaiserWindow::new(KaiserBeta::new(0.0).unwrap());
/// assert_eq!(rectangular.value_at(0.25), 1.0);
/// assert_eq!(rectangular.cola_overlap(), 1);
///
/// let kaiser = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
/// assert_eq!(kaiser.value_at(0.5), 1.0);
/// assert_eq!(kaiser.value_at(0.5), kaiser.centred(0.0));
/// ```
///
/// # Real-time
///
/// [`value_at`](Window::value_at) and [`centred`](Self::centred) do not allocate and sum at most 1024 terms of
/// a series. The default methods that sample the window allocate, as the trait says.
///
/// # Serde
///
/// With the `serde` feature it saves as its `beta` alone; the normalisation `I₀(β)` is not saved
/// and is computed on read, so a saved window cannot disagree with its shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaiserWindow {
    beta: KaiserBeta,
    /// `I₀(beta)`.
    norm: f64,
}

impl KaiserWindow {
    /// Builds the window of shape `beta`.
    #[must_use]
    pub fn new(beta: KaiserBeta) -> Self {
        Self {
            beta,
            norm: bessel_i0(beta.get()),
        }
    }

    /// Returns the shape the window was built with.
    #[must_use]
    pub fn beta(&self) -> KaiserBeta {
        self.beta
    }

    /// Returns the weight at `x`, where `x` runs over `[−0.5, 0.5]` and the peak is at `x = 0`.
    ///
    /// The weight is 1 at `x = 0` and `1 / I₀(β)` at `x = ±0.5`. Outside `[−0.5, 0.5]` it stays at
    /// the end value. An `x` that is NaN gives a NaN weight.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{KaiserBeta, KaiserWindow};
    ///
    /// let kaiser = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
    /// assert_eq!(kaiser.centred(0.0), 1.0);
    /// assert_eq!(kaiser.centred(2.0), kaiser.centred(0.5));
    /// ```
    #[inline]
    #[must_use]
    pub fn centred(&self, x: f64) -> f64 {
        let r = 2.0 * x;
        // A NaN `r` fails the comparison and reaches the square root, which gives NaN.
        let root = if r.abs() >= 1.0 {
            0.0
        } else {
            <f64 as Real>::sqrt(1.0 - r * r)
        };
        bessel_i0(self.beta.get() * root) / self.norm
    }
}

impl Window for KaiserWindow {
    #[inline]
    fn value_at(&self, t: f64) -> f64 {
        self.centred(t - 0.5)
    }
}

/// The saved form of a [`KaiserWindow`]: its shape.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "KaiserWindow")]
struct KaiserWindowForm {
    beta: KaiserBeta,
}

#[cfg(feature = "serde")]
impl serde::Serialize for KaiserWindow {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        KaiserWindowForm { beta: self.beta }.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for KaiserWindow {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let KaiserWindowForm { beta } = KaiserWindowForm::deserialize(deserializer)?;
        Ok(Self::new(beta))
    }
}

/// Returns the Kaiser shape `β` for a stopband attenuation of `attenuation`, after Kaiser (1974):
/// `0.1102 (A − 8.7)` above 50 dB, `0.5842 (A − 21)^0.4 + 0.07886 (A − 21)` from 21 to 50 dB, and
/// 0 below 21 dB, where `A` is the attenuation in dB.
///
/// An attenuation so large that `β` passes [`KaiserBeta::MAX`] gives `KaiserBeta::MAX`, and a NaN
/// attenuation gives 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::kaiser_beta;
/// use tutti_units::Db;
///
/// // 0.1102 × (65 − 8.7) = 6.20426.
/// assert!((kaiser_beta(Db::new(65.0)).get() - 6.20426).abs() < 1e-12);
/// ```
#[must_use]
pub fn kaiser_beta(attenuation: Db) -> KaiserBeta {
    let a = attenuation.get();
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * <f64 as Real>::powf(a - 21.0, 0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    };
    KaiserBeta::clamped(beta)
}

#[cfg(test)]
mod tests;
