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

/// How strongly a Kaiser window fades its ends, written `β`: finite, from 0 to 700.
///
/// At 0 nothing fades. A larger `β` leaks less and blurs a tone more. [`kaiser_beta`] gives the `β`
/// for a chosen leakage in decibels.
///
/// # Examples
///
/// [`new`](Self::new) refuses a value outside the range and never clamps:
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

/// A window whose leakage you choose with one number.
///
/// Use it when you know how far down the leakage must be, as in filter design. Get the shape from
/// [`kaiser_beta`].
///
/// # Examples
///
/// A shape of 0 is no window at all, and a larger one fades toward the ends:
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
/// # The formula
///
/// `w(t) = I₀(β √(1 − (2t − 1)²)) / I₀(β)`, where `I₀` is the zeroth-order modified Bessel function
/// of the first kind (after J. F. Kaiser, 1974).
///
/// The peak is 1 in the middle and `1 / I₀(β)` at the ends. The window is symmetric.
///
/// # Overlap-add
///
/// A Kaiser window with `β > 0` does not add to a constant at any overlap up to 16. So
/// [`cola_overlap`](Window::cola_overlap) returns 16, which does not mean that 16 is flat.
///
/// # Real-time use
///
/// [`value_at`](Window::value_at) and [`centred`](Self::centred) do not allocate, and sum at most
/// 1024 terms of a series.
///
/// # Serde
///
/// With the `serde` feature the window saves as its `beta` alone, so a saved window cannot disagree
/// with its shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaiserWindow {
    beta: KaiserBeta,
    /// `I₀(beta)`.
    norm: f64,
}

impl KaiserWindow {
    /// Creates the window of shape `beta`.
    ///
    /// See [`KaiserWindow`] for an example.
    #[must_use]
    pub fn new(beta: KaiserBeta) -> Self {
        Self {
            beta,
            norm: bessel_i0(beta.get()),
        }
    }

    /// Returns the shape.
    #[must_use]
    pub fn beta(&self) -> KaiserBeta {
        self.beta
    }

    /// Returns the weight at `x`, counted from the middle of the window instead of its start.
    ///
    /// `x` runs over `[−0.5, 0.5]`, and a filter design takes the window this way. The weight is 1
    /// at 0 and `1 / I₀(β)` at `±0.5`, and stays there outside that range. A NaN `x` gives a NaN
    /// weight.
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

/// Returns the Kaiser shape for a leakage that stays `attenuation` decibels down.
///
/// In a filter, that is how quiet the removed frequencies are.
///
/// Below 21 dB the answer is 0, as it is for a NaN. An attenuation so large that the shape would
/// pass 700 gives [`KaiserBeta::MAX`].
///
/// # The formula
///
/// For an attenuation of `A` dB, after Kaiser (1974):
///
/// - above 50 dB, `0.1102 (A − 8.7)`;
/// - from 21 to 50 dB, `0.5842 (A − 21)^0.4 + 0.07886 (A − 21)`;
/// - below 21 dB, 0.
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
