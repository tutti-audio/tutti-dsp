use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_units::{Db, Hz, Real, SampleRate, Unit};

use crate::StopbandAttenuation;
use crate::jacobi::{Modulus, complete_k, sn_cn_dn};

/// The most all-pass coefficients a [`PolyphaseHalfBand`] holds: those of the order-15 filter.
const MAX_COEFFICIENTS: usize = 7;

/// The order of a [`PolyphaseHalfBand`]: odd, from 1 to 15.
///
/// A higher order cuts deeper for the same transition. It has `(order - 1) / 2` coefficients, the
/// numbers the filter runs with.
///
/// # Examples
///
/// [`new`](Self::new) refuses what is not an order, and never clamps:
///
/// ```
/// use tutti_dsp_recursive_design::HalfBandOrder;
///
/// assert_eq!(HalfBandOrder::new(5).map(HalfBandOrder::get), Some(5));
/// assert_eq!(HalfBandOrder::new(4), None);
/// assert_eq!(HalfBandOrder::new(17), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(
    what = "an odd order from 1 to 15",
    valid = |raw| raw >= 1 && raw <= 15 && raw % 2 == 1
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HalfBandOrder(u8);

impl HalfBandOrder {
    /// Returns the number of coefficients: `(order - 1) / 2`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::HalfBandOrder;
    ///
    /// assert_eq!(HalfBandOrder::new(5).unwrap().coefficients(), 2);
    /// ```
    #[must_use]
    pub const fn coefficients(self) -> usize {
        (self.0 as usize - 1) / 2
    }
}

/// How wide the slope of a half-band filter is, as a fraction of the sample rate: above 0 and below
/// 1/2.
///
/// It runs from the end of the passed band to the start of the removed one. The two sit either side
/// of a quarter of the rate, at `1/4 - width / 2` and `1/4 + width / 2`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::TransitionWidth;
///
/// // A 2 kHz slope at a 96 kHz rate.
/// assert!(TransitionWidth::new(2_000.0 / 96_000.0).is_some());
/// assert!(TransitionWidth::new(0.0).is_none());
/// assert!(TransitionWidth::new(0.5).is_none());
/// assert!(TransitionWidth::new(f64::NAN).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a width above 0 and under 1/2 of the sampling rate",
    valid = |raw| raw > 0.0 && raw < 0.5
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct TransitionWidth(f64);

/// The error returned when a [`PolyphaseHalfBand`] cannot be designed, or an
/// [`IirOversampling`](crate::IirOversampling) planned.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum HalfBandError {
    /// The transition is too narrow to place at this order.
    ///
    /// The selectivity is above `max`, or a coefficient rounds to 1 in `f32`, where it would not be
    /// stable.
    #[error("the selectivity {selectivity} is too near 1 (the limit is {max})")]
    TooNarrow {
        /// The selectivity the width gives, `tan²` of the edge of the passed band.
        selectivity: f64,
        /// The largest the design takes.
        max: f64,
    },
    /// No order up to 15 reaches the attenuation at this width.
    #[error("the best attenuation at this width is {best:?}, under the {wanted:?} asked for")]
    Unreachable {
        /// The attenuation of the order-15 filter.
        best: Db,
        /// The attenuation asked for.
        wanted: Db,
    },
    /// The rate times the oversampling factor is not a sample rate.
    #[error("the oversampled rate is not a sample rate")]
    RateOverflow,
}

/// One of the two chains of all-pass filters in a [`PolyphaseHalfBand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Branch {
    /// The one applied to the even samples.
    A0,
    /// The one applied to the odd samples, after one sample of delay.
    A1,
}

/// A cheap, steep low-pass at a quarter of the sample rate, for halving or doubling the rate.
///
/// It splits into two chains of *all-pass* filters, which change timing but not level, and adds
/// them. Each chain runs at half the rate. So it needs far fewer multiplications than a
/// linear-phase filter, but it bends the phase: it delays some frequencies more than others.
///
/// [`IirOversampling`](crate::IirOversampling) runs stages of these.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{Branch, HalfBandOrder, PolyphaseHalfBand, TransitionWidth};
///
/// // Order 5 with a transition of 0.1 of the rate: one coefficient in each chain.
/// let filter =
///     PolyphaseHalfBand::new(HalfBandOrder::new(5).unwrap(), TransitionWidth::new(0.1).unwrap())
///         .unwrap();
/// assert_eq!(filter.branch(Branch::A0).count(), 1);
/// assert!(filter.stopband_attenuation().get() > 36.0);
/// ```
///
/// # Structure
///
/// `H(z) = (A0(z²) + z⁻¹ A1(z²)) / 2`, each chain a cascade of sections `(a + z⁻²) / (1 + a z⁻²)`.
///
/// It is the elliptic half-band filter of odd order `n`. Its poles are `0` and `±j√aᵢ` for the
/// `(n − 1) / 2` coefficients `aᵢ` between 0 and 1, dealt in ascending order to `A0` and `A1` in
/// turn.
///
/// It is *power complementary*: `|H(w)|² + |H(π − w)|² = 1`. So the ripple of the passed band `δp`
/// and of the removed band `δs` are tied by `(1 − δp)² + δs² = 1`, and the width and order fix the
/// filter.
///
/// See Göckler, "Most Efficient Digital Filter Structures: The Potential of Halfband Filters in
/// Digital Signal Processing", equations 13 to 17.
///
/// # Serde
///
/// With the `serde` feature it saves as its order and width. Reading designs it again, and refuses
/// a width too narrow.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "PolyphaseHalfBandForm", try_from = "PolyphaseHalfBandForm")
)]
pub struct PolyphaseHalfBand {
    order: HalfBandOrder,
    width: TransitionWidth,
    coefficients: [f64; MAX_COEFFICIENTS],
    /// The discrimination `k1 = e^2` of the filter.
    discrimination: f64,
}

impl PolyphaseHalfBand {
    /// Designs the filter of `order` with a transition of `width`.
    ///
    /// # Errors
    ///
    /// Returns [`HalfBandError::TooNarrow`] if the width is too narrow for the poles to be placed
    /// at this order, in `f64` and `f32`.
    ///
    /// See [`PolyphaseHalfBand`] for an example.
    pub fn new(order: HalfBandOrder, width: TransitionWidth) -> Result<Self, HalfBandError> {
        // The coefficients come from the elliptic prototype. The bilinear image of the half-band
        // filter's edges `fp` and `fs = 1/2 - fp` is the analog edge pair `w` and `1/w` with
        // `w = tan(pi fp)`, a selectivity `k = w^2`; the condition on the deviations makes the
        // discrimination `k1 = e^2` for the ripple factor `e`, and the degree equation gives the
        // `k1` of the order. The analog poles `p` scaled by `sqrt(k)` then all lie on the unit
        // circle, and the bilinear map `z = (1 + p) / (1 - p)` puts them on the imaginary axis at
        // `+/- j sqrt(a)`, `a = |z|^2 = (1 - sigma) / (1 + sigma)` for `p = -sigma + j omega`.
        let n = usize::from(order.get());
        let passband = PI * (0.25 - 0.5 * width.get());
        let edge = <f64 as Real>::tan(passband);
        let selectivity = edge * edge;
        // The same bound `Elliptic` holds its selectivity to: past it the poles are within
        // rounding of the unit circle.
        let max = crate::Elliptic::MAX_SELECTIVITY;
        if selectivity.is_nan() || selectivity >= max {
            return Err(HalfBandError::TooNarrow { selectivity, max });
        }
        let m = Modulus::new(selectivity);
        // The nome of `k1` is the n-th power of the nome of `k`.
        let q1 = <f64 as Real>::exp(-PI * n as f64 * complete_k(m.complement()) / complete_k(m));
        let k1 = Modulus::from_nome(q1);
        let k = m.k();
        let quarter = complete_k(m);
        let mut coefficients = [0.0; MAX_COEFFICIENTS];
        let count = n / 2;
        for (i, slot) in coefficients.iter_mut().take(count).enumerate() {
            // The pole at `x = (2i + 1) K / n`, in the closed form the half-band condition
            // gives it: `e^2 = k1` puts the prototype's `y` at `K'/2`, where `sn`, `cn` and
            // `dn` of the complement are `1/sqrt(1 + k)`, `sqrt(k/(1 + k))` and `sqrt(k)`.
            // The scaled pole is then `(cn dn + j (1 + k) sn) / (1 + k sn^2)` at `x + K`, on
            // the unit circle, and `a` is a square with no difference of near values in it.
            // Going through the ripple factor loses it: `atan(1/e)` rounds to `pi/2` for the
            // tiny `e` of a wide transition.
            let x = (2 * i + 1) as f64 / n as f64 * quarter;
            let (sn, cn, dn) = sn_cn_dn(x + quarter, m);
            let root = sn * (1.0 + k) / (1.0 + k * sn * sn + cn.abs() * dn);
            *slot = root * root;
        }
        coefficients[..count].sort_unstable_by(f64::total_cmp);
        // Past rounding an all-pass is not stable, in `f64` or the `f32` it may run in.
        let inside = |a: &f64| *a > 0.0 && (*a as f32) < 1.0;
        if !coefficients[..count].iter().all(inside) {
            return Err(HalfBandError::TooNarrow { selectivity, max });
        }
        Ok(Self {
            order,
            width,
            coefficients,
            discrimination: k1.k(),
        })
    }

    /// Designs the lowest-order filter that takes at least `attenuation` off the removed band.
    ///
    /// # Errors
    ///
    /// Returns [`HalfBandError::Unreachable`] if order 15 is not enough, and
    /// [`HalfBandError::TooNarrow`] if the width is too narrow for the order tried.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{PolyphaseHalfBand, StopbandAttenuation, TransitionWidth};
    /// use tutti_units::Db;
    ///
    /// let filter = PolyphaseHalfBand::for_attenuation(
    ///     StopbandAttenuation::new(Db::new(80.0)).unwrap(),
    ///     TransitionWidth::new(0.1).unwrap(),
    /// )
    /// .unwrap();
    /// assert!(filter.stopband_attenuation().get() >= 80.0);
    /// ```
    pub fn for_attenuation(
        attenuation: StopbandAttenuation,
        width: TransitionWidth,
    ) -> Result<Self, HalfBandError> {
        let wanted = attenuation.get();
        let mut best = Db::new(0.0);
        for n in (1..=15u8).step_by(2) {
            let Some(order) = HalfBandOrder::new(n) else {
                continue;
            };
            let filter = Self::new(order, width)?;
            best = filter.stopband_attenuation();
            if best.get() >= wanted.get() {
                return Ok(filter);
            }
        }
        Err(HalfBandError::Unreachable { best, wanted })
    }

    /// Returns the order.
    #[must_use]
    pub const fn order(&self) -> HalfBandOrder {
        self.order
    }

    /// Returns the transition width.
    #[must_use]
    pub const fn width(&self) -> TransitionWidth {
        self.width
    }

    /// Returns the all-pass coefficients, ascending, each between 0 and 1.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients[..self.order.coefficients()]
    }

    /// Returns the coefficients of one chain, ascending.
    ///
    /// `A0` has those at even positions of [`coefficients`](Self::coefficients) and `A1` those at
    /// odd ones. A section of coefficient `a` is `(a + z⁻¹) / (1 + a z⁻¹)` at the half rate the
    /// chain runs at.
    ///
    /// See [`PolyphaseHalfBand`] for an example.
    pub fn branch(&self, branch: Branch) -> impl ExactSizeIterator<Item = f64> + '_ {
        let skip = usize::from(branch == Branch::A1);
        self.coefficients().iter().copied().skip(skip).step_by(2)
    }

    /// Returns how far down the removed band stays, in decibels. It is the exact peak of the ripple
    /// there.
    #[must_use]
    pub fn stopband_attenuation(&self) -> Db {
        Db::from_power(1.0 + 1.0 / self.discrimination)
    }

    /// Returns the ripple of the passed band: the level stays above this many decibels below full.
    ///
    /// It is far smaller than the attenuation.
    #[must_use]
    pub fn passband_ripple(&self) -> Db {
        Db::from_power(1.0 + self.discrimination)
    }

    /// Returns where the passed band ends, as a fraction of the sample rate: `1/4 - width / 2`.
    #[must_use]
    pub fn passband_edge(&self) -> f64 {
        0.25 - 0.5 * self.width.get()
    }

    /// Returns where the removed band starts, as a fraction of the sample rate: `1/4 + width / 2`.
    #[must_use]
    pub fn stopband_edge(&self) -> f64 {
        0.25 + 0.5 * self.width.get()
    }

    /// Returns the delay at 0 Hz, in samples.
    ///
    /// The delay varies with frequency and is largest near the edge of the passed band, so this is
    /// only the nominal figure.
    #[must_use]
    pub fn group_delay_at_dc(&self) -> f64 {
        let branch = |b: Branch| {
            self.branch(b)
                .map(|a| 2.0 * (1.0 - a) / (1.0 + a))
                .sum::<f64>()
        };
        0.5 * (branch(Branch::A0) + branch(Branch::A1) + 1.0)
    }

    /// Returns the response of one chain at `frequency`, for a filter running at `rate`.
    ///
    /// It has a level of 1 at every frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Branch, HalfBandOrder, PolyphaseHalfBand, TransitionWidth};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let filter =
    ///     PolyphaseHalfBand::new(HalfBandOrder::new(5).unwrap(), TransitionWidth::new(0.1).unwrap())
    ///         .unwrap();
    /// let all_pass = filter.branch_response(Branch::A0, Hz::new(5_000.0), SampleRate::HZ_48000);
    /// assert!((all_pass.norm() - 1.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn branch_response(&self, branch: Branch, frequency: Hz, rate: SampleRate) -> Complex64 {
        let w = delay(frequency, rate, 2.0);
        self.branch(branch).fold(Complex64::new(1.0, 0.0), |h, a| {
            h * (Complex64::new(a, 0.0) + w) / (Complex64::new(1.0, 0.0) + w * a)
        })
    }

    /// Returns the response of the whole filter at `frequency`, for a filter running at `rate`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{HalfBandOrder, PolyphaseHalfBand, TransitionWidth};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let filter =
    ///     PolyphaseHalfBand::new(HalfBandOrder::new(5).unwrap(), TransitionWidth::new(0.1).unwrap())
    ///         .unwrap();
    /// // At a quarter of the rate the level is half power.
    /// let middle = filter.response(Hz::new(12_000.0), SampleRate::HZ_48000);
    /// assert!((middle.norm_sqr() - 0.5).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let z1 = delay(frequency, rate, 1.0);
        (self.branch_response(Branch::A0, frequency, rate)
            + z1 * self.branch_response(Branch::A1, frequency, rate))
            * 0.5
    }
}

/// `e^{-j 2 pi f k / fs}`.
fn delay(frequency: Hz, rate: SampleRate, k: f64) -> Complex64 {
    let angle = -2.0 * PI * k * frequency.get() / rate.get();
    Complex64::new(<f64 as Real>::cos(angle), <f64 as Real>::sin(angle))
}

/// The saved form of [`PolyphaseHalfBand`]: the arguments of [`PolyphaseHalfBand::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "PolyphaseHalfBand")]
struct PolyphaseHalfBandForm {
    order: HalfBandOrder,
    width: TransitionWidth,
}

#[cfg(feature = "serde")]
impl From<PolyphaseHalfBand> for PolyphaseHalfBandForm {
    fn from(filter: PolyphaseHalfBand) -> Self {
        Self {
            order: filter.order,
            width: filter.width,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<PolyphaseHalfBandForm> for PolyphaseHalfBand {
    type Error = HalfBandError;

    fn try_from(form: PolyphaseHalfBandForm) -> Result<Self, HalfBandError> {
        Self::new(form.order, form.width)
    }
}

#[cfg(test)]
mod tests;
