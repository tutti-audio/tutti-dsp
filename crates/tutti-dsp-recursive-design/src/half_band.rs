use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_units::{Db, Hz, Real, SampleRate, Unit};

use crate::StopbandAttenuation;
use crate::jacobi::{Modulus, complete_k, sn_cn_dn};

/// The most all-pass coefficients a [`PolyphaseHalfBand`] holds: those of the order-15 filter.
const MAX_COEFFICIENTS: usize = 7;

/// The order of a polyphase IIR half-band filter: odd, from 1 to 15. The filter has one pole at
/// the origin and `(order - 1) / 2` pairs on the imaginary axis, so it has `(order - 1) / 2`
/// all-pass coefficients. [`new`](Self::new) refuses what is not an order and never clamps.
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
    /// The number of all-pass coefficients: `(order - 1) / 2`.
    #[must_use]
    pub const fn coefficients(self) -> usize {
        (self.0 as usize - 1) / 2
    }
}

/// The width of the transition band of a half-band filter as a fraction of its sampling rate: the
/// gap from the passband edge to the stopband edge, `0 < width < 1/2`. The edges sit symmetrically
/// about a quarter of the rate (`fp + fs = fn / 2`), so the passband edge is `1/4 - width / 2` of
/// the rate and the stopband edge `1/4 + width / 2`. [`new`](Self::new) refuses what is not a
/// width and never clamps.
///
/// ```
/// use tutti_dsp_recursive_design::TransitionWidth;
///
/// // A 2 kHz transition at a 96 kHz rate.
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

/// Why a [`PolyphaseHalfBand`] could not be designed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum HalfBandError {
    /// The transition is narrower than can be placed at this order: the selectivity is above
    /// `max`, or a coefficient rounds to 1 in `f32`, where its all-pass would not be stable.
    #[error("the selectivity {selectivity} is too near 1 (the limit is {max})")]
    TooNarrow {
        /// The selectivity the width gives, `tan^2` of the passband edge.
        selectivity: f64,
        /// The largest the design takes.
        max: f64,
    },
    /// No order up to 15 reaches the stopband attenuation at this width.
    #[error("the best attenuation at this width is {best:?}, under the {wanted:?} asked for")]
    Unreachable {
        /// The attenuation of the order-15 filter.
        best: Db,
        /// The attenuation asked for.
        wanted: Db,
    },
}

/// Which of the two all-pass branches of a [`PolyphaseHalfBand`]: `A0` is applied to the even
/// samples, `A1` to the odd.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Branch {
    /// The branch of the even polyphase component.
    A0,
    /// The branch of the odd polyphase component, after one sample of delay.
    A1,
}

/// A polyphase IIR half-band low-pass filter: two all-pass branches whose sum is a low-pass with
/// the cutoff at a quarter of the sampling rate, `H(z) = (A0(z^2) + z^-1 A1(z^2)) / 2` with each
/// branch a cascade of first-order all-pass sections in `z^2`, `(a + z^-2) / (1 + a z^-2)`.
///
/// The filter is the elliptic half-band filter of odd order `n`: its poles are `0` and
/// `+/- j sqrt(a_i)` for the `(n - 1) / 2` coefficients `a_i` in `0..1`, taken in ascending order
/// and dealt to `A0` (`i` even) and `A1` (`i` odd) alternately (Göckler, "Most Efficient Digital
/// Filter Structures: The Potential of Halfband Filters in Digital Signal Processing", eqs. 16 and
/// 17). Such a filter is power complementary, `|H(w)|^2 + |H(pi - w)|^2 = 1`, with passband
/// deviation `delta_p` and stopband deviation `delta_s` related by `(1 - delta_p)^2 + delta_s^2 =
/// 1`, so that the transition width and the order fix the filter and with them its stopband
/// attenuation (eqs. 13 and 14 of the same text, which describes the design outline).
///
/// The coefficients come from the elliptic prototype. The bilinear image of the half-band
/// filter's edges `fp` and `fs = 1/2 - fp` is the analog edge pair `w` and `1/w` with
/// `w = tan(pi fp)`, a selectivity `k = w^2`; the condition on the deviations makes the
/// discrimination `k1 = e^2` for the ripple factor `e`, and the degree equation gives the `k1` of
/// the order. The analog poles `p` scaled by `sqrt(k)` then all lie on the unit circle, and the
/// bilinear map `z = (1 + p) / (1 - p)` puts them on the imaginary axis at `+/- j sqrt(a)`,
/// `a = |z|^2 = (1 - sigma) / (1 + sigma)` for `p = -sigma + j omega`. Jacobi functions are the
/// crate's own (`Elliptic` uses the same).
///
/// The filter has no exact latency: the group delay varies across the band and is
/// [`group_delay_at_dc`](Self::group_delay_at_dc) at DC; the phase is not linear.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{HalfBandOrder, PolyphaseHalfBand, TransitionWidth};
///
/// // Order 5 with a transition of 0.1 of the rate: two coefficients, one to each branch.
/// let filter = PolyphaseHalfBand::new(
///     HalfBandOrder::new(5).unwrap(),
///     TransitionWidth::new(0.1).unwrap(),
/// )
/// .unwrap();
/// assert_eq!(filter.branch(tutti_dsp_recursive_design::Branch::A0).count(), 1);
/// assert!(filter.stopband_attenuation().get() > 36.0);
/// ```
///
/// With the `serde` feature the filter saves as its order and transition width and is read back
/// through [`new`](Self::new): the coefficients are designed again, and a width too narrow for the
/// design is refused.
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
    /// [`HalfBandError::TooNarrow`] for a transition too narrow for the poles to be placed at
    /// this order inside the unit circle, in `f64` and `f32`.
    pub fn new(order: HalfBandOrder, width: TransitionWidth) -> Result<Self, HalfBandError> {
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

    /// Designs the filter of the lowest order whose stopband attenuation is at least
    /// `attenuation` for a transition of `width`.
    ///
    /// # Errors
    ///
    /// [`HalfBandError::Unreachable`] when the order-15 filter does not reach it, and
    /// [`HalfBandError::TooNarrow`] when the width is too narrow for the order tried.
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

    /// The order.
    #[must_use]
    pub const fn order(&self) -> HalfBandOrder {
        self.order
    }

    /// The transition width.
    #[must_use]
    pub const fn width(&self) -> TransitionWidth {
        self.width
    }

    /// The all-pass coefficients `a_i`, ascending, each in `0..1`: `(order - 1) / 2` of them.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients[..self.order.coefficients()]
    }

    /// The coefficients of one branch, ascending: `A0` has those at even positions of
    /// [`coefficients`](Self::coefficients), `A1` those at odd positions. A section with the
    /// coefficient `a` is `(a + z^-2) / (1 + a z^-2)`, which is `(a + z^-1) / (1 + a z^-1)` at the
    /// half rate the polyphase components run at.
    pub fn branch(&self, branch: Branch) -> impl ExactSizeIterator<Item = f64> + '_ {
        let skip = usize::from(branch == Branch::A1);
        self.coefficients().iter().copied().skip(skip).step_by(2)
    }

    /// The stopband attenuation: the gain over the stopband stays under `-attenuation` dB,
    /// `10 log10(1 + 1/e^2)` with `e^2 = k1` the discrimination of the order. It is the exact
    /// peak of the equiripple stopband.
    #[must_use]
    pub fn stopband_attenuation(&self) -> Db {
        Db::from_power(1.0 + 1.0 / self.discrimination)
    }

    /// The passband ripple: the gain over the passband stays above `-ripple` dB, `10 log10(1 +
    /// e^2)`. A half-band filter's ripple is tied to its attenuation by `(1 - delta_p)^2 +
    /// delta_s^2 = 1`, and far smaller.
    #[must_use]
    pub fn passband_ripple(&self) -> Db {
        Db::from_power(1.0 + self.discrimination)
    }

    /// The passband edge as a fraction of the sampling rate, `1/4 - width / 2`.
    #[must_use]
    pub fn passband_edge(&self) -> f64 {
        0.25 - 0.5 * self.width.get()
    }

    /// The stopband edge as a fraction of the sampling rate, `1/4 + width / 2`.
    #[must_use]
    pub fn stopband_edge(&self) -> f64 {
        0.25 + 0.5 * self.width.get()
    }

    /// The group delay at DC, in samples of the filter's rate: `(d0 + d1 + 1) / 2` for the DC
    /// delays `d0` and `d1` of the branches, `2 (1 - a) / (1 + a)` for each section. The delay
    /// varies with the frequency and is largest near the passband edge; this is the nominal
    /// figure.
    #[must_use]
    pub fn group_delay_at_dc(&self) -> f64 {
        let branch = |b: Branch| {
            self.branch(b)
                .map(|a| 2.0 * (1.0 - a) / (1.0 + a))
                .sum::<f64>()
        };
        0.5 * (branch(Branch::A0) + branch(Branch::A1) + 1.0)
    }

    /// The response of one branch, `A(e^{j 2 w})`, at `frequency` of a filter running at `rate`:
    /// a unit-magnitude value.
    #[must_use]
    pub fn branch_response(&self, branch: Branch, frequency: Hz, rate: SampleRate) -> Complex64 {
        let w = delay(frequency, rate, 2.0);
        self.branch(branch).fold(Complex64::new(1.0, 0.0), |h, a| {
            h * (Complex64::new(a, 0.0) + w) / (Complex64::new(1.0, 0.0) + w * a)
        })
    }

    /// The response of the filter, `(A0(z^2) + z^-1 A1(z^2)) / 2`, at `frequency` of a filter
    /// running at `rate`.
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
