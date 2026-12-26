use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, Normalized, Real, SampleRate};

use crate::analog::{Edge, Poles, Prototype, Prototypes, design, or_empty};
use crate::chebyshev::dc_gain;
use crate::jacobi::{Modulus, cd, complete_k, incomplete_k, sn_cn_dn};
use crate::tolerance::epsilon;
use crate::{FilterType, Order, PassbandRipple, Sos, StopbandAttenuation};
use tutti_dsp_section::prewarp;

/// The two figures of an elliptic filter: the ripple in the passed band and the attenuation of the
/// removed one.
///
/// The attenuation must be above the ripple, so that there is a slope between the bands.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{EllipticTolerances, PassbandRipple, StopbandAttenuation};
/// use tutti_units::Db;
///
/// let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
/// let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
/// let tolerances = EllipticTolerances::new(ripple, attenuation).unwrap();
/// assert_eq!(tolerances.ripple(), ripple);
/// assert_eq!(tolerances.attenuation(), attenuation);
/// let shallow = StopbandAttenuation::new(Db::new(0.5)).unwrap();
/// assert!(EllipticTolerances::new(ripple, shallow).is_err());
/// ```
///
/// With the `serde` feature they save as two fields, and reading refuses the same values.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "EllipticTolerancesForm", try_from = "EllipticTolerancesForm")
)]
pub struct EllipticTolerances {
    ripple: PassbandRipple,
    attenuation: StopbandAttenuation,
}

impl EllipticTolerances {
    /// Creates the tolerances.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Tolerances`] if the attenuation is not above the ripple.
    ///
    /// See [`EllipticTolerances`] for an example.
    pub fn new(
        ripple: PassbandRipple,
        attenuation: StopbandAttenuation,
    ) -> Result<Self, DesignError> {
        if attenuation.get().get() > ripple.get().get() {
            Ok(Self {
                ripple,
                attenuation,
            })
        } else {
            Err(DesignError::Tolerances {
                ripple: ripple.get(),
                attenuation: attenuation.get(),
            })
        }
    }

    /// Returns the ripple of the passed band.
    ///
    /// See [`EllipticTolerances`] for an example.
    #[must_use]
    pub const fn ripple(self) -> PassbandRipple {
        self.ripple
    }

    /// Returns the attenuation of the removed band.
    ///
    /// See [`EllipticTolerances`] for an example.
    #[must_use]
    pub const fn attenuation(self) -> StopbandAttenuation {
        self.attenuation
    }
}

/// What the poles of an elliptic filter of order `n` share: the functions of the imaginary part of
/// their argument, from `sn(j y, k1) = j / e_ripple`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EdgePoles {
    m: Modulus,
    n: usize,
    /// The complete integral `K(k)` of the selectivity.
    pub(crate) k: f64,
    s1: f64,
    c1: f64,
    d1: f64,
}

impl EdgePoles {
    /// The shared factors of the poles of the order-`n` filter of selectivity `m`, discrimination
    /// `k1` and ripple factor `e_ripple`.
    pub(crate) fn new(m: Modulus, k1: Modulus, e_ripple: f64, n: usize) -> Self {
        let k = complete_k(m);
        // The imaginary part of the pole argument, from sn(j y, k1) = j / e_ripple.
        let y = incomplete_k(<f64 as Real>::atan(1.0 / e_ripple), k1.complement()) * k
            / (n as f64 * complete_k(k1));
        // The functions of the imaginary argument are read in the complementary modulus.
        let (s1, c1, d1) = sn_cn_dn(y, m.complement());
        Self {
            m,
            n,
            k,
            s1,
            c1,
            d1,
        }
    }

    /// The real pole of an odd order: `-s1 / c1`.
    pub(crate) fn real(&self) -> f64 {
        -self.s1 / self.c1
    }

    /// The pole with positive imaginary part number `i`, `1..=n / 2`: `p = j sn(x + K - j y, k)`
    /// by the addition formula with the imaginary argument in `k'`.
    pub(crate) fn pole(&self, i: usize) -> Complex64 {
        let x = (2 * i - 1) as f64 / self.n as f64 * self.k;
        let (s, c, d) = sn_cn_dn(x + self.k, self.m);
        let (s1, c1) = (self.s1, self.c1);
        let denominator = c1 * c1 + self.m.k() * self.m.k() * s * s * s1 * s1;
        Complex64::new(c * d * s1 * c1, s * self.d1) / denominator
    }
}

/// The steepest cut for its order, with a ripple in both bands.
///
/// Choose it for a sharp slope from few sections, and where ripple does not matter. The `cutoff` is
/// the *edge of the passed band*. The removed band starts where
/// [`stopband_edge`](Self::stopband_edge) says.
///
/// # Examples
///
/// A steep low-pass, with half a decibel of ripple and 60 dB removed:
///
/// ```
/// use tutti_dsp_recursive_design::{
///     Elliptic, EllipticTolerances, FilterType, Order, PassbandRipple, StopbandAttenuation,
/// };
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let tolerances = EllipticTolerances::new(
///     PassbandRipple::new(Db::new(0.5)).unwrap(),
///     StopbandAttenuation::new(Db::new(60.0)).unwrap(),
/// )
/// .unwrap();
/// let filter = Elliptic::new(FilterType::LowPass, Order::new(5).unwrap(), tolerances).unwrap();
/// assert_eq!(filter.order(), Order::new(5).unwrap());
/// let rate = SampleRate::HZ_48000;
/// // Above 1 kHz comes the slope, and past it everything is 60 dB down.
/// assert!(filter.stopband_edge(Hz::new(1_000.0), rate).unwrap() > Hz::new(1_000.0));
/// assert_eq!(filter.design(Hz::new(1_000.0), rate).unwrap().len(), 3);
/// ```
///
/// # The response
///
/// The level at 0 Hz is full for an odd order and the ripple below for an even one. The zeros and
/// poles come from the Jacobi elliptic functions (Zavalishin, *The Art of VA Filter Design*,
/// section 9.13; Orfanidis, "Lecture Notes on Elliptic Filter Design").
///
/// With the `serde` feature the filter saves as its type, order and tolerances. Reading goes
/// through [`new`](Self::new), so a combination it refuses is refused.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "EllipticForm", try_from = "EllipticForm")
)]
pub struct Elliptic {
    filter_type: FilterType,
    order: Order,
    tolerances: EllipticTolerances,
    selectivity: Modulus,
    discrimination: Modulus,
}

impl Elliptic {
    /// The largest [`selectivity`](Self::selectivity) a design accepts, `1 - 1e-10`.
    ///
    /// Past it the two edges are too close for `f64` to place the poles.
    // A stopband edge within a part in 1e10 of the passband's puts the poles within 1e-10 of the
    // unit circle, where the design in `f64` is off by 1e-5 dB at the edges and, three decades
    // narrower, no longer inside the circle.
    pub const MAX_SELECTIVITY: f64 = 1.0 - 1e-10;

    /// Creates an elliptic filter of `order` within `tolerances`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Selectivity`] if the slope the order leaves is too narrow to place: a
    /// high order with a ripple close to the attenuation.
    ///
    /// See [`Elliptic`] for an example.
    pub fn new(
        filter_type: FilterType,
        order: Order,
        tolerances: EllipticTolerances,
    ) -> Result<Self, DesignError> {
        let e_ripple = epsilon(tolerances.ripple.get());
        let e_attenuation = epsilon(tolerances.attenuation.get());
        let discrimination = Modulus::new(e_ripple / e_attenuation);
        // K'(k) / K(k) = K'(k1) / (N K(k1)): the nome of k is the N-th root of the nome of k1.
        let ratio = complete_k(discrimination.complement()) / complete_k(discrimination);
        let q = <f64 as Real>::exp(-PI * ratio / f64::from(order.get()));
        let selectivity = Modulus::from_nome(q);
        // `k` is the modulus of a nome in `0..1`: it is placeable when it is a number under the
        // bound (a NaN is not).
        if selectivity.k() < Self::MAX_SELECTIVITY && selectivity.k() > 0.0 {
            Ok(Self {
                filter_type,
                order,
                tolerances,
                selectivity,
                discrimination,
            })
        } else {
            Err(DesignError::Selectivity {
                selectivity: selectivity.k(),
                max: Self::MAX_SELECTIVITY,
            })
        }
    }

    /// Returns whether it is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// Returns the order.
    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// Returns the ripple and the attenuation.
    #[must_use]
    pub const fn tolerances(&self) -> EllipticTolerances {
        self.tolerances
    }

    /// Returns how sharp the slope is: the ratio `k = w_passband / w_stopband`, between 0 and 1.
    ///
    /// The nearer to 1, the narrower the slope. It solves the degree equation
    /// `N = K(k) K'(k1) / (K'(k) K(k1))`, where `k1` is the ratio of the two ripple factors, `K`
    /// the complete elliptic integral of the first kind and `K'` that of the complementary modulus.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{
    ///     Elliptic, EllipticTolerances, FilterType, Order, PassbandRipple, StopbandAttenuation,
    /// };
    /// use tutti_units::Db;
    ///
    /// let tolerances = EllipticTolerances::new(
    ///     PassbandRipple::new(Db::new(0.5)).unwrap(),
    ///     StopbandAttenuation::new(Db::new(60.0)).unwrap(),
    /// )
    /// .unwrap();
    /// let at = |n| Elliptic::new(FilterType::LowPass, Order::new(n).unwrap(), tolerances).unwrap();
    /// // A higher order leaves a narrower slope.
    /// assert!(at(8).selectivity().get() > at(4).selectivity().get());
    /// ```
    #[must_use]
    pub fn selectivity(&self) -> Normalized {
        // `k` is under `MAX_SELECTIVITY` and above 0, so it is in `0..=1`.
        Normalized::clamped(self.selectivity.k())
    }

    /// Returns where the removed band starts, for a passed band ending at `cutoff`.
    ///
    /// It is above `cutoff` for a low-pass and below it for a high-pass.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`Elliptic`] for an example.
    pub fn stopband_edge(&self, cutoff: Hz, rate: SampleRate) -> Result<Hz, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let k = self.selectivity().get();
        let edge = match self.filter_type {
            FilterType::HighPass => g * k,
            _ => g / k,
        };
        Ok(Hz::new(<f64 as Real>::atan(edge) * rate.get() / PI))
    }

    /// Designs the filter with the edge of its passed band at `cutoff`, for signals at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`Elliptic`] for an example.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// Designs the filter, moving a `cutoff` out of range to the nearest usable one.
    ///
    /// A NaN gives the lower end of [`cutoff_range`](tutti_dsp_section::cutoff_range). Inside the
    /// range the result is bit for bit that of [`design`](Self::design).
    ///
    /// See [`Butterworth::design_clamped`](crate::Butterworth::design_clamped) for an example.
    #[must_use]
    pub fn design_clamped(&self, cutoff: Hz, rate: SampleRate) -> Sos {
        or_empty(self.design_at(Edge::Clamped, cutoff, rate), rate)
    }

    /// The cascade at the cutoff `edge` takes.
    fn design_at(&self, edge: Edge, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let (m, k1) = (self.selectivity, self.discrimination);
        let n = usize::from(self.order.get());
        let poles = EdgePoles::new(m, k1, epsilon(self.tolerances.ripple.get()), n);
        let dc = dc_gain(n, self.tolerances.ripple.get());
        design(
            self.filter_type,
            edge,
            cutoff,
            rate,
            Prototypes {
                order: self.order,
                repeats: 1,
                real: poles.real(),
            },
            |i| {
                let zero = 1.0 / (m.k() * cd((2 * i - 1) as f64 / n as f64 * poles.k, m));
                let pole = poles.pole(i);
                Prototype {
                    poles: Poles::Pair(pole),
                    zero: Some(zero),
                    dc,
                }
            },
        )
    }
}

/// The saved form of [`EllipticTolerances`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "EllipticTolerances")]
struct EllipticTolerancesForm {
    ripple: PassbandRipple,
    attenuation: StopbandAttenuation,
}

#[cfg(feature = "serde")]
impl From<EllipticTolerances> for EllipticTolerancesForm {
    fn from(tolerances: EllipticTolerances) -> Self {
        Self {
            ripple: tolerances.ripple,
            attenuation: tolerances.attenuation,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<EllipticTolerancesForm> for EllipticTolerances {
    type Error = DesignError;

    fn try_from(form: EllipticTolerancesForm) -> Result<Self, DesignError> {
        Self::new(form.ripple, form.attenuation)
    }
}

/// The saved form of [`Elliptic`]: the arguments of [`Elliptic::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Elliptic")]
struct EllipticForm {
    filter_type: FilterType,
    order: Order,
    tolerances: EllipticTolerances,
}

#[cfg(feature = "serde")]
impl From<Elliptic> for EllipticForm {
    fn from(filter: Elliptic) -> Self {
        Self {
            filter_type: filter.filter_type,
            order: filter.order,
            tolerances: filter.tolerances,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<EllipticForm> for Elliptic {
    type Error = DesignError;

    fn try_from(form: EllipticForm) -> Result<Self, DesignError> {
        Self::new(form.filter_type, form.order, form.tolerances)
    }
}

#[cfg(test)]
mod tests;
