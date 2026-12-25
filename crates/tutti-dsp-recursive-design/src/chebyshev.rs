use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Db, Hz, Real, SampleRate};

use crate::analog::{Edge, Poles, Prototype, Prototypes, design, or_empty};
use crate::tolerance::epsilon;
use crate::{FilterType, Order, PassbandRipple, Sos, StopbandAttenuation};

/// A Chebyshev type I filter, described without a sample rate: equiripple in the passband,
/// monotone in the stopband, `|H|^2 = 1 / (1 + e^2 T_N(w / wc)^2)` for the Chebyshev polynomial
/// `T_N` of the order `N` and `e^2 = 10^(ripple / 10) - 1`, with the cutoff the passband edge,
/// where the gain is exactly `-ripple` dB (after Zavalishin, *The Art of VA Filter Design*,
/// section 9.7, "Chebyshev type I filters").
///
/// The passband holds `N` extrema alternating between 0 dB and `-ripple` dB; DC is 0 dB for an odd
/// order and `-ripple` dB for an even one. The poles are `-sinh(a) sin(t) + j cosh(a) cos(t)` for
/// `a = asinh(1 / e) / N` and `t = (2k - 1) pi / 2N`, with no finite zeros.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{ChebyshevI, Order, PassbandRipple, FilterType};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
/// let filter = ChebyshevI::new(FilterType::LowPass, Order::new(5).unwrap(), ripple)
///     .design(Hz::new(1_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(filter.len(), 3);
/// assert!(filter.is_stable());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChebyshevI {
    filter_type: FilterType,
    order: Order,
    ripple: PassbandRipple,
}

impl ChebyshevI {
    /// A Chebyshev I filter of `order` with `ripple` in its passband.
    #[must_use]
    pub const fn new(filter_type: FilterType, order: Order, ripple: PassbandRipple) -> Self {
        Self {
            filter_type,
            order,
            ripple,
        }
    }

    /// Whether the filter is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// The order.
    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// The ripple of the passband.
    #[must_use]
    pub const fn ripple(&self) -> PassbandRipple {
        self.ripple
    }

    /// Designs the filter at the passband edge `cutoff` and `rate`: `ceil(order / 2)` sections, a
    /// first-order one first for an odd order, the poles nearest the unit circle last.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// As [`design`](Self::design) with `cutoff` moved into [`cutoff_range`](tutti_dsp_section::cutoff_range)
    /// (a NaN gives the lower edge), so no cutoff is refused. Inside the range it is the cascade
    /// `design` returns, bit for bit.
    #[must_use]
    pub fn design_clamped(&self, cutoff: Hz, rate: SampleRate) -> Sos {
        or_empty(self.design_at(Edge::Clamped, cutoff, rate), rate)
    }

    /// The cascade at the cutoff `edge` takes.
    fn design_at(&self, edge: Edge, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let n = usize::from(self.order.get());
        let a = libm::asinh(1.0 / epsilon(self.ripple.get())) / n as f64;
        let dc = dc_gain(n, self.ripple.get());
        design(
            self.filter_type,
            edge,
            cutoff,
            rate,
            Prototypes {
                order: self.order,
                repeats: 1,
                real: -Real::sinh(a),
            },
            |k| Prototype {
                poles: Poles::Pair(type_one_pole(a, k, n).1),
                zero: None,
                dc,
            },
        )
    }
}

/// A Chebyshev type II (inverse Chebyshev) filter, described without a sample rate: monotone in
/// the passband, equiripple in the stopband, `|H|^2 = 1 / (1 + 1 / (e^2 T_N(wc / w)^2))` for the
/// order `N` and `e^2 = 1 / (10^(attenuation / 10) - 1)`, with the cutoff the stopband edge,
/// where the gain is exactly `-attenuation` dB (after Zavalishin, section 9.8, "Chebyshev type II
/// filters").
///
/// The zeros are on the imaginary axis at `wc / cos((2k - 1) pi / 2N)`, the secants mapped through
/// the prewarp; DC is 0 dB, and the stopband peaks between the zeros are all `-attenuation` dB.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{ChebyshevII, Order, FilterType, StopbandAttenuation};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
/// let filter = ChebyshevII::new(FilterType::HighPass, Order::new(6).unwrap(), attenuation)
///     .design(Hz::new(500.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(filter.len(), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChebyshevII {
    filter_type: FilterType,
    order: Order,
    attenuation: StopbandAttenuation,
}

impl ChebyshevII {
    /// A Chebyshev II filter of `order` whose stopband stays `attenuation` down.
    #[must_use]
    pub const fn new(
        filter_type: FilterType,
        order: Order,
        attenuation: StopbandAttenuation,
    ) -> Self {
        Self {
            filter_type,
            order,
            attenuation,
        }
    }

    /// Whether the filter is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// The order.
    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// How far down the stopband stays.
    #[must_use]
    pub const fn attenuation(&self) -> StopbandAttenuation {
        self.attenuation
    }

    /// Designs the filter at the stopband edge `cutoff` and `rate`: `ceil(order / 2)` sections, a
    /// first-order one first for an odd order, the poles nearest the unit circle last.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// As [`design`](Self::design) with `cutoff` moved into [`cutoff_range`](tutti_dsp_section::cutoff_range)
    /// (a NaN gives the lower edge), so no cutoff is refused. Inside the range it is the cascade
    /// `design` returns, bit for bit.
    #[must_use]
    pub fn design_clamped(&self, cutoff: Hz, rate: SampleRate) -> Sos {
        or_empty(self.design_at(Edge::Clamped, cutoff, rate), rate)
    }

    /// The cascade at the cutoff `edge` takes.
    fn design_at(&self, edge: Edge, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        // The inverse of the type I poles with e = sqrt(10^(A/10) - 1) in place of 1 / e.
        let n = usize::from(self.order.get());
        let a = libm::asinh(epsilon(self.attenuation.get())) / n as f64;
        let real = -1.0 / Real::sinh(a);
        design(
            self.filter_type,
            edge,
            cutoff,
            rate,
            Prototypes {
                order: self.order,
                repeats: 1,
                real,
            },
            |k| {
                let (theta, type_one) = type_one_pole(a, k, n);
                Prototype {
                    poles: Poles::Pair(Complex64::new(1.0, 0.0) / type_one),
                    zero: Some(1.0 / <f64 as Real>::cos(theta)),
                    dc: 1.0,
                }
            },
        )
    }
}

/// The `k`-th type I pole of order `n` for `a = asinh(1 / e) / n`, with the angle `theta` of its
/// Chebyshev root `(2k - 1) pi / 2N`.
fn type_one_pole(a: f64, k: usize, n: usize) -> (f64, Complex64) {
    let theta = PI * (2 * k - 1) as f64 / (2 * n) as f64;
    let pole = Complex64::new(
        -Real::sinh(a) * <f64 as Real>::sin(theta),
        Real::cosh(a) * <f64 as Real>::cos(theta),
    );
    (theta, pole)
}

/// The DC gain each of the `ceil(n / 2)` stages of an order-`n` prototype of ripple `ripple` takes:
/// the whole filter's gain, 1 for an odd order and `-ripple` dB for an even one, split evenly over
/// its pairs.
pub(crate) fn dc_gain(n: usize, ripple: Db) -> f64 {
    if n % 2 == 1 {
        1.0
    } else {
        <f64 as Real>::powf(Db::new(-ripple.get()).to_amplitude().get(), 2.0 / n as f64)
    }
}

#[cfg(test)]
mod tests;
