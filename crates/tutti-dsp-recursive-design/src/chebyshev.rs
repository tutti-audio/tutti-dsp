use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Db, Hz, Real, SampleRate};

use crate::analog::{Edge, Poles, Prototype, Prototypes, design, or_empty};
use crate::tolerance::epsilon;
use crate::{FilterType, Order, PassbandRipple, Sos, StopbandAttenuation};

/// A steeper cut than Butterworth, paid for with a ripple in the passed band.
///
/// The `cutoff` of [`design`](Self::design) is the *edge of the passed band*. There the level is
/// exactly the ripple below full, and up to there it wavers between full and that.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{ChebyshevI, FilterType, Order, PassbandRipple};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
/// let filter = ChebyshevI::new(FilterType::LowPass, Order::new(5).unwrap(), ripple)
///     .design(Hz::new(1_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(filter.len(), 3);
/// assert!(filter.is_stable());
/// ```
///
/// # The response
///
/// `|H|² = 1 / (1 + e² T_N(w / wc)²)` with the Chebyshev polynomial `T_N` and
/// `e² = 10^(ripple / 10) − 1`. The passed band has `N` peaks and dips. The level at 0 Hz is full
/// for an odd order and the ripple below for an even one.
///
/// The poles are `−sinh(a) sin(t) + j cosh(a) cos(t)` for `a = asinh(1 / e) / N` and
/// `t = (2k − 1)π / 2N`. See Zavalishin, *The Art of VA Filter Design*, section 9.7.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChebyshevI {
    filter_type: FilterType,
    order: Order,
    ripple: PassbandRipple,
}

impl ChebyshevI {
    /// Creates a filter of `order` whose passed band ripples by `ripple`.
    ///
    /// See [`ChebyshevI`] for an example.
    #[must_use]
    pub const fn new(filter_type: FilterType, order: Order, ripple: PassbandRipple) -> Self {
        Self {
            filter_type,
            order,
            ripple,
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

    /// Returns the ripple of the passed band.
    #[must_use]
    pub const fn ripple(&self) -> PassbandRipple {
        self.ripple
    }

    /// Designs the filter with the edge of its passed band at `cutoff`, for signals at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`ChebyshevI`] for an example.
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

/// A steeper cut than Butterworth, paid for with a ripple in the removed band.
///
/// The passed band is smooth. The `cutoff` of [`design`](Self::design) is the *edge of the removed
/// band*: from there on, at least the attenuation is taken off.
///
/// # Examples
///
/// A high-pass that takes at least 60 dB off everything below 500 Hz:
///
/// ```
/// use tutti_dsp_recursive_design::{ChebyshevII, FilterType, Order, StopbandAttenuation};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
/// let filter = ChebyshevII::new(FilterType::HighPass, Order::new(6).unwrap(), attenuation)
///     .design(Hz::new(500.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(filter.len(), 3);
/// ```
///
/// # The response
///
/// `|H|² = 1 / (1 + 1 / (e² T_N(wc / w)²))` with `e² = 1 / (10^(attenuation / 10) − 1)`. The level
/// at 0 Hz is full (for a low-pass), and every peak in the removed band is exactly the attenuation
/// down.
///
/// The zeros are on the imaginary axis at `wc / cos((2k − 1)π / 2N)`, prewarped. See Zavalishin,
/// section 9.8.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChebyshevII {
    filter_type: FilterType,
    order: Order,
    attenuation: StopbandAttenuation,
}

impl ChebyshevII {
    /// Creates a filter of `order` whose removed band stays `attenuation` down.
    ///
    /// See [`ChebyshevII`] for an example.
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

    /// Returns how far down the removed band stays.
    #[must_use]
    pub const fn attenuation(&self) -> StopbandAttenuation {
        self.attenuation
    }

    /// Designs the filter with the edge of its removed band at `cutoff`, for signals at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`ChebyshevII`] for an example.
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
