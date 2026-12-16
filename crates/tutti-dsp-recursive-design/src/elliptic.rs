use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, Normalized, SampleRate};

use crate::analog::{Poles, Prototype, design};
use crate::chebyshev::dc_gain;
use crate::jacobi::{Modulus, cd, complete_k, incomplete_k, sn_cn_dn};
use crate::tolerance::epsilon;
use crate::{Order, PassbandRipple, Response, Sos, StopbandAttenuation};
use tutti_dsp_section::prewarp;

/// The two tolerances of an elliptic filter: a passband ripple and a stopband attenuation that is
/// above it, so a transition lies between the bands.
///
/// ```
/// use tutti_dsp_recursive_design::{EllipticTolerances, PassbandRipple, StopbandAttenuation};
/// use tutti_units::Db;
///
/// let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
/// let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
/// assert!(EllipticTolerances::new(ripple, attenuation).is_some());
/// // An attenuation under the ripple leaves no transition.
/// let shallow = StopbandAttenuation::new(Db::new(0.5)).unwrap();
/// assert!(EllipticTolerances::new(ripple, shallow).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticTolerances {
    ripple: PassbandRipple,
    attenuation: StopbandAttenuation,
}

impl EllipticTolerances {
    /// The tolerances `ripple` and `attenuation`; `None` when the attenuation is not above the
    /// ripple.
    #[must_use]
    pub fn new(ripple: PassbandRipple, attenuation: StopbandAttenuation) -> Option<Self> {
        (attenuation.get().get() > ripple.get().get()).then_some(Self {
            ripple,
            attenuation,
        })
    }

    /// The passband ripple.
    #[must_use]
    pub const fn ripple(self) -> PassbandRipple {
        self.ripple
    }

    /// The stopband attenuation, above the ripple.
    #[must_use]
    pub const fn attenuation(self) -> StopbandAttenuation {
        self.attenuation
    }
}

/// An elliptic (Cauer) filter, described without a sample rate: equiripple in the passband and in
/// the stopband, the steepest transition of any order-`N` filter with those ripples (Smith,
/// *Introduction to Digital Filters*, "Elliptic Filters"; Zavalishin, *The Art of VA Filter Design*,
/// "Elliptic filters"). The cutoff is the passband edge, where the gain is exactly `-ripple` dB; the
/// stopband edge follows from the order, the ripple and the attenuation (the degree equation,
/// [`selectivity`](Self::selectivity)), and from there on the gain stays under `-attenuation` dB.
///
/// DC is 0 dB for an odd order and `-ripple` dB for an even one. The zeros and poles are those of
/// Orfanidis, "Lecture Notes on Elliptic Filter Design", from the Jacobi functions of the
/// selectivity.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{
///     Elliptic, EllipticTolerances, Order, PassbandRipple, Response, StopbandAttenuation,
/// };
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let tolerances = EllipticTolerances::new(
///     PassbandRipple::new(Db::new(0.5)).unwrap(),
///     StopbandAttenuation::new(Db::new(60.0)).unwrap(),
/// )
/// .unwrap();
/// let filter = Elliptic::new(Response::LowPass, Order::new(5).unwrap(), tolerances).unwrap();
/// let rate = SampleRate::HZ_48000;
/// // The stopband begins above the 1 kHz passband edge.
/// assert!(filter.stopband_edge(Hz::new(1_000.0), rate).unwrap() > Hz::new(1_000.0));
/// assert_eq!(filter.design(Hz::new(1_000.0), rate).unwrap().len(), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elliptic {
    response: Response,
    order: Order,
    tolerances: EllipticTolerances,
    selectivity: Modulus,
    discrimination: Modulus,
}

impl Elliptic {
    /// The selectivity above which a transition is too narrow to place: `1 - 1e-10`. A stopband
    /// edge within a part in 1e10 of the passband's puts the poles within 1e-10 of the unit
    /// circle, where the design in `f64` is off by 1e-5 dB at the edges and, three decades narrower, no
    /// longer inside the circle.
    pub const MAX_SELECTIVITY: f64 = 1.0 - 1e-10;

    /// An elliptic filter of `order` within `tolerances`; `None` when the transition the order
    /// leaves between them is narrower than `f64` can place ([`selectivity`](Self::selectivity)
    /// above [`MAX_SELECTIVITY`](Self::MAX_SELECTIVITY): a high order with a ripple close to the
    /// attenuation).
    #[must_use]
    pub fn new(response: Response, order: Order, tolerances: EllipticTolerances) -> Option<Self> {
        let e_ripple = epsilon(tolerances.ripple.get());
        let e_attenuation = epsilon(tolerances.attenuation.get());
        let discrimination = Modulus::new(e_ripple / e_attenuation);
        // K'(k) / K(k) = K'(k1) / (N K(k1)): the nome of k is the N-th root of the nome of k1.
        let ratio = complete_k(discrimination.complement()) / complete_k(discrimination);
        let q = libm::exp(-PI * ratio / f64::from(order.get()));
        let selectivity = Modulus::from_nome(q);
        // `k` is the modulus of a nome in `0..1`: it is placeable when it is a number under the
        // bound (a NaN is not).
        (selectivity.k() < Self::MAX_SELECTIVITY && selectivity.k() > 0.0).then_some(Self {
            response,
            order,
            tolerances,
            selectivity,
            discrimination,
        })
    }

    /// The selectivity `k = w_passband / w_stopband` the order gives: `0 < k < 1`, nearer 1 the
    /// steeper the transition. The solution of the degree equation `N = K(k) K'(k1) / (K'(k)
    /// K(k1))` with the discrimination `k1 = e_ripple / e_attenuation` (`K` the complete elliptic
    /// integral of the first kind, `K'` that of the complementary modulus).
    #[must_use]
    pub fn selectivity(&self) -> Normalized {
        // `k` is under `MAX_SELECTIVITY` and above 0, so it is in `0..=1`.
        Normalized::clamped(self.selectivity.k())
    }

    /// The stopband edge of the design at the passband edge `cutoff`: the frequency from which the
    /// gain stays under `-attenuation` dB, above `cutoff` for a lowpass and below it for a
    /// highpass.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn stopband_edge(&self, cutoff: Hz, rate: SampleRate) -> Result<Hz, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let k = self.selectivity().get();
        let edge = match self.response {
            Response::HighPass => g * k,
            _ => g / k,
        };
        Ok(Hz::new(libm::atan(edge) * rate.get() / PI))
    }

    /// Designs the filter at the passband edge `cutoff` and `rate`: `ceil(order / 2)` sections, a
    /// first-order one first for an odd order, the poles nearest the unit circle last.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let (m, k1) = (self.selectivity, self.discrimination);
        let n = usize::from(self.order.get());
        let k = complete_k(m);
        // The imaginary part of the pole argument, from sn(j y, k1) = j / e_ripple.
        let k1c = k1.complement();
        let y = incomplete_k(libm::atan(1.0 / epsilon(self.tolerances.ripple.get())), k1c) * k
            / (n as f64 * complete_k(k1));
        // The functions of the imaginary argument are read in the complementary modulus.
        let (s1, c1, d1) = sn_cn_dn(y, m.complement());
        let dc = dc_gain(n, self.tolerances.ripple.get());
        design(self.response, cutoff, rate, self.order, 1, -s1 / c1, |i| {
            let x = (2 * i - 1) as f64 / n as f64 * k;
            let zero = 1.0 / (m.k() * cd(x, m));
            // p = j sn(x + K - j y, k), by the addition formula with the imaginary argument in k'.
            let (s, c, d) = sn_cn_dn(x + k, m);
            let denominator = c1 * c1 + m.k() * m.k() * s * s * s1 * s1;
            let pole = Complex64::new(c * d * s1 * c1, s * d1) / denominator;
            Prototype {
                poles: Poles::Pair(pole),
                zero: Some(zero),
                dc,
            }
        })
    }
}

#[cfg(test)]
mod tests;
