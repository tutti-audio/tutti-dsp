use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, SampleRate};

use crate::analog::{Poles, Prototype, design};
use crate::{Order, Response, Sos};

/// A Butterworth filter, described without a sample rate: maximally flat in the passband,
/// `|H|^2 = 1 / (1 + (tan(w / 2) / g)^(2N))` for the order `N` and `g = tan(pi fc / fs)` (the analog
/// `1 / (1 + (Omega / Omega_c)^(2N))` at the prewarped frequency), `-3.0103 dB` at the cutoff and `20 N`
/// dB a decade (Smith, *Introduction to Digital Filters*, "Butterworth Lowpass Filter Design";
/// Zavalishin, *The Art of VA Filter Design*, "Butterworth filters").
///
/// The analog poles are `exp(j pi (2m + N + 1) / 2N)` on the unit circle, with no finite zeros;
/// [`design`](Self::design) takes them through the bilinear transform with prewarping at the
/// cutoff, and pairs them into sections.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{Butterworth, Order, Response};
/// use tutti_buffers::ChannelIndex;
/// use tutti_units::{Hz, SampleRate};
/// use num_complex::Complex64;
///
/// let rate = SampleRate::HZ_48000;
/// let filter = Butterworth::new(Response::LowPass, Order::new(4).unwrap())
///     .design(Hz::new(1_000.0), rate)
///     .unwrap();
/// // Half the power at the cutoff: -3.01 dB.
/// let mut gain = [Complex64::new(0.0, 0.0)];
/// filter.frequency_response(ChannelIndex::new(0).unwrap(), &[Hz::new(1_000.0)], &mut gain).unwrap();
/// assert!((gain[0].norm_sqr() - 0.5).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Butterworth {
    response: Response,
    order: Order,
}

impl Butterworth {
    /// A Butterworth filter of `order`.
    #[must_use]
    pub const fn new(response: Response, order: Order) -> Self {
        Self { response, order }
    }

    /// Designs the filter at `cutoff` and `rate`: `ceil(order / 2)` sections, a first-order one
    /// first for an odd order, the poles nearest the unit circle last.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        cascade(self.response, self.order, 1, cutoff, rate)
    }
}

/// A Linkwitz-Riley filter, described without a sample rate: a Butterworth filter of the order `N`
/// it squares, cascaded with itself, so `-6.02 dB` at the cutoff and `40 N` dB a decade
/// (Linkwitz and Riley, "Active Crossover Networks for Noncoincident Drivers", JAES 1976).
/// `LinkwitzRiley::new(response, Order::new(2))` is LR4, the Butterworth filter of order 2
/// squared, and order 8 is LR16.
///
/// A lowpass and a highpass of one order sum to a flat magnitude when the Butterworth order is even
/// (the filters are in phase at every frequency and the sum is an allpass); when it is odd they
/// are in antiphase and their difference is the allpass.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{LinkwitzRiley, Order, Response};
/// use tutti_units::{Hz, SampleRate};
///
/// // LR4: two second-order sections, the Butterworth one twice.
/// let lr4 = LinkwitzRiley::new(Response::LowPass, Order::new(2).unwrap())
///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(lr4.len(), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkwitzRiley {
    response: Response,
    half: Order,
}

impl LinkwitzRiley {
    /// A Linkwitz-Riley filter of twice `half` the order: `half` is the order of the Butterworth
    /// filter it squares.
    #[must_use]
    pub const fn new(response: Response, half: Order) -> Self {
        Self { response, half }
    }

    /// Designs the filter at `cutoff` and `rate`: each section of the Butterworth filter of
    /// `half` the order twice over.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        cascade(self.response, self.half, 2, cutoff, rate)
    }
}

/// The sections of a Butterworth filter of `order`, each `repeats` times.
fn cascade(
    response: Response,
    order: Order,
    repeats: usize,
    cutoff: Hz,
    rate: SampleRate,
) -> Result<Sos, DesignError> {
    let n = usize::from(order.get());
    design(response, cutoff, rate, order, repeats, -1.0, |k| {
        let theta = PI * (2 * k - 1) as f64 / (2 * n) as f64;
        Prototype {
            poles: Poles::Pair(Complex64::new(-libm::sin(theta), libm::cos(theta))),
            zero: None,
            dc: 1.0,
        }
    })
}

#[cfg(test)]
mod tests;
