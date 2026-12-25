use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, Real, SampleRate, Unit};

use crate::analog::{Edge, Poles, Prototype, Prototypes, design, or_empty};
use crate::{FilterType, Order, Sos};

/// A Butterworth filter, described without a sample rate: maximally flat in the passband,
/// `|H|^2 = 1 / (1 + (tan(w / 2) / g)^(2N))` for the order `N` and `g = tan(pi fc / fs)` (the analog
/// `1 / (1 + (Omega / Omega_c)^(2N))` at the prewarped frequency), `-3.0103 dB` at the cutoff and `20 N`
/// dB a decade (after Smith, *Introduction to Digital Filters*, "Butterworth Lowpass Design";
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
/// use tutti_dsp_recursive_design::{Butterworth, Order, FilterType};
/// use tutti_buffers::ChannelIndex;
/// use tutti_units::{Hz, SampleRate};
/// use num_complex::Complex64;
///
/// let rate = SampleRate::HZ_48000;
/// let filter = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
///     .design(Hz::new(1_000.0), rate)
///     .unwrap();
/// // Half the power at the cutoff: -3.01 dB.
/// let mut gain = [Complex64::new(0.0, 0.0)];
/// filter.frequency_response(ChannelIndex::new(0).unwrap(), &[Hz::new(1_000.0)], &mut gain).unwrap();
/// assert!((gain[0].norm_sqr() - 0.5).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Butterworth {
    filter_type: FilterType,
    order: Order,
}

impl Butterworth {
    /// A Butterworth filter of `order`.
    #[must_use]
    pub const fn new(filter_type: FilterType, order: Order) -> Self {
        Self { filter_type, order }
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

    /// Designs the filter at `cutoff` and `rate`: `ceil(order / 2)` sections, a first-order one
    /// first for an odd order, the poles nearest the unit circle last.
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
        cascade(self.filter_type, edge, self.order, 1, cutoff, rate)
    }
}

/// The order of a Linkwitz-Riley filter as the filter-design textbooks and the crossover controls name it: LR4 is 4,
/// the total number of poles, even and `2..=32`. [`new`](Self::new) refuses an odd order, 0 and
/// anything past 32 and never clamps.
///
/// A Linkwitz-Riley filter of order `2N` is a Butterworth filter of order `N` squared;
/// [`butterworth`](Self::butterworth) is that `N`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::LinkwitzRileyOrder;
///
/// let lr4 = LinkwitzRileyOrder::new(4).unwrap();
/// assert_eq!(lr4.get(), 4);
/// assert_eq!(lr4.butterworth().get(), 2);
/// assert_eq!(LinkwitzRileyOrder::new(3), None);
/// assert_eq!(LinkwitzRileyOrder::new(34), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(
    what = "an even order from 2 to 32",
    valid = |raw| raw >= 2 && raw <= 32 && raw.is_multiple_of(2)
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct LinkwitzRileyOrder(u8);

impl LinkwitzRileyOrder {
    /// The order of the Butterworth filter this one squares: half of it, `1..=16`.
    #[must_use]
    pub fn butterworth(self) -> Order {
        // An even order of 2 to 32 halves to 1 to 16, which `Order` takes.
        Order::new(self.0 / 2).unwrap_or(Order::MAX)
    }

    /// Returns the number of sections of a Linkwitz-Riley filter of this order: twice those of the
    /// Butterworth filter of half the order.
    #[must_use]
    pub fn sections(self) -> usize {
        2 * self.butterworth().sections()
    }
}

/// A Linkwitz-Riley filter, described without a sample rate: a Butterworth filter of half the
/// order, cascaded with itself: a filter of order `N` (even) is two Butterworth filters of order
/// `N / 2` in series, `-6.02 dB` at the cutoff and `20 N` dB a decade (after Linkwitz and Riley,
/// "Active Crossover Networks for Noncoincident Drivers", JAES, 1976).
/// `LinkwitzRiley::new(filter_type, LinkwitzRileyOrder::new(4).unwrap())` is LR4, 24 dB an octave,
/// the Butterworth filter of order 2 squared.
///
/// A lowpass and a highpass of one order sum to a flat magnitude when the Butterworth order is even
/// (an LR4 or LR8: the filters are in phase at every frequency and the sum is an allpass); when it
/// is odd (an LR2 or LR6) they are in antiphase and their difference is the allpass.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{LinkwitzRiley, LinkwitzRileyOrder, FilterType};
/// use tutti_units::{Hz, SampleRate};
///
/// // LR4: two second-order sections, the Butterworth one twice.
/// let lr4 = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(4).unwrap())
///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(lr4.len(), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinkwitzRiley {
    filter_type: FilterType,
    order: LinkwitzRileyOrder,
}

impl LinkwitzRiley {
    /// A Linkwitz-Riley filter of `order`.
    #[must_use]
    pub const fn new(filter_type: FilterType, order: LinkwitzRileyOrder) -> Self {
        Self { filter_type, order }
    }

    /// Whether the filter is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// The order.
    #[must_use]
    pub const fn order(&self) -> LinkwitzRileyOrder {
        self.order
    }

    /// Designs the filter at `cutoff` and `rate`: each section of the Butterworth filter of half
    /// the order twice over.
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
        cascade(
            self.filter_type,
            edge,
            self.order.butterworth(),
            2,
            cutoff,
            rate,
        )
    }
}

/// The sections of a Butterworth filter of `order`, each `repeats` times.
fn cascade(
    filter_type: FilterType,
    edge: Edge,
    order: Order,
    repeats: usize,
    cutoff: Hz,
    rate: SampleRate,
) -> Result<Sos, DesignError> {
    let n = usize::from(order.get());
    let prototypes = Prototypes {
        order,
        repeats,
        real: -1.0,
    };
    design(filter_type, edge, cutoff, rate, prototypes, |k| {
        let theta = PI * (2 * k - 1) as f64 / (2 * n) as f64;
        Prototype {
            poles: Poles::Pair(Complex64::new(
                -<f64 as Real>::sin(theta),
                <f64 as Real>::cos(theta),
            )),
            zero: None,
            dc: 1.0,
        }
    })
}

#[cfg(test)]
mod tests;
