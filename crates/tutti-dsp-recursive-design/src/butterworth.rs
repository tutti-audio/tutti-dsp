use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, Real, SampleRate, Unit};

use crate::analog::{Edge, Poles, Prototype, Prototypes, design, or_empty};
use crate::{FilterType, Order, Sos};

/// The all-round filter: as flat as it can be in the passed band, and no ripple.
///
/// Choose it unless you need a steeper cut, which [`ChebyshevI`](crate::ChebyshevI) or
/// [`Elliptic`](crate::Elliptic) give. It is described without a sample rate, and
/// [`design`](Self::design) takes a cutoff and a rate.
///
/// At the cutoff the level is 3 dB down, half the power. Past it, each doubling of the frequency
/// takes off `6 N` dB, where `N` is the order.
///
/// # Examples
///
/// A low-pass at 1 kHz, checked where it promises half the power:
///
/// ```
/// use num_complex::Complex64;
/// use tutti_buffers::ChannelIndex;
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
/// use tutti_units::{Hz, SampleRate};
///
/// let filter = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
///     .design(Hz::new(1_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// let mut gain = [Complex64::new(0.0, 0.0)];
/// filter
///     .frequency_response(ChannelIndex::new(0).unwrap(), &[Hz::new(1_000.0)], &mut gain)
///     .unwrap();
/// // Half the power at the cutoff: -3.01 dB.
/// assert!((gain[0].norm_sqr() - 0.5).abs() < 1e-12);
/// ```
///
/// # The response
///
/// `|H|² = 1 / (1 + (tan(w / 2) / g)^(2N))` with `g = tan(π fc / fs)`, the analog
/// `1 / (1 + (Ω / Ωc)^(2N))` at the prewarped frequency. The analog poles are
/// `exp(jπ (2m + N + 1) / 2N)` on the unit circle, with no finite zeros.
///
/// See Smith, *Introduction to Digital Filters*, "Butterworth Lowpass Design", and Zavalishin,
/// "Butterworth filters".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Butterworth {
    filter_type: FilterType,
    order: Order,
}

impl Butterworth {
    /// Creates a Butterworth filter of `order`.
    ///
    /// See [`Butterworth`] for an example.
    #[must_use]
    pub const fn new(filter_type: FilterType, order: Order) -> Self {
        Self { filter_type, order }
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

    /// Designs the filter with its cutoff at `cutoff`, for signals at `rate`.
    ///
    /// The result has `ceil(order / 2)` sections, a first-order one first for an odd order.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency
    /// (half the rate).
    ///
    /// # Examples
    ///
    /// Cut everything below 80 Hz:
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let cut = Butterworth::new(FilterType::HighPass, Order::new(4).unwrap());
    /// assert_eq!(cut.design(Hz::new(80.0), SampleRate::HZ_48000).unwrap().len(), 2);
    /// assert!(cut.design(Hz::new(30_000.0), SampleRate::HZ_48000).is_err());
    /// ```
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// Designs the filter, moving a `cutoff` out of range to the nearest usable one.
    ///
    /// Use it for a cutoff from a knob or an automation, which must not fail. The range is
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range), and a NaN gives its lower end. Inside the
    /// range the result is bit for bit that of [`design`](Self::design).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let cut = Butterworth::new(FilterType::LowPass, Order::new(2).unwrap());
    /// assert!(cut.design(Hz::new(96_000.0), SampleRate::HZ_48000).is_err());
    /// assert_eq!(cut.design_clamped(Hz::new(96_000.0), SampleRate::HZ_48000).len(), 1);
    /// ```
    #[must_use]
    pub fn design_clamped(&self, cutoff: Hz, rate: SampleRate) -> Sos {
        or_empty(self.design_at(Edge::Clamped, cutoff, rate), rate)
    }

    /// The cascade at the cutoff `edge` takes.
    fn design_at(&self, edge: Edge, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        cascade(self.filter_type, edge, self.order, 1, cutoff, rate)
    }
}

/// The order of a Linkwitz-Riley filter: even, from 2 to 32. LR4 is 4.
///
/// This is the total number of poles, the way filter books and crossover controls name it. It is
/// twice the order of the Butterworth filter that [`butterworth`](Self::butterworth) returns.
///
/// # Examples
///
/// [`new`](Self::new) refuses an odd order, 0 and anything past 32, and never clamps:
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
    /// Returns the order of the Butterworth filter this one squares: half of it.
    ///
    /// See [`LinkwitzRileyOrder`] for an example.
    #[must_use]
    pub fn butterworth(self) -> Order {
        // An even order of 2 to 32 halves to 1 to 16, which `Order` takes.
        Order::new(self.0 / 2).unwrap_or(Order::MAX)
    }

    /// Returns the number of sections: twice those of the Butterworth filter of half the order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::LinkwitzRileyOrder;
    ///
    /// assert_eq!(LinkwitzRileyOrder::new(4).unwrap().sections(), 2);
    /// ```
    #[must_use]
    pub fn sections(self) -> usize {
        2 * self.butterworth().sections()
    }
}

/// The filter for splitting a signal into a low part and a high part that add back up.
///
/// It is a Butterworth filter of half the order, twice in a row. So it is 6 dB down at the cutoff,
/// and LR4, the usual choice, falls 24 dB for each doubling of the frequency.
///
/// For more than two bands, use [`Crossover`](crate::Crossover).
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{FilterType, LinkwitzRiley, LinkwitzRileyOrder};
/// use tutti_units::{Hz, SampleRate};
///
/// // LR4: the same second-order section twice.
/// let lr4 = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(4).unwrap())
///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(lr4.len(), 2);
/// ```
///
/// # Adding the bands
///
/// A low-pass and a high-pass of one order add to a flat level. When the Butterworth order is even
/// (LR4, LR8), just add them. When it is odd (LR2, LR6), subtract one from the other, since they
/// are opposite in sign.
///
/// Either way the sum is an *allpass*: every level is kept, and only the timing of frequencies
/// moves.
///
/// See Linkwitz and Riley, "Active Crossover Networks for Noncoincident Drivers", JAES, 1976.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinkwitzRiley {
    filter_type: FilterType,
    order: LinkwitzRileyOrder,
}

impl LinkwitzRiley {
    /// Creates a Linkwitz-Riley filter of `order`.
    ///
    /// See [`LinkwitzRiley`] for an example.
    #[must_use]
    pub const fn new(filter_type: FilterType, order: LinkwitzRileyOrder) -> Self {
        Self { filter_type, order }
    }

    /// Returns whether it is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// Returns the order.
    #[must_use]
    pub const fn order(&self) -> LinkwitzRileyOrder {
        self.order
    }

    /// Designs the filter with its cutoff at `cutoff`, for signals at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`LinkwitzRiley`] for an example.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// Designs the filter, moving a `cutoff` out of range to the nearest usable one.
    ///
    /// A NaN gives the lower end of [`cutoff_range`](tutti_dsp_section::cutoff_range). Inside the
    /// range the result is bit for bit that of [`design`](Self::design).
    ///
    /// See [`Butterworth::design_clamped`] for an example.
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
