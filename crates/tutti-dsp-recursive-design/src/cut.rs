use tutti_dsp_section::DesignError;
use tutti_units::{Hz, SampleRate};

use crate::{
    Butterworth, ChebyshevI, ChebyshevII, Elliptic, EllipticTolerances, FilterType, LinkwitzRiley,
    LinkwitzRileyOrder, Order, PassbandRipple, Sos, StopbandAttenuation,
};

/// The kind of low-pass or high-pass filter a [`CutDesign`] designs: a Butterworth, Linkwitz-Riley,
/// Chebyshev or elliptic family, with its order and, where the family has them, its ripple and
/// attenuation. "Alignment" is the filter-design textbooks' name for the choice of a filter's response family. The
/// value can be stored in a preset.
///
/// The cutoff is `-3.01 dB` for a Butterworth filter, `-6.02 dB` for a Linkwitz-Riley one, the
/// passband edge of a Chebyshev I or an elliptic one and the stopband edge of a Chebyshev II one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CutAlignment {
    /// A [`Butterworth`] filter of this order: `20 N` dB a decade, `-3.01 dB` at the cutoff.
    Butterworth(Order),
    /// A [`LinkwitzRiley`] filter of this order (LR4 is 4): `20 N` dB a decade, `-6.02 dB` at the
    /// cutoff.
    LinkwitzRiley(LinkwitzRileyOrder),
    /// A [`ChebyshevI`] filter: equiripple in the passband, `-ripple` dB at the cutoff.
    ChebyshevI {
        /// The order.
        order: Order,
        /// The passband ripple.
        ripple: PassbandRipple,
    },
    /// A [`ChebyshevII`] filter: equiripple in the stopband, `-attenuation` dB at the cutoff, the
    /// stopband edge.
    ChebyshevII {
        /// The order.
        order: Order,
        /// The stopband attenuation.
        attenuation: StopbandAttenuation,
    },
    /// An [`Elliptic`] filter: equiripple in both bands, `-ripple` dB at the cutoff, the passband
    /// edge.
    Elliptic {
        /// The order.
        order: Order,
        /// The passband ripple and the stopband attenuation.
        tolerances: EllipticTolerances,
    },
}

/// A high-pass or a low-pass of an [`alignment`](CutAlignment): the design a cutoff control drives.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{CutAlignment, CutDesign, Order, FilterType};
/// use tutti_units::{Hz, SampleRate};
///
/// // A fourth-order Butterworth highpass, 24 dB an octave, at 80 Hz.
/// let alignment = CutAlignment::Butterworth(Order::new(4).unwrap());
/// let cut = CutDesign::new(FilterType::HighPass, alignment).unwrap();
/// assert_eq!(cut.alignment(), alignment);
/// assert_eq!(cut.design(Hz::new(80.0), SampleRate::HZ_48000).unwrap().len(), 2);
/// ```
///
/// With the `serde` feature the design saves as its type and alignment and is read back through
/// [`new`](Self::new), which refuses an elliptic alignment that cannot be placed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "CutDesignForm", try_from = "CutDesignForm")
)]
pub struct CutDesign {
    filter_type: FilterType,
    alignment: CutAlignment,
    family: Family,
}

/// The design of an alignment, built once.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Family {
    Butterworth(Butterworth),
    LinkwitzRiley(LinkwitzRiley),
    ChebyshevI(ChebyshevI),
    ChebyshevII(ChebyshevII),
    Elliptic(Elliptic),
}

impl CutDesign {
    /// Creates the `alignment` as a `filter_type`.
    ///
    /// # Errors
    ///
    /// The errors of [`Elliptic::new`], for an elliptic alignment whose transition is too narrow
    /// for it to place.
    pub fn new(filter_type: FilterType, alignment: CutAlignment) -> Result<Self, DesignError> {
        let family = match alignment {
            CutAlignment::Butterworth(order) => {
                Family::Butterworth(Butterworth::new(filter_type, order))
            }
            CutAlignment::LinkwitzRiley(order) => {
                Family::LinkwitzRiley(LinkwitzRiley::new(filter_type, order))
            }
            CutAlignment::ChebyshevI { order, ripple } => {
                Family::ChebyshevI(ChebyshevI::new(filter_type, order, ripple))
            }
            CutAlignment::ChebyshevII { order, attenuation } => {
                Family::ChebyshevII(ChebyshevII::new(filter_type, order, attenuation))
            }
            CutAlignment::Elliptic { order, tolerances } => {
                Family::Elliptic(Elliptic::new(filter_type, order, tolerances)?)
            }
        };
        Ok(Self {
            filter_type,
            alignment,
            family,
        })
    }

    /// Whether the filter is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// The family and order.
    #[must_use]
    pub const fn alignment(&self) -> CutAlignment {
        self.alignment
    }

    /// The design at `cutoff` and `rate`.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        match self.family {
            Family::Butterworth(design) => design.design(cutoff, rate),
            Family::LinkwitzRiley(design) => design.design(cutoff, rate),
            Family::ChebyshevI(design) => design.design(cutoff, rate),
            Family::ChebyshevII(design) => design.design(cutoff, rate),
            Family::Elliptic(design) => design.design(cutoff, rate),
        }
    }

    /// As [`design`](Self::design) with `cutoff` moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the lower edge), so no
    /// cutoff is refused. Inside the range it is the cascade `design` returns, bit for bit.
    #[must_use]
    pub fn design_clamped(&self, cutoff: Hz, rate: SampleRate) -> Sos {
        match self.family {
            Family::Butterworth(design) => design.design_clamped(cutoff, rate),
            Family::LinkwitzRiley(design) => design.design_clamped(cutoff, rate),
            Family::ChebyshevI(design) => design.design_clamped(cutoff, rate),
            Family::ChebyshevII(design) => design.design_clamped(cutoff, rate),
            Family::Elliptic(design) => design.design_clamped(cutoff, rate),
        }
    }
}

/// The saved form of [`CutDesign`]: the arguments of [`CutDesign::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "CutDesign")]
struct CutDesignForm {
    filter_type: FilterType,
    alignment: CutAlignment,
}

#[cfg(feature = "serde")]
impl From<CutDesign> for CutDesignForm {
    fn from(design: CutDesign) -> Self {
        Self {
            filter_type: design.filter_type,
            alignment: design.alignment,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<CutDesignForm> for CutDesign {
    type Error = DesignError;

    fn try_from(form: CutDesignForm) -> Result<Self, DesignError> {
        Self::new(form.filter_type, form.alignment)
    }
}

#[cfg(test)]
mod tests;
