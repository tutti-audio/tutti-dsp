use tutti_dsp_section::DesignError;
use tutti_units::{Hz, SampleRate};

use crate::{
    Butterworth, ChebyshevI, ChebyshevII, Elliptic, EllipticTolerances, FilterType, LinkwitzRiley,
    LinkwitzRileyOrder, Order, PassbandRipple, Sos, StopbandAttenuation,
};

/// Which family a cut filter comes from, and how steep it is.
///
/// Filter books call this the *alignment*. Store it in a preset, and build a [`CutDesign`] from it.
///
/// The frequency you give means a different thing in each family:
///
/// | family | level at the cutoff | the cutoff is |
/// |---|---|---|
/// | Butterworth | -3.01 dB | the middle of the turn |
/// | Linkwitz-Riley | -6.02 dB | the crossover point |
/// | Chebyshev I, elliptic | the ripple below full | the edge of the passed band |
/// | Chebyshev II | the attenuation below full | the edge of the removed band |
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CutAlignment {
    /// A [`Butterworth`] filter: `20 N` dB per decade, -3.01 dB at the cutoff.
    Butterworth(Order),
    /// A [`LinkwitzRiley`] filter (LR4 is 4): `20 N` dB per decade, -6.02 dB at the cutoff.
    LinkwitzRiley(LinkwitzRileyOrder),
    /// A [`ChebyshevI`] filter: a ripple in the passed band, at the ripple below full at the
    /// cutoff.
    ChebyshevI {
        /// The order.
        order: Order,
        /// The ripple of the passed band.
        ripple: PassbandRipple,
    },
    /// A [`ChebyshevII`] filter: a ripple in the removed band, and the cutoff is where it starts.
    ChebyshevII {
        /// The order.
        order: Order,
        /// How far down the removed band stays.
        attenuation: StopbandAttenuation,
    },
    /// An [`Elliptic`] filter: ripple in both bands, at the ripple below full at the cutoff.
    Elliptic {
        /// The order.
        order: Order,
        /// The ripple of the passed band and the attenuation of the removed one.
        tolerances: EllipticTolerances,
    },
}

/// A low-pass or high-pass of any family, kept as one value.
///
/// Use it for a cutoff control where the user picks the family. It is built once, and then
/// [`design`](Self::design) is called each time the cutoff moves.
///
/// # Examples
///
/// A high-pass that cuts everything below 80 Hz:
///
/// ```
/// use tutti_dsp_recursive_design::{CutAlignment, CutDesign, FilterType, Order};
/// use tutti_units::{Hz, SampleRate};
///
/// // Fourth-order Butterworth: 24 dB down for each halving of the frequency.
/// let alignment = CutAlignment::Butterworth(Order::new(4).unwrap());
/// let cut = CutDesign::new(FilterType::HighPass, alignment).unwrap();
/// assert_eq!(cut.alignment(), alignment);
/// assert_eq!(cut.design(Hz::new(80.0), SampleRate::HZ_48000).unwrap().len(), 2);
/// ```
///
/// With the `serde` feature it saves as its type and alignment. Reading goes through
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
    /// Creates a `filter_type` filter of the family and order of `alignment`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Elliptic::new`], for an elliptic alignment whose slope is too narrow
    /// to place.
    ///
    /// See [`CutDesign`] for an example.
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

    /// Returns whether it is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// Returns the family and order.
    #[must_use]
    pub const fn alignment(&self) -> CutAlignment {
        self.alignment
    }

    /// Designs the filter at `cutoff`, for signals at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`CutDesign`] for an example.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        match self.family {
            Family::Butterworth(design) => design.design(cutoff, rate),
            Family::LinkwitzRiley(design) => design.design(cutoff, rate),
            Family::ChebyshevI(design) => design.design(cutoff, rate),
            Family::ChebyshevII(design) => design.design(cutoff, rate),
            Family::Elliptic(design) => design.design(cutoff, rate),
        }
    }

    /// Designs the filter, moving a `cutoff` out of range to the nearest usable one.
    ///
    /// A NaN gives the lower end of [`cutoff_range`](tutti_dsp_section::cutoff_range). Inside the
    /// range the result is bit for bit that of [`design`](Self::design).
    ///
    /// See [`Butterworth::design_clamped`](crate::Butterworth::design_clamped) for an example.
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
