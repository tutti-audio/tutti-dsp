use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
#[cfg(feature = "serde")]
use tutti_dsp_section::SvfParts;
use tutti_dsp_section::{DesignError, SecondOrder, Section, Series, SvfCoefficients};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Tail};

#[cfg(feature = "serde")]
use crate::stage::Parts;
use crate::stage::{Stage, narrow};

/// The most second-order sections a [`Sos`] holds: 32, enough for a 31-band third-octave graphic
/// equalizer ([`GraphicBands`](crate::GraphicBands)) and for the 16 sections of the largest
/// Linkwitz-Riley filter.
pub const MAX_SECTIONS: usize = 32;

/// A filter of any order stored as a cascade of second-order sections (a first-order section is
/// one with `b2 = a2 = 0`), at one sample rate. The transfer function is the product of the
/// sections' (after Smith, *Introduction to Digital Filters*, "Series Second-Order Sections").
///
/// A design ([`Butterworth`](crate::Butterworth), [`Elliptic`](crate::Elliptic), ...) makes one
/// in `f64`, from the zeros, poles and gain of its analog prototype, and keeps each section in both
/// forms a filter runs: direct form and the trapezoidal state-variable form (after Zavalishin,
/// *The Art of VA Filter Design*, chapter 4), each derived from the analog stage and not from the
/// other, so that the state-variable form keeps its precision at a cutoff far below the rate.
/// Run it as the [`Series`] of [`to_second_order`](Self::to_second_order) for a filter whose
/// coefficients do not move, and of [`to_svf`](Self::to_svf) for one that does, has a high `Q`, or has a
/// cutoff far below the sample rate.
///
/// A `Sos` is plain data and allocates nothing, so a design can be remade on every block.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
/// use tutti_units::{Hz, SampleRate};
///
/// let sos = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(sos.len(), 2);
/// assert!(sos.is_stable());
/// ```
///
/// With the `serde` feature a cascade saves as its sample rate and, for each section, the
/// direct-form coefficients and the state-variable parameters it keeps beside them (the two are
/// designed apart, so neither is derived from the other on read). A read refuses more than
/// [`MAX_SECTIONS`] sections, a coefficient that is not finite, state-variable parameters that
/// [`Svf::from_parts`](tutti_dsp_section::Svf::from_parts) refuses, and a section whose two forms disagree: their responses at five
/// frequencies from 1/64 to 3/8 of the rate must be equal to within 1e-4, relative to the larger
/// of 1 and the response.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SosForm", try_from = "SosForm")
)]
pub struct Sos {
    stages: [Stage; MAX_SECTIONS],
    len: usize,
    rate: SampleRate,
}

impl Sos {
    /// The frames after which the output of the cascade of the sections' state-variable forms is
    /// under `floor` of the input's peak for every input, from the sections' poles and residues
    /// alone and with no run of the filter ([`Series::tail`]): the Chernoff bound of the product of
    /// the sections' weights, worked out in closed form. It is [`Tail::Unbounded`] for a section
    /// that is not stable and a floor that is not a level, and [`Tail::None`] for no sections.
    pub(crate) fn proven_tail(&self, floor: Db) -> Tail {
        match self.to_svf::<f64, MAX_SECTIONS>() {
            Ok(series) => series.tail(floor),
            Err(_) => Tail::Unbounded,
        }
    }

    /// A cascade of no sections at `rate`: the identity.
    pub(crate) fn new(rate: SampleRate) -> Self {
        Self {
            stages: [Stage::IDENTITY; MAX_SECTIONS],
            len: 0,
            rate,
        }
    }

    /// Appends `stage`; the designs hold their counts to [`MAX_SECTIONS`], and a stage past it
    /// is not stored (a test pins each design's count).
    pub(crate) fn push(&mut self, stage: Stage) {
        if let Some(place) = self.stages.get_mut(self.len) {
            *place = stage;
            self.len += 1;
        }
    }

    /// Appends `copies` more of the last section.
    pub(crate) fn repeat_last(&mut self, copies: usize) {
        if let Some(&last) = self.len.checked_sub(1).and_then(|i| self.stages.get(i)) {
            for _ in 0..copies {
                self.push(last);
            }
        }
    }

    pub(crate) fn stages(&self) -> &[Stage] {
        &self.stages[..self.len]
    }

    /// The sample rate the coefficients are for.
    #[must_use]
    pub const fn rate(&self) -> SampleRate {
        self.rate
    }

    /// The number of sections.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether there is no section: the cascade is the identity.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the sections in direct form, in order, in `f64`: the poles nearest the unit circle
    /// last.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let sos = Butterworth::new(FilterType::LowPass, Order::new(1).unwrap())
    ///     .design(Hz::new(1_000.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// // A first-order section has no `b2` and no `a2`.
    /// let first = sos.sections().next().unwrap();
    /// assert_eq!((first.b2, first.a2), (0.0, 0.0));
    /// ```
    pub fn sections(&self) -> impl ExactSizeIterator<Item = SecondOrder<f64>> + '_ {
        self.stages().iter().map(|stage| stage.direct)
    }

    /// Returns the cascade as the [`Series`] of direct-form sections a
    /// [`Filter`](tutti_dsp_section::Filter) runs, each coefficient narrowed to `F` once from the
    /// `f64` design.
    ///
    /// `N` is the most sections the series can hold. A filter of one fixed order uses that order's
    /// section count ([`Order::sections`](crate::Order::sections)). A filter whose order is a
    /// control, or that is retargeted between designs, should use `N = 8` (an order-16 filter has
    /// 8 sections), because a ramp between two series pads the shorter with the identity; a
    /// [`LinkwitzRiley`](crate::LinkwitzRiley) filter of order 32 needs `N = 16`.
    /// [`MAX_SECTIONS`] bounds any cascade.
    ///
    /// Direct-form sections lose precision at a low cutoff in `f32` and can diverge when their
    /// coefficients change every few frames; use [`to_svf`](Self::to_svf) for those cases.
    ///
    /// # Errors
    ///
    /// [`DesignError::Sections`] if the cascade has more than `N` sections.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_dsp_section::DesignError;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let sos = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
    ///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// assert!(sos.to_second_order::<f64, 2>().is_ok());
    /// assert_eq!(
    ///     sos.to_second_order::<f64, 1>().unwrap_err(),
    ///     DesignError::Sections { needed: 2, room: 1 }
    /// );
    /// ```
    pub fn to_second_order<F: Real, const N: usize>(
        &self,
    ) -> Result<Series<SecondOrder<F>, N>, DesignError> {
        if self.len > N {
            return Err(self.too_many(N));
        }
        let mut series = Series::new();
        for stage in self.stages() {
            let b = stage.direct;
            // The room was checked above: one section for each stage.
            let pushed = series.push(SecondOrder {
                b0: narrow(b.b0),
                b1: narrow(b.b1),
                b2: narrow(b.b2),
                a1: narrow(b.a1),
                a2: narrow(b.a2),
            });
            debug_assert!(pushed.is_ok(), "the room was checked above");
        }
        Ok(series)
    }

    /// Returns the cascade as the [`Series`] of state-variable sections a
    /// [`Filter`](tutti_dsp_section::Filter) runs, each coefficient narrowed to `F` once from the
    /// `f64` design. Its states stay bounded under a coefficient set that moves every few frames
    /// and keep their precision at a low cutoff. See [`to_second_order`](Self::to_second_order) for the
    /// choice of `N`.
    ///
    /// # Errors
    ///
    /// [`DesignError::Sections`] if the cascade has more than `N` sections.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let sos = Butterworth::new(FilterType::HighPass, Order::new(6).unwrap())
    ///     .design(Hz::new(80.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// assert_eq!(sos.to_svf::<f32, 8>().unwrap().len(), 3);
    /// ```
    pub fn to_svf<F: Real, const N: usize>(
        &self,
    ) -> Result<Series<SvfCoefficients<F>, N>, DesignError> {
        if self.len > N {
            return Err(self.too_many(N));
        }
        let mut series = Series::new();
        for stage in self.stages() {
            let c = stage.state_variable;
            // The room was checked above: one section for each stage.
            let pushed = series.push(SvfCoefficients {
                d: narrow(c.d),
                a2: narrow(c.a2),
                a3: narrow(c.a3),
                m0: narrow(c.m0),
                m1: narrow(c.m1),
                m2: narrow(c.m2),
            });
            debug_assert!(pushed.is_ok(), "the room was checked above");
        }
        Ok(series)
    }

    /// The refusal of a series with room for `room` sections.
    fn too_many(&self, room: usize) -> DesignError {
        DesignError::Sections {
            needed: self.len,
            room,
        }
    }
}

/// An upper bound on the l1 norm of the impulse response of one section: `(|b0| + |b1| + |b2|)`
/// times the l1 bound of the all-pole part, which is `min((1 - r)^-2, K / (1 - r))` for `r` its
/// slowest pole and `K = 2r / |p1 - p2|` (the all-pole response is at most `min(n + 1, K) r^n`).
/// `None` for a pole on or outside the unit circle, or a NaN, which has no bound.
fn section_l1(c: &SecondOrder<f64>) -> Option<f64> {
    let [p, q] = c.poles();
    let r = <f64 as Real>::max(
        <f64 as Real>::sqrt(p.norm_sqr()),
        <f64 as Real>::sqrt(q.norm_sqr()),
    );
    if r.is_nan() || r >= 1.0 {
        return None;
    }
    let diff = p - q;
    let gap = <f64 as Real>::sqrt(diff.norm_sqr());
    // Two equal poles have no `K` bound: the other term of the minimum alone applies.
    let k = if gap > 0.0 {
        2.0 * r / gap
    } else {
        f64::INFINITY
    };
    let slack = 1.0 - r;
    let all_pole = <f64 as Real>::min(1.0 / (slack * slack), k / slack);
    Some((c.b0.abs() + c.b1.abs() + c.b2.abs()) * all_pole)
}

impl Lti for Sos {
    /// Zero: the sections are not delayed.
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The frames after which the output of the cascade is under `floor` of the input's peak for
    /// every input, one of a single sign included: the sum of the impulse response past the figure
    /// is under `floor`, bounded in closed form from the sections' poles and residues
    /// ([`Series::tail`]). It is not the longest of the sections' tails, and not their sum: the
    /// bound is of the product of the sections' weights, whose slack is about `ln(e n)` time
    /// constants for `n` sections of one pole and under 3 times the true ring-out up to 32
    /// Butterworth sections.
    ///
    /// [`Tail::Unbounded`] when a pole is not inside the unit circle and for a floor that is not a
    /// finite level under 0 dB.
    ///
    /// # Real-time
    ///
    /// Does not allocate and runs no filter, but is not free: about 1.3 microseconds a section in a
    /// release build (a 16-section cascade costs about 22 microseconds, the 31 sections of a graphic
    /// equalizer about 41). Call it when the design changes, not for every block.
    fn tail(&self, floor: Db) -> Tail {
        self.proven_tail(floor)
    }

    /// The product of the sections' responses, each read from its state-variable form.
    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        for (g, &f) in gain.iter_mut().zip(frequencies) {
            *g = self
                .stages()
                .iter()
                .fold(Complex64::new(1.0, 0.0), |h, stage| {
                    h * stage.response(f, self.rate)
                });
        }
        Ok(())
    }

    /// The slowest section's pole modulus: the cascade's poles are the sections'. `None` when a
    /// section has no stable state-variable form.
    fn spectral_radius(&self) -> Option<f64> {
        self.stages()
            .iter()
            .map(Stage::spectral_radius)
            .try_fold(0.0, |slowest, radius| {
                radius.map(|radius| <f64 as Real>::max(slowest, radius))
            })
    }

    /// The product of the sections' bounds: the l1 norm of a convolution is at most the product of
    /// its factors'. `None` when a section has a pole on or outside the unit circle, which has no
    /// bound.
    fn l1_norm(&self) -> Option<f64> {
        self.stages().iter().try_fold(1.0, |product, stage| {
            Some(product * section_l1(&stage.direct)?)
        })
    }
}

/// The frequencies, as fractions of the rate, at which a read compares a section's two forms.
#[cfg(feature = "serde")]
const CHECKED_AT: [f64; 5] = [1.0 / 64.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 3.0 / 8.0];

/// How far apart the responses of a section's two forms may be on a read, relative to the larger
/// of 1 and the response.
#[cfg(feature = "serde")]
const FORMS_AGREE: f64 = 1e-4;

/// The saved form of [`Sos`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Sos")]
pub(crate) struct SosForm {
    pub(crate) rate: SampleRate,
    pub(crate) sections: alloc::vec::Vec<SectionForm>,
}

/// The saved form of one section of a [`Sos`]: its two forms.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct SectionForm {
    pub(crate) direct: SecondOrder<f64>,
    pub(crate) state_variable: SvfParts,
}

/// Why a saved [`Sos`] was refused.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum SosFormError {
    #[error("{len} sections: at most {MAX_SECTIONS} are supported")]
    TooMany { len: usize },
    #[error(
        "section {index} has a coefficient that is not finite or state-variable parameters that are not valid"
    )]
    Section { index: usize },
    #[error("the two forms of section {index} have different responses")]
    Disagree { index: usize },
}

#[cfg(feature = "serde")]
impl From<Sos> for SosForm {
    fn from(sos: Sos) -> Self {
        Self {
            rate: sos.rate,
            sections: sos
                .stages()
                .iter()
                .map(|stage| SectionForm {
                    direct: stage.direct,
                    state_variable: SvfParts {
                        g: stage.parts.g,
                        k: stage.parts.k,
                        m0: stage.parts.mix[0],
                        m1: stage.parts.mix[1],
                        m2: stage.parts.mix[2],
                    },
                })
                .collect(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SosForm> for Sos {
    type Error = SosFormError;

    fn try_from(form: SosForm) -> Result<Self, SosFormError> {
        if form.sections.len() > MAX_SECTIONS {
            return Err(SosFormError::TooMany {
                len: form.sections.len(),
            });
        }
        let mut sos = Self::new(form.rate);
        for (index, section) in form.sections.iter().enumerate() {
            let SvfParts { g, k, m0, m1, m2 } = section.state_variable;
            let parts = Parts {
                g,
                k,
                mix: [m0, m1, m2],
            };
            let stage = Stage::new(section.direct, parts).ok_or(SosFormError::Section { index })?;
            let agree = CHECKED_AT.iter().all(|&fraction| {
                let frequency = Hz::new(form.rate.get() * fraction);
                let direct = stage.direct.response(frequency, form.rate);
                let state_variable = stage.response(frequency, form.rate);
                (direct - state_variable).norm_sqr()
                    <= FORMS_AGREE * FORMS_AGREE * state_variable.norm_sqr().max(1.0)
            });
            if !agree {
                return Err(SosFormError::Disagree { index });
            }
            sos.push(stage);
        }
        Ok(sos)
    }
}

#[cfg(test)]
mod tests;
