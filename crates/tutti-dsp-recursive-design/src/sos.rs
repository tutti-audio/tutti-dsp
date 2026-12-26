use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
#[cfg(feature = "serde")]
use tutti_dsp_section::SvfParts;
use tutti_dsp_section::{DesignError, SecondOrder, Series, SvfCoefficients, cascade_tail};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Tail};

#[cfg(feature = "serde")]
use crate::stage::Parts;
use crate::stage::{Stage, narrow};

/// The most second-order sections a [`Sos`] holds: 32.
///
/// That is enough for a third-octave graphic equalizer ([`GraphicBands`](crate::GraphicBands)) and
/// for the largest Linkwitz-Riley filter.
pub const MAX_SECTIONS: usize = 32;

/// A designed filter: a chain of second-order sections at one sample rate.
///
/// Every design in this crate returns one. A first-order section is one with `b2 = a2 = 0`.
///
/// To run it, take its sections and hand them to a
/// [`SeriesFilter`](tutti_dsp_section::SeriesFilter):
///
/// - [`to_svf`](Self::to_svf) for a cutoff that moves, a high `Q`, or a cutoff far below the sample
///   rate.
/// - [`to_second_order`](Self::to_second_order) for a filter that stays put.
///
/// It is also an [`Lti`], so you can ask it for its gain at any frequency, stability and tail. A
/// `Sos` is plain data and allocates nothing, so you can design one again on every block.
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
/// # The two forms
///
/// A design keeps each section in *direct form* and in *state-variable form* (Zavalishin, *The Art
/// of VA Filter Design*, chapter 4). Each comes from the analog stage, not from the other, so the
/// state-variable one keeps its precision at low cutoffs. The transfer function is the product of
/// the sections' (Smith, *Introduction to Digital Filters*, "Series Second-Order Sections").
///
/// # Serde
///
/// With the `serde` feature it saves as its sample rate and, for each section, both forms. Reading
/// refuses:
///
/// - more than [`MAX_SECTIONS`] sections;
/// - a coefficient that is not finite;
/// - state-variable parameters that [`Svf::from_parts`](tutti_dsp_section::Svf::from_parts)
///   refuses;
/// - a section whose two forms disagree at any of five frequencies, from 1/64 to 3/8 of the rate,
///   by more than 1e-4 of the larger of 1 and the response.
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
    /// alone and with no run of the filter ([`cascade_tail`]): the Chernoff bound of the product of
    /// the sections' weights, worked out in closed form. It is [`Tail::Unbounded`] for a section
    /// that is not stable and a floor that is not a level, and [`Tail::None`] for no sections.
    pub(crate) fn proven_tail(&self, floor: Db) -> Tail {
        // On the stack: a caller asks on a real-time thread.
        let mut sections = [SvfCoefficients::<f64>::IDENTITY; MAX_SECTIONS];
        for (place, stage) in sections.iter_mut().zip(self.stages()) {
            *place = stage.state_variable;
        }
        cascade_tail(&sections[..self.len], floor)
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

    /// Returns the sample rate the coefficients are for.
    #[must_use]
    pub const fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Returns the number of sections.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns whether there is no section, so that the signal passes unchanged.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the sections in direct form, in order, with the poles nearest the unit circle last.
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
    pub fn sections(&self) -> impl ExactSizeIterator<Item = SecondOrder> + '_ {
        self.stages().iter().map(|stage| stage.direct)
    }

    /// Returns the sections in direct form, ready for a
    /// [`SeriesFilter`](tutti_dsp_section::SeriesFilter).
    ///
    /// The coefficients are `f64` whatever the audio is. The series has room for exactly these
    /// sections.
    ///
    /// A filter that switches between designs of different sizes needs the room of the largest.
    /// Make a series of that room and fill it with
    /// [`to_second_order_into`](Self::to_second_order_into). An order-16 filter has 8 sections, a
    /// [`LinkwitzRiley`](crate::LinkwitzRiley) filter of order 32 has 16, and no cascade has more
    /// than [`MAX_SECTIONS`].
    ///
    /// Direct-form sections can blow up when their coefficients change every few frames. Use
    /// [`to_svf`](Self::to_svf) for that.
    ///
    /// # Real-time use
    ///
    /// This allocates. To refill one you have, use
    /// [`to_second_order_into`](Self::to_second_order_into).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let sos = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
    ///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// let series = sos.to_second_order();
    /// assert_eq!((series.len(), series.capacity()), (2, 2));
    /// ```
    #[must_use]
    pub fn to_second_order(&self) -> Series<SecondOrder> {
        let mut series = Series::with_capacity(self.len);
        self.fill_second_order(&mut series);
        series
    }

    /// Fills `series` with the sections of [`to_second_order`](Self::to_second_order), without
    /// allocating.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Sections`] if `series` has no room for them. It is left as it was.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_dsp_section::{DesignError, Series};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let sos = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
    ///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// let mut series = Series::with_capacity(1);
    /// assert_eq!(
    ///     sos.to_second_order_into(&mut series),
    ///     Err(DesignError::Sections { needed: 2, room: 1 })
    /// );
    /// ```
    pub fn to_second_order_into(
        &self,
        series: &mut Series<SecondOrder>,
    ) -> Result<(), DesignError> {
        self.fits(series.capacity())?;
        self.fill_second_order(series);
        Ok(())
    }

    /// Returns the sections in state-variable form, ready for a
    /// [`SeriesFilter`](tutti_dsp_section::SeriesFilter).
    ///
    /// Use it for a cutoff that moves or is very low. Its states stay bounded while the
    /// coefficients change every few frames, and it keeps its precision. The coefficients are
    /// narrowed to `F` once, from the `f64` design. For the room, see
    /// [`to_second_order`](Self::to_second_order).
    ///
    /// # Real-time use
    ///
    /// This allocates. To refill one you have, use [`to_svf_into`](Self::to_svf_into).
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
    /// assert_eq!(sos.to_svf::<f32>().len(), 3);
    /// ```
    #[must_use]
    pub fn to_svf<F: Real>(&self) -> Series<SvfCoefficients<F>> {
        let mut series = Series::with_capacity(self.len);
        self.fill_svf(&mut series);
        series
    }

    /// Fills `series` with the sections of [`to_svf`](Self::to_svf), without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Sections`] if `series` has no room for them. It is left as it was.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_dsp_section::Series;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let sos = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
    ///     .design(Hz::new(2_000.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// // Room for 8 sections, kept while the order changes.
    /// let mut series = Series::with_capacity(8);
    /// sos.to_svf_into::<f32>(&mut series).unwrap();
    /// assert_eq!(series.len(), 2);
    /// ```
    pub fn to_svf_into<F: Real>(
        &self,
        series: &mut Series<SvfCoefficients<F>>,
    ) -> Result<(), DesignError> {
        self.fits(series.capacity())?;
        self.fill_svf(series);
        Ok(())
    }

    /// The refusal of a series with room for `room` sections, if the cascade has more.
    fn fits(&self, room: usize) -> Result<(), DesignError> {
        if self.len > room {
            return Err(DesignError::Sections {
                needed: self.len,
                room,
            });
        }
        Ok(())
    }

    /// The direct-form sections in place of those of `series`, which has the room.
    fn fill_second_order(&self, series: &mut Series<SecondOrder>) {
        series.clear();
        for stage in self.stages() {
            let pushed = series.push(stage.direct);
            debug_assert!(pushed.is_ok(), "the caller checked the room");
        }
    }

    /// The state-variable sections in place of those of `series`, which has the room.
    fn fill_svf<F: Real>(&self, series: &mut Series<SvfCoefficients<F>>) {
        series.clear();
        for stage in self.stages() {
            let c = stage.state_variable;
            let pushed = series.push(SvfCoefficients {
                d: narrow(c.d),
                a2: narrow(c.a2),
                a3: narrow(c.a3),
                m0: narrow(c.m0),
                m1: narrow(c.m1),
                m2: narrow(c.m2),
            });
            debug_assert!(pushed.is_ok(), "the caller checked the room");
        }
    }
}

/// An upper bound on the l1 norm of the impulse response of one section: `(|b0| + |b1| + |b2|)`
/// times the l1 bound of the all-pole part, which is `min((1 - r)^-2, K / (1 - r))` for `r` its
/// slowest pole and `K = 2r / |p1 - p2|` (the all-pole response is at most `min(n + 1, K) r^n`).
/// `None` for a pole on or outside the unit circle, or a NaN, which has no bound.
fn section_l1(c: &SecondOrder) -> Option<f64> {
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

    /// Returns how long the filter still sounds after the input stops, down to `floor` of the
    /// input's peak.
    ///
    /// The figure is a bound: it is never short, for any input. It is worked out from the poles
    /// without running the filter, and is under 3 times the true ring-out up to 32 Butterworth
    /// sections. It is not the longest of the sections' tails, nor their sum.
    ///
    /// [`Tail::Unbounded`] is returned if a pole is not inside the unit circle, or if `floor` is
    /// not a finite level under 0 dB.
    ///
    /// # Real-time use
    ///
    /// It does not allocate, but it is not free. Call it when the design changes, not on every
    /// block.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::Lti;
    /// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
    /// use tutti_units::{Db, Hz, SampleRate, Tail};
    ///
    /// let sos = Butterworth::new(FilterType::LowPass, Order::new(2).unwrap())
    ///     .design(Hz::new(1_000.0), SampleRate::HZ_48000)
    ///     .unwrap();
    /// let Tail::Finite(short) = sos.tail(Db::new(-40.0)) else { panic!() };
    /// let Tail::Finite(long) = sos.tail(Db::new(-120.0)) else { panic!() };
    /// assert!(long > short);
    /// ```
    fn tail(&self, floor: Db) -> Tail {
        // The bound is of the product of the sections' weights (`cascade_tail`), a Chernoff bound
        // worked out in closed form: its slack is about `ln(e n)` time constants for `n` sections
        // of one pole.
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
    pub(crate) direct: SecondOrder,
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
