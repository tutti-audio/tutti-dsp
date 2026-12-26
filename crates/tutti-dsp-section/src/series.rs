use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Real, Tail};

use crate::cascade::{largest_radius, product_head, product_weight};
use crate::{Section, SectionStates, cascade_tail};

/// Filters run one after another, up to a number chosen at run time.
///
/// The output of each is the input of the next, so their effects multiply. Two low-passes in a row
/// fall twice as steeply. A series of none passes its input unchanged.
///
/// Use [`Cascade`](crate::Cascade) if the number is known when you write the code. Use a
/// [`SeriesFilter`](crate::SeriesFilter) to run a series over blocks.
///
/// # Examples
///
/// A high-pass and a low-pass in series keep a band:
///
/// ```
/// use tutti_dsp_section::{FirstOrder, Series};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut band = Series::<FirstOrder<f64>>::with_capacity(2);
/// assert!(band.push(FirstOrder::highpass(Hz::new(200.0), rate)?).is_ok());
/// assert!(band.push(FirstOrder::lowpass(Hz::new(2_000.0), rate)?).is_ok());
/// assert_eq!(band.len(), 2);
/// // There is no room for a third: it comes back.
/// assert_eq!(band.push(FirstOrder::IDENTITY), Err(FirstOrder::IDENTITY));
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Memory
///
/// [`with_capacity`](Self::with_capacity) allocates the room. Nothing after that allocates:
/// [`push`](Self::push) past the room is refused, and [`clear`](Self::clear) keeps it.
///
/// # Serde
///
/// With the `serde` feature a series saves as the list of its sections, first to last. It loads
/// with room for exactly those, each through its own checks.
#[derive(Clone, Debug)]
pub struct Series<S> {
    /// The room. The places from `len` on hold [`Section::IDENTITY`].
    sections: Box<[S]>,
    len: usize,
}

impl<S: Section> Series<S> {
    /// Creates a series of no sections with room for `capacity`.
    ///
    /// This allocates, so call it during setup and not in an audio callback.
    ///
    /// See [`Series`] for an example.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            sections: vec![S::IDENTITY; capacity].into_boxed_slice(),
            len: 0,
        }
    }

    /// Returns the number of sections there is room for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.sections.len()
    }

    /// Adds `section` after the others.
    ///
    /// # Errors
    ///
    /// Returns the section back if the series is full.
    ///
    /// See [`Series`] for an example.
    pub fn push(&mut self, section: S) -> Result<(), S> {
        match self.sections.get_mut(self.len) {
            Some(place) => {
                *place = section;
                self.len += 1;
                Ok(())
            }
            None => Err(section),
        }
    }

    /// Removes every section and keeps the room.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{FirstOrder, Series};
    ///
    /// let mut series = Series::with_capacity(3);
    /// assert!(series.push(FirstOrder::<f64>::IDENTITY).is_ok());
    /// series.clear();
    /// assert_eq!((series.len(), series.capacity()), (0, 3));
    /// ```
    pub fn clear(&mut self) {
        self.sections.fill(S::IDENTITY);
        self.len = 0;
    }

    /// Takes the sections of `from`, which has no more of them than this series has room for.
    pub(crate) fn assign(&mut self, from: &Self) {
        self.clear();
        self.sections[..from.len].copy_from_slice(from.as_slice());
        self.len = from.len;
    }

    /// Sets the count of sections after [`places_mut`](Self::places_mut) has written them.
    pub(crate) fn set_len(&mut self, len: usize) {
        self.len = len;
    }

    /// Every place, the unused ones included. They must stay the identity.
    pub(crate) fn places_mut(&mut self) -> &mut [S] {
        &mut self.sections
    }

    /// The section at `place`, the identity past the length and the room.
    #[inline]
    pub(crate) fn place(&self, place: usize) -> S {
        self.sections.get(place).copied().unwrap_or(S::IDENTITY)
    }

    /// Filters one sample through every section, with one state per section from the front of
    /// `states`.
    ///
    /// States past the last section are set to zero, so a series that grows again starts its new
    /// sections from silence.
    ///
    /// # Panics
    ///
    /// Panics if `states` is shorter than the series.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{FirstOrder, FirstOrderState, Series};
    ///
    /// let mut twice = Series::with_capacity(2);
    /// let half = FirstOrder { b0: 0.5, b1: 0.0, a1: 0.0 };
    /// assert!(twice.push(half).is_ok() && twice.push(half).is_ok());
    /// let mut states = [FirstOrderState::<f64>::default(); 2];
    /// assert_eq!(twice.tick(&mut states, 1.0), 0.25);
    /// ```
    #[inline]
    pub fn tick(&self, states: &mut [S::State], x: S::Sample) -> S::Sample {
        let (run, rest) = states.split_at_mut(self.len);
        rest.fill(S::State::default());
        tick_through::<S, S::Sample>(self.as_slice(), run, x)
    }

    /// Returns how long the series keeps sounding after its input stops: [`cascade_tail`] of its
    /// sections.
    ///
    /// The result is safe but generous: up to 3 times the real ring-out for a Butterworth cascade
    /// up to order 16, and 9 times for 31 third-octave bells of 12 dB.
    ///
    /// See [`cascade_tail`] for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        cascade_tail(self.as_slice(), floor)
    }

    /// Returns the largest pole magnitude of the sections, or NaN if one of them is NaN.
    #[must_use]
    pub fn radius(&self) -> f64 {
        largest_radius(self.as_slice())
    }

    /// Returns the product of the sections' [`weight`](Section::weight)s, which bounds that of the
    /// series.
    ///
    /// See [`Decay::rational`](crate::Decay::rational) for an example of a weight.
    #[must_use]
    pub fn weight(&self, s: f64) -> f64 {
        product_weight(self.as_slice(), s)
    }

    /// Returns the product of the sections' [`head`](Section::head)s.
    #[must_use]
    pub fn head(&self) -> f64 {
        product_head(self.as_slice())
    }
}

/// `x` through `sections` in order, with their states.
#[inline]
pub(crate) fn tick_through<S: Section, A: Real>(
    sections: &[S],
    states: &mut [S::State],
    x: S::Sample,
) -> S::Sample {
    let mut y = x;
    for (section, state) in sections.iter().zip(states) {
        y = section.tick_for::<A>(state, y);
    }
    y
}

impl<S> Series<S> {
    /// Returns the sections in order, first to last.
    #[must_use]
    pub fn as_slice(&self) -> &[S] {
        &self.sections[..self.len]
    }

    /// Returns the number of sections.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if there are no sections.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<S: PartialEq> PartialEq for Series<S> {
    /// Equal sections, whatever the room.
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<S> AsRef<[S]> for Series<S> {
    fn as_ref(&self) -> &[S] {
        self.as_slice()
    }
}

impl<'a, S> IntoIterator for &'a Series<S> {
    type Item = &'a S;
    type IntoIter = core::slice::Iter<'a, S>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Filters fed the same input, with their outputs added together, up to `MAX` of them.
///
/// Several resonators side by side give the ringing tones of a bell or a bar. A parallel of none
/// outputs silence.
///
/// It is `Copy` and a [`Section`], so a [`Filter`](crate::Filter) can run it. A [`Ramp`] can glide
/// between two parallels of the same size. Two of different sizes do not blend: the new one takes
/// over when the glide ends.
///
/// A place with no section keeps no state: processing a sample clears it.
///
/// # Examples
///
/// Two ringing tones at once:
///
/// ```
/// use tutti_dsp_section::{Parallel, SecondOrder};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut bell = Parallel::<SecondOrder, 4>::new();
/// assert!(bell.push(SecondOrder::resonator(Hz::new(220.0), 0.999, rate)?).is_ok());
/// assert!(bell.push(SecondOrder::resonator(Hz::new(331.0), 0.998, rate)?).is_ok());
/// assert_eq!(bell.len(), 2);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Serde
///
/// With the `serde` feature it saves as the list of its sections. Loading refuses a list longer
/// than `MAX`.
///
/// # Background
///
/// Julius O. Smith, *Introduction to Digital Filters*; the split into one section per tone follows
/// his *Physical Audio Signal Processing*.
///
/// [`Ramp`]: tutti_dsp_interpolation::Ramp
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parallel<S, const MAX: usize> {
    sections: [S; MAX],
    len: usize,
}

impl<S: Section, const MAX: usize> Parallel<S, MAX> {
    /// A parallel of no places cannot hold the identity section that passes the input, so
    /// building one does not compile.
    const NOT_EMPTY: () = assert!(MAX > 0, "a Parallel needs room for at least one section");

    /// Creates a parallel of no sections.
    ///
    /// `MAX` must be at least 1. Zero does not compile:
    ///
    /// ```compile_fail
    /// use tutti_dsp_section::{FirstOrder, Parallel};
    /// let _ = Parallel::<FirstOrder<f32>, 0>::new();
    /// ```
    ///
    /// See [`Parallel`] for an example.
    #[must_use]
    pub const fn new() -> Self {
        let () = Self::NOT_EMPTY;
        Self {
            sections: [S::IDENTITY; MAX],
            len: 0,
        }
    }

    /// Adds `section` to the sum.
    ///
    /// # Errors
    ///
    /// Returns the section back if there are already `MAX`.
    ///
    /// # Examples
    ///
    /// The outputs of two halves add up:
    ///
    /// ```
    /// use tutti_dsp_section::{FirstOrder, Parallel, Section};
    ///
    /// let half = FirstOrder { b0: 0.5_f64, b1: 0.0, a1: 0.0 };
    /// let mut both = Parallel::<_, 2>::new();
    /// assert!(both.push(half).is_ok() && both.push(half).is_ok());
    /// assert_eq!(both.push(half), Err(half));
    /// assert_eq!(both.tick(&mut Default::default(), 3.0), 3.0);
    /// ```
    pub fn push(&mut self, section: S) -> Result<(), S> {
        match self.sections.get_mut(self.len) {
            Some(place) => {
                *place = section;
                self.len += 1;
                Ok(())
            }
            None => Err(section),
        }
    }

    /// Returns the sections, in the order they were added.
    #[must_use]
    pub fn as_slice(&self) -> &[S] {
        &self.sections[..self.len]
    }

    /// Returns the number of sections.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if there are no sections.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<S, const MAX: usize> AsRef<[S]> for Parallel<S, MAX> {
    fn as_ref(&self) -> &[S] {
        &self.sections[..self.len]
    }
}

impl<'a, S, const MAX: usize> IntoIterator for &'a Parallel<S, MAX> {
    type Item = &'a S;
    type IntoIter = core::slice::Iter<'a, S>;

    fn into_iter(self) -> Self::IntoIter {
        self.sections[..self.len].iter()
    }
}

impl<S: Section, const MAX: usize> Default for Parallel<S, MAX> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Section, const MAX: usize> Lerp for Parallel<S, MAX> {
    /// Each section blended with its counterpart when both have the same number of sections;
    /// otherwise `self` until the ramp ends, then `to`.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        if self.len != to.len {
            return if k >= n { *to } else { *self };
        }
        let mut sections = self.sections;
        for ((out, a), b) in sections
            .iter_mut()
            .zip(&self.sections)
            .zip(&to.sections)
            .take(self.len)
        {
            *out = a.lerp(b, k, n);
        }
        Self {
            sections,
            len: self.len,
        }
    }

    /// The sum of the distances of the sections, a section the shorter parallel lacks being the
    /// identity.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        self.sections
            .iter()
            .zip(&to.sections)
            .take(self.len.max(to.len))
            .map(|(a, b)| a.distance(b))
            .sum()
    }
}

impl<S: Section, const MAX: usize> Section for Parallel<S, MAX> {
    type Sample = S::Sample;
    type State = SectionStates<S::State, MAX>;
    /// One identity section: the output is the input.
    const IDENTITY: Self = {
        let () = Self::NOT_EMPTY;
        Self {
            sections: [S::IDENTITY; MAX],
            len: 1,
        }
    };

    #[inline]
    fn tick(&self, state: &mut Self::State, x: S::Sample) -> S::Sample {
        self.tick_for::<S::Sample>(state, x)
    }

    #[inline]
    fn tick_for<A: Real>(&self, state: &mut Self::State, x: S::Sample) -> S::Sample {
        let mut sum = <S::Sample as Real>::ZERO;
        for (section, state) in self.as_slice().iter().zip(&mut state.0) {
            sum += section.tick_for::<A>(state, x);
        }
        state.clear_from(self.len);
        sum
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(S::is_finite)
    }

    /// The longest of the sections' tails at a share of `floor`: the sections' responses add, so
    /// each takes `floor` over their count and what is left past the longest is under `floor` in
    /// all.
    fn tail(&self, floor: Db) -> Tail {
        let count = self.len.max(1) as f64;
        let share =
            Db::new(floor.get() - 20.0 * <f64 as Real>::ln(count) / core::f64::consts::LN_10);
        self.as_slice()
            .iter()
            .fold(Tail::None, |tail, section| tail.max(section.tail(share)))
    }

    fn radius(&self) -> f64 {
        largest_radius(self.as_slice())
    }

    fn weight(&self, s: f64) -> f64 {
        self.as_slice()
            .iter()
            .map(|section| section.weight(s))
            .sum()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.as_slice()
            .iter()
            .zip(&state.0)
            .map(|(section, state)| section.state_weight(state, s))
            .sum()
    }

    /// As [`tail`](Section::tail): each section under its share of the level, by its own figure.
    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        let share = level / self.len.max(1) as f64;
        self.as_slice()
            .iter()
            .zip(&state.0)
            .fold(Tail::None, |tail, (section, state)| {
                tail.max(section.state_tail(state, share))
            })
    }
}

/// Reads the saved sections: at most `MAX`, each already checked by its own `Deserialize`.
#[cfg(feature = "serde")]
fn read_sections<'de, S, D, const MAX: usize>(
    deserializer: D,
) -> Result<alloc::vec::Vec<S>, D::Error>
where
    S: serde::Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    let sections = <alloc::vec::Vec<S> as serde::Deserialize>::deserialize(deserializer)?;
    if sections.len() > MAX {
        return Err(serde::de::Error::invalid_length(
            sections.len(),
            &"at most `MAX` sections",
        ));
    }
    Ok(sections)
}

#[cfg(feature = "serde")]
impl<S: serde::Serialize> serde::Serialize for Series<S> {
    fn serialize<Z: serde::Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, S: Section + serde::Deserialize<'de>> serde::Deserialize<'de> for Series<S> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let sections = <alloc::vec::Vec<S> as serde::Deserialize>::deserialize(deserializer)?;
        Ok(Self {
            len: sections.len(),
            sections: sections.into_boxed_slice(),
        })
    }
}

#[cfg(feature = "serde")]
impl<S: Section + serde::Serialize, const MAX: usize> serde::Serialize for Parallel<S, MAX> {
    fn serialize<Z: serde::Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, S: Section + serde::Deserialize<'de>, const MAX: usize> serde::Deserialize<'de>
    for Parallel<S, MAX>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut parallel = Self::new();
        for section in read_sections::<S, D, MAX>(deserializer)? {
            // The length was checked against `MAX`, so every push fits.
            let _ = parallel.push(section);
        }
        Ok(parallel)
    }
}

#[cfg(test)]
mod tests;
