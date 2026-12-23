use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Real, Tail};

use crate::decay::{chernoff, frames_to_tail};
use crate::{Section, SectionStates};

/// The largest radius of `sections`, not a number if one is.
fn largest_radius<S: Section>(sections: &[S]) -> f64 {
    sections.iter().fold(0.0, |largest, section| {
        let radius = section.radius();
        if largest.is_nan() || radius.is_nan() {
            f64::NAN
        } else {
            <f64 as Real>::max(largest, radius)
        }
    })
}

/// Up to `MAX` sections run one after another: the output of each is the input of the next
/// (after Julius O. Smith, *Introduction to Digital Filters*).
/// The transfer function is the product of the sections', and the tail is that of the product's
/// weight (see [`Section::tail`]). A series of none passes its input unchanged.
///
/// The sections are stored inline, so a `Series` is `Copy` and a [`Ramp`] can carry it. The
/// unused places hold [`Section::IDENTITY`], so blending a series with one of more sections
/// brings the extra sections in from the identity and the blend is as smooth as the sections'.
///
/// A section past the series' length keeps no state: a frame of a shorter series silences the
/// states of the places it does not run, so a series that grows again brings its new sections in
/// from silence and not from what they last stored.
///
/// [`Ramp`]: tutti_dsp_interpolation::Ramp
///
/// # Examples
///
/// A highpass and a lowpass in series pass a band:
///
/// ```
/// use tutti_dsp_section::{FirstOrder, Series};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut band = Series::<FirstOrder<f64>, 2>::new();
/// band.push(FirstOrder::highpass(Hz::new(200.0), rate).unwrap()).unwrap();
/// band.push(FirstOrder::lowpass(Hz::new(2_000.0), rate).unwrap()).unwrap();
/// assert_eq!(band.len(), 2);
/// // A third section does not fit; it comes back.
/// assert!(band.push(FirstOrder::IDENTITY).is_err());
/// ```
///
/// # Serde
///
/// With the `serde` feature a series saves as the sequence of its sections, first to last, and is read
/// back refusing a sequence longer than `MAX`. Each section is read through its own checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Series<S, const MAX: usize> {
    sections: [S; MAX],
    len: usize,
}

impl<S: Section, const MAX: usize> Series<S, MAX> {
    /// A series of no places holds nothing: building one does not compile.
    const NOT_EMPTY: () = assert!(MAX > 0, "a Series needs room for at least one section");

    /// A series of no sections.
    ///
    /// `MAX` is 1 or more: a series of `MAX = 0` is refused when it is built, at compile time.
    ///
    /// ```compile_fail
    /// use tutti_dsp_section::{FirstOrder, Series};
    /// let _ = Series::<FirstOrder<f32>, 0>::new();
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        let () = Self::NOT_EMPTY;
        Self {
            sections: [S::IDENTITY; MAX],
            len: 0,
        }
    }

    /// Appends `section` after the others.
    ///
    /// # Errors
    ///
    /// Returns the section back as `Err(section)` if the series already holds `MAX` sections.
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

    /// The sections in order, first to last.
    #[must_use]
    pub fn as_slice(&self) -> &[S] {
        &self.sections[..self.len]
    }

    /// The number of sections.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no sections.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<S, const MAX: usize> AsRef<[S]> for Series<S, MAX> {
    fn as_ref(&self) -> &[S] {
        &self.sections[..self.len]
    }
}

impl<'a, S, const MAX: usize> IntoIterator for &'a Series<S, MAX> {
    type Item = &'a S;
    type IntoIter = core::slice::Iter<'a, S>;

    fn into_iter(self) -> Self::IntoIter {
        self.sections[..self.len].iter()
    }
}

impl<S: Section, const MAX: usize> Default for Series<S, MAX> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Section, const MAX: usize> Lerp for Series<S, MAX> {
    /// Each section blended with its counterpart; a section the shorter series lacks is the
    /// identity.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        if k >= n {
            return *to;
        }
        if k == 0 {
            return *self;
        }
        let len = self.len.max(to.len);
        let mut sections = [S::IDENTITY; MAX];
        for ((out, a), b) in sections
            .iter_mut()
            .zip(&self.sections)
            .zip(&to.sections)
            .take(len)
        {
            *out = a.lerp(b, k, n);
        }
        Self { sections, len }
    }

    /// The sum of the distances of the sections, a section the shorter series lacks being the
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

impl<S: Section, const MAX: usize> Section for Series<S, MAX> {
    type Sample = S::Sample;
    type State = SectionStates<S::State, MAX>;
    const IDENTITY: Self = Self::new();

    #[inline]
    fn tick(&self, state: &mut Self::State, x: S::Sample) -> S::Sample {
        let mut y = x;
        for (section, state) in self.as_slice().iter().zip(&mut state.0) {
            y = section.tick(state, y);
        }
        state.clear_from(self.len);
        y
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(S::is_finite)
    }

    /// The frame past which the cascade's output is under `floor` of the input's peak: the least of
    /// the circles' figures of the weight `W(s) = prod W_k(s)` (see [`Decay`](crate::Decay)): `s^-(N + 1) W(s)
    /// <= floor` for every `s >= 1` below `1 / radius` bounds `sum_{n > N} |h[n]|`. One section is its
    /// own tail. The weight is taken less the cascade's [`head`](Section::head): the sum from frame 1 on
    /// is the weighted sum less `|h[0]|`, so a cascade of sections that cancel to a flat response has no
    /// tail.
    ///
    /// The figure is longer than the cascade's ring-out by the weight's slack: the product of the
    /// sections' sums of `|h|` (the cascade's own sum is at most that), and about `ln(e N)` time constants
    /// for each pole of the slowest cluster. A cascade of sections that boost (the 31 bands of a graphic
    /// equalizer at +12 dB) has a figure far past its ring-out, because the product of their sums of
    /// `|h|` is far past the sum of the cascade.
    ///
    /// # Real-time
    ///
    /// Closed form with no loop over frames: 42 evaluations of every section's weight, about 1.3
    /// microseconds a section in release (41 microseconds for 31 sections). A [`Filter`](crate::Filter)
    /// keeps the answer until its target or the floor changes.
    fn tail(&self, floor: Db) -> Tail {
        match self.as_slice() {
            [] => Tail::None,
            [only] => only.tail(floor),
            _ => {
                let amplitude = floor.to_amplitude().get();
                let radius = self.radius();
                if amplitude.is_nan() || amplitude <= 0.0 || radius.is_nan() || radius >= 1.0 {
                    return Tail::Unbounded;
                }
                // The sum of `|h|` from frame 1 on is the weighted sum less `|h[0]|`.
                let head = self.head();
                frames_to_tail(chernoff(radius, amplitude, |s| {
                    <f64 as Real>::max(self.weight(s) - head, 0.0)
                }))
            }
        }
    }

    fn radius(&self) -> f64 {
        largest_radius(self.as_slice())
    }

    fn weight(&self, s: f64) -> f64 {
        self.as_slice()
            .iter()
            .map(|section| section.weight(s))
            .product()
    }

    fn head(&self) -> f64 {
        self.as_slice().iter().map(Section::head).product()
    }
}

/// Up to `MAX` sections fed the same input, their outputs summed (after Julius O. Smith, *Introduction
/// to Digital Filters*; the modal expansion is after his *Physical Audio Signal Processing*). The transfer function is the sum of the sections', and the tail is
/// the longest. A parallel of none outputs silence.
///
/// The sections are stored inline, so a `Parallel` is `Copy` and a [`Ramp`] can carry it. Blending
/// two parallels of the same number of sections blends each pair; two of different numbers do not
/// blend, and the new number takes effect when the ramp ends. A section past the length keeps no
/// state: a frame silences the states of the places it does not run.
///
/// [`Ramp`]: tutti_dsp_interpolation::Ramp
///
/// # Examples
///
/// Two resonators summed:
///
/// ```
/// use tutti_dsp_section::{Parallel, SecondOrder};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut modes = Parallel::<SecondOrder<f32>, 4>::new();
/// modes.push(SecondOrder::resonator(Hz::new(220.0), 0.999, rate).unwrap()).unwrap();
/// modes.push(SecondOrder::resonator(Hz::new(331.0), 0.998, rate).unwrap()).unwrap();
/// assert_eq!(modes.len(), 2);
/// ```
///
/// # Serde
///
/// With the `serde` feature a parallel saves as the sequence of its sections, first to last, and is read
/// back refusing a sequence longer than `MAX`. Each section is read through its own checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parallel<S, const MAX: usize> {
    sections: [S; MAX],
    len: usize,
}

impl<S: Section, const MAX: usize> Parallel<S, MAX> {
    /// A parallel of no places cannot hold the identity section that passes the input, so
    /// building one does not compile.
    const NOT_EMPTY: () = assert!(MAX > 0, "a Parallel needs room for at least one section");

    /// A parallel of no sections.
    ///
    /// `MAX` is 1 or more: a parallel of `MAX = 0` is refused when it is built, at compile time.
    ///
    /// ```compile_fail
    /// use tutti_dsp_section::{FirstOrder, Parallel};
    /// let _ = Parallel::<FirstOrder<f32>, 0>::new();
    /// ```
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
    /// Returns the section back as `Err(section)` if the parallel already holds `MAX` sections.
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

    /// The sections, in the order they were added.
    #[must_use]
    pub fn as_slice(&self) -> &[S] {
        &self.sections[..self.len]
    }

    /// The number of sections.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no sections.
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
        let mut sum = <S::Sample as tutti_units::Real>::ZERO;
        for (section, state) in self.as_slice().iter().zip(&mut state.0) {
            sum += section.tick(state, x);
        }
        state.clear_from(self.len);
        sum
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(S::is_finite)
    }

    /// The longest of the sections' tails at a share of `floor`: the sections' responses add, so each
    /// takes `floor` over their count and what is left past the longest is under `floor` in all.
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
impl<S: Section + serde::Serialize, const MAX: usize> serde::Serialize for Series<S, MAX> {
    fn serialize<Z: serde::Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, S: Section + serde::Deserialize<'de>, const MAX: usize> serde::Deserialize<'de>
    for Series<S, MAX>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut series = Self::new();
        for section in read_sections::<S, D, MAX>(deserializer)? {
            // The length was checked against `MAX`, so every push fits.
            let _ = series.push(section);
        }
        Ok(series)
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
