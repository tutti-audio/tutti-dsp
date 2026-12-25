use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Real, Tail};

use crate::decay::{bound_tail, chernoff, frames_to_tail};
use crate::{Section, SectionStates};

/// The largest radius of `sections`, not a number if one is.
pub(crate) fn largest_radius<S: Section>(sections: &[S]) -> f64 {
    sections.iter().fold(0.0, |largest, section| {
        let radius = section.radius();
        if largest.is_nan() || radius.is_nan() {
            f64::NAN
        } else {
            <f64 as Real>::max(largest, radius)
        }
    })
}

/// The bound of the weight of `sections` in cascade: the product of theirs.
pub(crate) fn product_weight<S: Section>(sections: &[S], s: f64) -> f64 {
    sections.iter().map(|section| section.weight(s)).product()
}

/// The lower bound of `|h[0]|` of `sections` in cascade: the product of theirs.
pub(crate) fn product_head<S: Section>(sections: &[S]) -> f64 {
    sections.iter().map(Section::head).product()
}

/// How long the cascade of `sections`, one after another, rings after its input stops: what
/// [`Section::tail`] states for one section, for the product of their transfer functions. It is what
/// a [`Cascade`] and a [`Series`](crate::Series) report, for sections a caller keeps in a slice of
/// its own. No sections have [`Tail::None`], and one section its own tail.
///
/// The figure is the least of the circles' figures of the weight `W(s) = prod W_k(s)` (see
/// [`Decay`](crate::Decay)): `s^-(N + 1) W(s) <= floor` for every `s >= 1` below `1 / radius` bounds
/// `sum_{n > N} |h[n]|`. The weight is taken less the cascade's [`head`](Section::head): the sum
/// from frame 1 on is the weighted sum less `|h[0]|`, so a cascade of sections that cancel to a flat
/// response has no tail.
///
/// The figure is longer than the cascade's ring-out by the weight's slack: the product of the
/// sections' sums of `|h|` (the cascade's own sum is at most that), and about `ln(e N)` time constants
/// for each pole of the slowest cluster. A cascade of sections that boost (the 31 bands of a graphic
/// equalizer at +12 dB) has a figure far past its ring-out, because the product of their sums of
/// `|h|` is far past the sum of the cascade.
///
/// # Real-time
///
/// Closed form with no loop over frames and no allocation: 42 evaluations of every section's weight,
/// about 1.3 microseconds a section in release (41 microseconds for 31 sections).
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{FirstOrder, Section, cascade_tail};
/// use tutti_units::{Db, Hz, SampleRate, Tail};
///
/// let lowpass = FirstOrder::<f64>::lowpass(Hz::new(100.0), SampleRate::HZ_48000).unwrap();
/// let floor = Db::new(-60.0);
/// assert_eq!(cascade_tail(&[lowpass], floor), lowpass.tail(floor));
/// assert_eq!(cascade_tail::<FirstOrder<f64>>(&[], floor), Tail::None);
/// ```
#[must_use]
pub fn cascade_tail<S: Section>(sections: &[S], floor: Db) -> Tail {
    match sections {
        [] => Tail::None,
        [only] => only.tail(floor),
        _ => {
            if has_no_bound(sections) {
                return Tail::Unknown;
            }
            let amplitude = floor.to_amplitude().get();
            let radius = largest_radius(sections);
            if amplitude.is_nan() || amplitude <= 0.0 || radius.is_nan() || radius >= 1.0 {
                return Tail::Unbounded;
            }
            // The sum of `|h|` from frame 1 on is the weighted sum less `|h[0]|`.
            let head = product_head(sections);
            frames_to_tail(chernoff(radius, amplitude, |s| {
                <f64 as Real>::max(product_weight(sections, s) - head, 0.0)
            }))
        }
    }
}

/// Exactly `N` sections run one after another: the output of each is the input of the next (after
/// Julius O. Smith, *Introduction to Digital Filters*). It is the cascade whose count the theory
/// fixes (the two stages of a weighting filter, the chains of a phase network): it is `Copy`, a
/// [`Section`] a [`Filter`](crate::Filter) runs, and every section always runs. A cascade whose count
/// is chosen at run time is a [`Series`](crate::Series).
///
/// # Examples
///
/// A highpass and a lowpass in series pass a band:
///
/// ```
/// use tutti_dsp_section::{Cascade, FirstOrder};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let band = Cascade::new([
///     FirstOrder::<f64>::highpass(Hz::new(200.0), rate).unwrap(),
///     FirstOrder::lowpass(Hz::new(2_000.0), rate).unwrap(),
/// ]);
/// assert_eq!(band.as_slice().len(), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cascade<S, const N: usize>([S; N]);

impl<S, const N: usize> Cascade<S, N> {
    /// The cascade of `sections`, first to last.
    #[must_use]
    pub const fn new(sections: [S; N]) -> Self {
        Self(sections)
    }

    /// The sections in order, first to last.
    #[must_use]
    pub const fn as_slice(&self) -> &[S] {
        &self.0
    }
}

impl<S, const N: usize> From<[S; N]> for Cascade<S, N> {
    fn from(sections: [S; N]) -> Self {
        Self(sections)
    }
}

impl<S: Section, const N: usize> Default for Cascade<S, N> {
    /// Every section the identity.
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl<S: Section, const N: usize> Lerp for Cascade<S, N> {
    /// Each section blended with its counterpart.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        if k >= n {
            return *to;
        }
        if k == 0 {
            return *self;
        }
        Self(core::array::from_fn(|i| self.0[i].lerp(&to.0[i], k, n)))
    }

    /// The sum of the distances of the sections.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        self.0.iter().zip(&to.0).map(|(a, b)| a.distance(b)).sum()
    }
}

/// Whether a section states no weight, so that no figure of a cascade it is in is known. Asked of
/// each, not of their product, which a weight of 0 beside an infinite one also makes a NaN, and
/// before the floor under `max`, which drops a NaN.
fn has_no_bound<S: Section>(sections: &[S]) -> bool {
    sections.iter().any(|section| section.weight(1.0).is_nan())
}

/// [`Section::state_tail`] of the sections of a cascade from the states of each.
pub(crate) fn cascade_state_tail<S: Section>(
    sections: &[S],
    states: &[S::State],
    level: f64,
) -> Tail {
    bound_tail(largest_radius(sections), level, |s| {
        cascade_state_weight(sections, states, s)
    })
}

/// [`Section::state_weight`] of the sections of a cascade from the states of each: what a section's
/// state gives passes through every section after it, and each state adds its own.
pub(crate) fn cascade_state_weight<S: Section>(sections: &[S], states: &[S::State], s: f64) -> f64 {
    sections
        .iter()
        .zip(states)
        .fold(0.0, |sum, (section, state)| {
            sum * section.weight(s) + section.state_weight(state, s)
        })
}

impl<S: Section, const N: usize> Section for Cascade<S, N> {
    type Sample = S::Sample;
    type State = SectionStates<S::State, N>;
    const IDENTITY: Self = Self([S::IDENTITY; N]);

    #[inline]
    fn tick(&self, state: &mut Self::State, x: S::Sample) -> S::Sample {
        self.tick_for::<S::Sample>(state, x)
    }

    #[inline]
    fn tick_for<A: Real>(&self, state: &mut Self::State, x: S::Sample) -> S::Sample {
        let mut y = x;
        for (section, state) in self.0.iter().zip(&mut state.0) {
            y = section.tick_for::<A>(state, y);
        }
        y
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(S::is_finite)
    }

    /// [`cascade_tail`] of the sections.
    fn tail(&self, floor: Db) -> Tail {
        cascade_tail(&self.0, floor)
    }

    fn radius(&self) -> f64 {
        largest_radius(&self.0)
    }

    fn weight(&self, s: f64) -> f64 {
        product_weight(&self.0, s)
    }

    fn head(&self) -> f64 {
        product_head(&self.0)
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        cascade_state_weight(&self.0, &state.0, s)
    }
}
