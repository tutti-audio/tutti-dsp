//! [`Section`], the one trait generic code over the filter sections needs.

use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Real, Tail};

/// A filter section: coefficients that run one frame of a recurrence over a small state, as in
/// Julius O. Smith, *Introduction to Digital Filters*, "Implementation Structures".
///
/// A section is pure data. Its [`State`](Self::State) is one value per channel, built on the
/// control side, and [`tick`](Self::tick) is a pure function of the coefficients, the state and
/// the input frame: it allocates nothing and has no dynamic dispatch. The coefficients are
/// [`Lerp`], so a [`Ramp`](tutti_dsp_interpolation::Ramp) can carry a section from one design to
/// the next (Smith, "Linear Time-Varying Filters").
///
/// The trait exists only because [`Filter`](crate::Filter), [`Series`](crate::Series) and
/// [`Parallel`](crate::Parallel) are generic over the sections. Code that names one section
/// calls its own `tick`.
pub trait Section: Copy + Lerp {
    /// The float the section computes in.
    type Sample: Real;

    /// The memory of one channel: its delayed words.
    type State: Copy + Default + core::fmt::Debug;

    /// The section that passes its input unchanged: `H(z) = 1`. A [`Series`](crate::Series) pads
    /// with it, so a change in the number of sections blends.
    const IDENTITY: Self;

    /// Runs one frame: returns the output for the input `x` and moves `state` on by one frame.
    fn tick(&self, state: &mut Self::State, x: Self::Sample) -> Self::Sample;

    /// Whether every word of `state` is a finite number. A [`Filter`](crate::Filter) resets a
    /// channel whose state is not, after the block that wrote it.
    fn is_finite(state: &Self::State) -> bool;

    /// How long the section rings after its input stops, until it is `floor` below what it
    /// carried; [`Tail::Unbounded`] when its slowest pole is on or outside the unit circle.
    fn tail(&self, floor: Db) -> Tail;
}
