//! The channels of a buffer in groups of a size fixed at compile time.
//!
//! A recursion carries its state from one frame to the next, so one channel takes its frames one
//! after another, at the latency of the arithmetic. The channels are independent: a group of them
//! takes each frame together, and the compiler overlaps their arithmetic.

use core::array::from_fn;
use tutti_buffers::{Float, PlanesMut};

/// The work of one group of channels on a buffer in place.
pub(crate) trait Group<A> {
    /// Runs channels `first..first + N`, whose planes are `planes`.
    fn group<const N: usize>(&mut self, first: usize, planes: [&mut [A]; N]);
}

/// Hands every channel of `signal` to `work`, in groups of four, then of two, then one.
#[inline]
pub(crate) fn in_groups<A: Float>(signal: &mut PlanesMut<'_, A>, work: &mut impl Group<A>) {
    let width = signal.channels().count();
    let mut planes = signal.iter_mut();
    // `planes` yields `width` planes and the sizes below add up to `width`.
    let mut next = || planes.next().unwrap_or_default();
    let mut first = 0;
    while width - first >= 4 {
        work.group::<4>(first, from_fn(|_| next()));
        first += 4;
    }
    if width - first >= 2 {
        work.group::<2>(first, from_fn(|_| next()));
        first += 2;
    }
    if first < width {
        work.group::<1>(first, from_fn(|_| next()));
    }
}

#[cfg(test)]
mod tests;
