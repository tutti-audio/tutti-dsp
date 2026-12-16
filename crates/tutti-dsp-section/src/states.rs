//! [`SectionStates`], the delayed words of every section of a [`Series`](crate::Series) or a
//! [`Parallel`](crate::Parallel) on one channel.

use core::fmt;

/// The state of `MAX` sections on one channel: one state of the section type per section,
/// silent when built. A [`Series`](crate::Series) or a [`Parallel`](crate::Parallel) with fewer
/// than `MAX` sections leaves the rest silent.
#[derive(Clone, Copy, PartialEq)]
pub struct SectionStates<T, const MAX: usize>(pub(crate) [T; MAX]);

impl<T: Default, const MAX: usize> SectionStates<T, MAX> {
    /// Silences the states from place `len` on: the places a shorter series or parallel does not
    /// run.
    #[inline]
    pub(crate) fn clear_from(&mut self, len: usize) {
        for state in self.0.iter_mut().skip(len) {
            *state = T::default();
        }
    }
}

impl<T: Copy + Default, const MAX: usize> Default for SectionStates<T, MAX> {
    fn default() -> Self {
        Self([T::default(); MAX])
    }
}

impl<T: fmt::Debug, const MAX: usize> fmt::Debug for SectionStates<T, MAX> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.0.iter()).finish()
    }
}
