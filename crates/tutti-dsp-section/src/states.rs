//! [`SectionStates`], the stored values of every section of a [`Series`](crate::Series) or a
//! [`Parallel`](crate::Parallel) on one channel.

/// The state of `MAX` sections for one channel: one state of the section type per section. You do
/// not create one; `Default` is the zero state, as for every section's `State`. A
/// [`Series`](crate::Series) or a [`Parallel`](crate::Parallel) with fewer than `MAX` sections
/// leaves the rest at zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionStates<T, const MAX: usize>(pub(crate) [T; MAX]);

impl<T: Default, const MAX: usize> SectionStates<T, MAX> {
    /// Zeroes the states from place `len` on: the places a shorter series or parallel does not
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
