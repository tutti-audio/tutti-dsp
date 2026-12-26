/// The state of a [`Cascade`](crate::Cascade) or a [`Parallel`](crate::Parallel) for one channel.
///
/// It holds one state per section. You only need its `Default`, which is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionStates<T, const MAX: usize>(pub(crate) [T; MAX]);

impl<T: Default, const MAX: usize> SectionStates<T, MAX> {
    /// Zeroes the states from place `len` on: the places a shorter parallel does not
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
