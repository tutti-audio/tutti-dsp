//! [`SlidingMinimum`], the minimum over the last `window` values in constant time per value.

use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::Float;

/// The minimum of the last `window` values pushed, kept as a monotone queue (after Lemire, "Streaming
/// Maximum-Minimum Filter Using No More than Three Comparisons per Element", 2006, run for the
/// minimum only): a value that a later, smaller one outlives is
/// dropped, so the front is the minimum. Each value enters and leaves once, so a push is constant
/// time on average and never more than `window` steps; the queue never holds more than `window`
/// entries, so its storage is fixed when it is built.
#[derive(Clone, Debug)]
pub(crate) struct SlidingMinimum<F> {
    /// The index each entry was pushed at, in a ring.
    indices: Box<[u64]>,
    values: Box<[F]>,
    head: usize,
    len: usize,
    window: u64,
    pushed: u64,
}

impl<F: Float> SlidingMinimum<F> {
    /// An empty queue over `window` values (at least 1). Allocates.
    pub(crate) fn new(window: usize) -> Self {
        let window = window.max(1);
        Self {
            indices: vec![0; window].into_boxed_slice(),
            values: vec![F::ZERO; window].into_boxed_slice(),
            head: 0,
            len: 0,
            window: window as u64,
            pushed: 0,
        }
    }

    /// Forgets every value.
    pub(crate) fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.pushed = 0;
    }

    #[inline]
    fn slot(&self, offset: usize) -> usize {
        (self.head + offset) % self.indices.len()
    }

    /// Takes the next value and returns the minimum of the last `window` values, itself included.
    #[inline]
    pub(crate) fn push(&mut self, value: F) -> F {
        let index = self.pushed;
        self.pushed += 1;
        // The entries older than the window leave from the front.
        while self.len > 0 && self.indices[self.head] + self.window <= index {
            self.head = self.slot(1);
            self.len -= 1;
        }
        // The entries the new value is not above are never the minimum again.
        while self.len > 0 && self.values[self.slot(self.len - 1)] >= value {
            self.len -= 1;
        }
        let at = self.slot(self.len);
        self.indices[at] = index;
        self.values[at] = value;
        self.len += 1;
        self.values[self.head]
    }
}

#[cfg(test)]
mod tests;
