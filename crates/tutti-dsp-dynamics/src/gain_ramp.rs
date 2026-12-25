use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::Float;

/// A sum of `f64`s as two words, the second holding what the first rounded away (Knuth's two-sum,
/// *The Art of Computer Programming*, vol. 2, 4.2.2). It is the exact sum while the terms lie
/// within some 200 dB of each other, so [`value`](Self::value) does not depend on the order they
/// were added in.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    high: f64,
    low: f64,
}

impl Sum {
    #[inline]
    fn add(self, other: Self) -> Self {
        let high = self.high + other.high;
        let of_other = high - self.high;
        let lost = (self.high - (high - of_other)) + (other.high - of_other);
        Self {
            high,
            low: self.low + other.low + lost,
        }
    }

    #[inline]
    fn value(self) -> f64 {
        self.high + self.low
    }
}

/// The moving average that turns the least gain of a limiter's window into a ramp: the mean of the last `length`
/// values pushed (weights of `1 / length`, none negative, summing to 1), and never above the target
/// pushed `length - 1` frames ago.
///
/// The sum is never taken apart again (van Herk, "A fast algorithm for local minimum and maximum
/// filters on rectangular and octagonal kernels", 1992, run for the sum): the values are counted in
/// blocks of `length`, and the mean of a window is the running sum of the block being filled plus
/// the sum of the last values of the block before it. Only additions of values that are not negative
/// make it, so no error outlives two blocks and a small value after a large one keeps its
/// precision. The sums are two `f64` words each, so the mean is of the values in the window alone
/// and not of where the blocks fall: a ramp cleared during a silence gives the bits of one that ran
/// through it. A frame costs a few additions, and the frame that ends a block `length` more, to sum
/// the block from its end.
#[derive(Clone, Debug)]
pub(crate) struct GainRamp<F> {
    /// From `at` up, the sum of the previous block from that slot to its end; under `at`, the
    /// values of the block being filled.
    sums: Box<[Sum]>,
    /// The last `length` targets, in a ring.
    targets: Box<[F]>,
    /// The sum of the block being filled.
    filling: Sum,
    at: usize,
}

impl<F: Float> GainRamp<F> {
    /// A ramp of `length` frames (at least 1) over values of 0. Allocates.
    pub(crate) fn new(length: usize) -> Self {
        let length = length.max(1);
        Self {
            sums: vec![Sum::default(); length].into_boxed_slice(),
            targets: vec![F::ZERO; length].into_boxed_slice(),
            filling: Sum::default(),
            at: 0,
        }
    }

    /// The frames it averages over.
    pub(crate) fn length(&self) -> usize {
        self.sums.len()
    }

    /// Back to values of 0.
    pub(crate) fn clear(&mut self) {
        self.sums.fill(Sum::default());
        self.targets.fill(F::ZERO);
        self.filling = Sum::default();
        self.at = 0;
    }

    /// Takes the next `value` and its `target`, both finite and not negative, and returns the mean
    /// of the last `length` values, `value` included, or the target pushed `length - 1` frames ago
    /// where that is less.
    #[inline]
    pub(crate) fn push(&mut self, value: F, target: F) -> F {
        let length = self.sums.len();
        let at = self.at;
        let value = Sum {
            high: value.to_f64(),
            low: 0.0,
        };
        self.targets[at] = target;
        self.filling = self.filling.add(value);
        let before = self.sums.get(at + 1).copied().unwrap_or_default();
        self.sums[at] = value;
        let mean = self.filling.add(before).value() / length as f64;
        self.at = at + 1;
        if self.at == length {
            let mut sum = Sum::default();
            for slot in self.sums.iter_mut().rev() {
                sum = sum.add(*slot);
                *slot = sum;
            }
            self.filling = Sum::default();
            self.at = 0;
        }
        // The slot the next push writes holds the oldest target.
        F::from_design(mean).min(self.targets[self.at])
    }
}

#[cfg(test)]
mod tests;
