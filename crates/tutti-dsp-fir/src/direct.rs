// The direct-form sum, `sum_k taps[k] x[n - k]`, as the filters here run it, and the line of past
// samples it reads.
//
// One output's sum is a chain of additions, each waiting for the last, and the order of a float sum
// is its value, so it cannot be split. Neighbouring outputs do not depend on each other: `SIDE` of
// them are summed side by side, a tap at a time, which the compiler turns into vector instructions.
// Every output still adds its own products in the order of `k`, so it has the bits of the sum taken
// alone.

use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::Float;

/// The outputs summed side by side.
pub(crate) const SIDE: usize = 8;

/// Gives `put` each frame of `out` with `sum_k taps[k] x[n - k]`, added from 0 in the order of `k`.
/// `line` ends with the `out.len()` samples `x` of those frames and holds at least
/// `taps.len() - 1` before them. There is at least one tap.
#[inline]
pub(crate) fn convolve<F: Float>(
    taps: &[F],
    line: &[F],
    out: &mut [F],
    mut put: impl FnMut(&mut F, F),
) {
    let past = line.len() - out.len();
    let (groups, rest) = out.as_chunks_mut::<SIDE>();
    let mut n = past;
    for group in groups {
        let mut sums = [F::ZERO; SIDE];
        // The window of the tap `k` starts `k` samples before the group's first.
        let span = &line[n + 1 - taps.len()..n + SIDE];
        for (&h, window) in taps.iter().zip(span.array_windows::<SIDE>().rev()) {
            for (sum, &x) in sums.iter_mut().zip(window) {
                *sum += h * x;
            }
        }
        for (frame, sum) in group.iter_mut().zip(sums) {
            put(frame, sum);
        }
        n += SIDE;
    }
    for frame in rest {
        let span = &line[n + 1 - taps.len()..=n];
        let sum = taps
            .iter()
            .zip(span.iter().rev())
            .fold(F::ZERO, |sum, (&h, &x)| sum + h * x);
        put(frame, sum);
        n += 1;
    }
}

/// A stream's samples in one slice, so that the `past` samples before the newest block are next to
/// it: written forward, and moved back to the start when the end is reached, which is at most one
/// move for each sample written.
#[derive(Clone, Debug)]
pub(crate) struct Line<F> {
    samples: Box<[F]>,
    past: usize,
    at: usize,
}

impl<F: Float> Line<F> {
    /// A silent line that keeps `past` samples and takes blocks of at most `most`.
    pub(crate) fn new(past: usize, most: usize) -> Self {
        Self {
            samples: vec![F::ZERO; 2 * past + most].into_boxed_slice(),
            past,
            at: past,
        }
    }

    /// Whether every kept sample is 0.
    pub(crate) fn is_at_rest(&self) -> bool {
        self.samples[self.at - self.past..self.at]
            .iter()
            .all(|&x| x == F::ZERO)
    }

    /// Makes room for `frames` more samples, keeping the last `past`.
    fn make_room(&mut self, frames: usize) {
        if self.at + frames > self.samples.len() {
            self.samples.copy_within(self.at - self.past..self.at, 0);
            self.at = self.past;
        }
    }

    /// Takes a block and gives it back with the `past` samples before it.
    #[inline]
    pub(crate) fn push(&mut self, block: &[F]) -> &[F] {
        self.make_room(block.len());
        let end = self.at + block.len();
        self.samples[self.at..end].copy_from_slice(block);
        let from = self.at - self.past;
        self.at = end;
        &self.samples[from..end]
    }

    /// Takes `frames` of silence, however many. Only the convolver skips.
    #[cfg(feature = "fft")]
    pub(crate) fn skip(&mut self, frames: usize) {
        if frames >= self.past {
            self.clear();
        } else {
            self.make_room(frames);
            self.samples[self.at..self.at + frames].fill(F::ZERO);
            self.at += frames;
        }
    }

    /// Silences the line.
    pub(crate) fn clear(&mut self) {
        self.samples.fill(F::ZERO);
        self.at = self.past;
    }
}

#[cfg(test)]
mod tests;
