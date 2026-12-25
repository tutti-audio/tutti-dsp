use core::num::NonZeroUsize;

use tutti_units::{ReadPosition, Real, Samples};

use crate::{DelayLine, InterpolationMode};

/// A [`DelayLine`] of `D - 1` frames and the coefficient `g` of the loop `v[n] = x[n] + g v[n - D]`
/// of `D` frames that a comb and an all-pass share; the filters that realize the loop own the
/// recurrence.
#[derive(Clone, Debug)]
pub(crate) struct LoopLine<F> {
    line: DelayLine<F>,
    pub(crate) gain: F,
}

impl<F: Real> LoopLine<F> {
    pub(crate) fn new(delay: NonZeroUsize, gain: f64) -> Self {
        Self {
            // The loop reads before it pushes, so a delay of `D` frames is `D - 1` back.
            line: DelayLine::new(Samples::new(delay.get() - 1)),
            gain: F::from_design(gain),
        }
    }

    pub(crate) fn delay(&self) -> NonZeroUsize {
        NonZeroUsize::MIN.saturating_add(self.line.capacity().get())
    }

    /// The frame `D` steps before the one pushed now: `D - 1` back from the last push, the line's
    /// capacity.
    #[inline]
    pub(crate) fn output(&self) -> F {
        self.line.read_whole(self.line.capacity())
    }

    /// The loop's output with the loop read at `delay` frames, linearly: a moving read of a loop
    /// must weigh no frame below zero, or the loop can grow.
    #[inline]
    pub(crate) fn output_at(&self, delay: ReadPosition) -> F {
        self.line.read(
            delay.saturating_sub(Samples::new(1)),
            InterpolationMode::Linear,
        )
    }

    #[inline]
    pub(crate) fn push(&mut self, v: F) {
        self.line.push(v);
    }

    #[inline]
    pub(crate) fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.line.read(delay, mode)
    }

    pub(crate) fn reset(&mut self) {
        self.line.reset();
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    pub(crate) fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
    }
}
