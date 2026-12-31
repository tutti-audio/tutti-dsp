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
    /// The greatest magnitude the loop was retargeted from while it rang: what it holds may have
    /// been fed round at up to that.
    earlier: f64,
    /// Whether the line may still hold frames from before a [`skip`](Self::skip). Until it does
    /// not, its pushes move the mark of [`DelayLine::forget`] on; then they need not, which is as
    /// fast as a line that has none.
    is_marked: bool,
}

impl<F: Real> LoopLine<F> {
    pub(crate) fn new(delay: NonZeroUsize, gain: f64) -> Self {
        Self {
            // The loop reads before it pushes, so a delay of `D` frames is `D - 1` back.
            line: DelayLine::new(Samples::new(delay.get() - 1)),
            gain: F::from_design(gain),
            earlier: 0.0,
            is_marked: false,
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

    /// [`output`](Self::output), which skips the mark's comparison unless `MARKED`.
    #[inline]
    pub(crate) fn output_in<const MARKED: bool>(&self) -> F {
        if MARKED {
            self.output()
        } else {
            self.line.oldest_unmarked()
        }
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

    /// Returns whether a block is to run the marked loop: see [`push_in`](Self::push_in). Ask
    /// once, before the block.
    #[inline]
    pub(crate) fn is_marked(&mut self) -> bool {
        if self.is_marked && self.line.settle() {
            self.is_marked = false;
        }
        self.is_marked
    }

    /// [`output`](Self::output) and [`push_in`](Self::push_in) for `N` frames at once, `N` the
    /// delay: [`DelayLine::exchange`]. `MARKED` is what [`is_marked`](Self::is_marked) gave.
    #[inline]
    pub(crate) fn exchange<const N: usize, const MARKED: bool>(
        &mut self,
        groups: &mut [[F; N]],
        step: impl Fn(F, F) -> (F, F),
    ) {
        self.line.exchange::<N, MARKED>(groups, step);
    }

    /// Pushes a frame of a block, `MARKED` being what [`is_marked`](Self::is_marked) gave before
    /// the block: the line's mark is not looked at again.
    #[inline]
    pub(crate) fn push_in<const MARKED: bool>(&mut self, v: F) {
        if MARKED {
            self.line.push(v);
        } else {
            self.line.push_whole(v);
        }
    }

    /// Pushes a single frame.
    #[inline]
    pub(crate) fn push(&mut self, v: F) {
        if self.is_marked {
            self.line.push(v);
            self.is_marked = !self.line.settle();
        } else {
            self.line.push_whole(v);
        }
    }

    #[inline]
    pub(crate) fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.line.read(delay, mode)
    }

    /// Takes the coefficient `gain`, `ringing` whether the loop still holds anything.
    pub(crate) fn retarget(&mut self, gain: f64, ringing: bool) {
        self.earlier = if ringing {
            self.earlier.max(f64::abs(self.gain.into()))
        } else {
            0.0
        };
        self.gain = F::from_design(gain);
    }

    /// Forgets the coefficients left, for a loop found at rest.
    pub(crate) fn forget_gains(&mut self) {
        self.earlier = 0.0;
    }

    /// Forgets what the loop holds, for silent frames that are skipped, without writing to the
    /// line.
    pub(crate) fn skip(&mut self) {
        self.line.forget();
        self.is_marked = true;
        self.earlier = 0.0;
    }

    /// The greatest magnitude left that what the loop holds may come from, 0 for none. The
    /// caller knows whether the loop is at rest.
    pub(crate) fn earlier(&self) -> f64 {
        self.earlier
    }

    pub(crate) fn reset(&mut self) {
        self.line.reset();
        self.is_marked = false;
        self.earlier = 0.0;
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    pub(crate) fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
    }
}

#[cfg(test)]
mod tests;
