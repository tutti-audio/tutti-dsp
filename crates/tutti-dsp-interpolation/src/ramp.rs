//! [`Ramp`], a value moving linearly toward a target; [`Steps`], how long that takes; and
//! [`RampBlock`], a ramp's values over one block of frames.

use core::iter::FusedIterator;

use tutti_units::{ReadPosition, Real, Samples};

use crate::Lerp;

/// How long a ramp takes: a fixed number of steps, or as many as keep its speed under a limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Steps {
    /// Takes exactly this many steps. Zero reaches the target immediately.
    Fixed(Samples),
    /// Takes `ceil(distance / rate)` steps, so the value never changes faster than `rate` per
    /// step. For the length of a delay this bounds the pitch shift of the sweep.
    ///
    /// `rate` is in the ramped value's own units per step (frames per frame, for a delay). A rate
    /// of zero gives `u32::MAX` steps, the slowest ramp; a negative or NaN rate reaches the
    /// target immediately.
    Rate(f64),
}

// A ramp counts its steps in a `u32`, so a ramp stays small: a count past it is as long as a ramp
// gets.
fn step_count(frames: Samples) -> u32 {
    u32::try_from(frames.get()).unwrap_or(u32::MAX)
}

/// A value moving linearly toward a target over a fixed number of steps. It smooths a parameter
/// change so that the change does not click.
///
/// Step `k` of `n` is `from.lerp(to, k, n)`, read in closed form by [`at`](Self::at): the ramp
/// reaches the target exactly, and any step can be read without stepping through the ones before
/// it. Setting a new target starts from the current value. A ramp of zero steps reaches its
/// target at once.
///
/// A ramp is read a block at a time with [`block`](Self::block). Each call to `block` or
/// [`advance`](Self::advance) takes steps, and the first frame after a new target is step 1, not
/// step 0, so the old value is not repeated.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::Ramp;
/// use tutti_units::Samples;
///
/// let mut gain = Ramp::new(0.0f32).steps(Samples::new(4));
/// gain.retarget(1.0);
/// let first: Vec<f32> = gain.block(Samples::new(6)).collect();
/// assert_eq!(first, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp<T> {
    from: T,
    to: T,
    k: u32,
    n: u32,
    /// The steps a [`retarget`](Self::retarget) takes.
    steps: u32,
}

impl<T: Lerp> Ramp<T> {
    /// A ramp that is already at `value`. Until [`steps`](Self::steps) is called,
    /// [`retarget`](Self::retarget) sets a new target that is reached at once.
    #[must_use]
    pub fn new(value: T) -> Self {
        Self {
            from: value,
            to: value,
            k: 0,
            n: 0,
            steps: 0,
        }
    }

    /// Returns the ramp with `steps` as the number of steps that [`retarget`](Self::retarget)
    /// takes to reach each new target.
    #[must_use]
    pub fn steps(self, steps: Samples) -> Self {
        Self {
            steps: step_count(steps),
            ..self
        }
    }

    /// Sets the target to `to`, reached in the ramp's own number of steps
    /// ([`steps`](Self::steps)), from the current value.
    pub fn retarget(&mut self, to: T) {
        self.retarget_in(to, Samples::new(self.steps as usize));
    }

    /// Sets the target to `to`, reached in `steps` steps from the current value.
    pub fn retarget_in(&mut self, to: T, steps: Samples) {
        *self = Self {
            from: self.now(),
            to,
            k: 0,
            n: step_count(steps),
            steps: self.steps,
        };
    }

    /// Skips the remaining steps: [`now`](Self::now) returns the target from here on.
    pub fn jump_to_target(&mut self) {
        self.from = self.to;
        self.k = self.n;
    }

    /// Returns the target the ramp is moving to.
    #[must_use]
    pub fn target(&self) -> T {
        self.to
    }

    /// Returns `true` if steps remain before the target is reached. A ramp whose target equals
    /// its current value still counts its steps, though every one gives that same value;
    /// [`advance`](Self::advance) finishes them all at once.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        self.k < self.n
    }

    /// Returns the value at step `k`: the target from step `n` on, and at every step if the ramp
    /// started on its target.
    #[inline]
    #[must_use]
    pub fn at(&self, k: Samples) -> T {
        self.at_step(step_count(k))
    }

    #[inline]
    fn at_step(&self, k: u32) -> T {
        if k >= self.n || self.from == self.to {
            self.to
        } else {
            self.from.lerp(&self.to, k, self.n)
        }
    }

    /// Returns the value at the current step.
    #[inline]
    #[must_use]
    pub fn now(&self) -> T {
        self.at_step(self.k)
    }

    /// Advances by `frames` steps, stopping at the last. This is for reading one frame or a few at
    /// a time; use [`block`](Self::block) for a whole block.
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    /// use tutti_units::Samples;
    ///
    /// let mut ramp = Ramp::new(0.0f32).steps(Samples::new(4));
    /// ramp.retarget(8.0);
    /// // Step 2 of 4 can be read without stepping there.
    /// assert_eq!(ramp.at(Samples::new(2)), 4.0);
    /// ramp.advance(Samples::new(2));
    /// assert_eq!(ramp.now(), 4.0);
    /// // Advancing stops at the last step.
    /// ramp.advance(Samples::new(10));
    /// assert_eq!((ramp.now(), ramp.is_moving()), (8.0, false));
    /// ```
    #[inline]
    pub fn advance(&mut self, frames: Samples) {
        self.k = if self.from == self.to {
            self.n
        } else {
            self.k.saturating_add(step_count(frames)).min(self.n)
        };
    }

    /// Returns the values for the next `frames` frames and advances the ramp past them. Frame `i`
    /// is step `taken + 1 + i`, or the target once the ramp has arrived.
    ///
    /// The returned [`RampBlock`] is a copy, so the ramp can be given a new target while the
    /// block is still being read.
    #[inline]
    pub fn block(&mut self, frames: Samples) -> RampBlock<T> {
        let blended = if self.from == self.to {
            0
        } else {
            let left = self.n.saturating_sub(self.k).saturating_sub(1);
            usize::try_from(left).map_or(frames.get(), |left| left.min(frames.get()))
        };
        let block = RampBlock {
            ramp: *self,
            blended,
            frames: frames.get(),
            next: 0,
        };
        self.advance(frames);
        block
    }

    // Sets the target to `to`, at a distance `distance` from the current value, reached in
    // `steps`. A target that is already set leaves the ramp as it is, so a value sent again every
    // block does not stretch it.
    fn retarget_over(&mut self, to: T, distance: f64, steps: Steps) {
        if to == self.to {
            return;
        }
        let n = match steps {
            Steps::Fixed(n) => n,
            // `as` saturates at `usize::MAX`, so a rate of zero is the slowest ramp.
            Steps::Rate(rate) => Samples::new(<f64 as Real>::ceil(distance / rate) as usize),
        };
        self.retarget_in(to, n);
    }
}

impl<F: Real + Lerp> Ramp<F> {
    /// Sets the target to `to`, reached in `steps`. A rate is taken over the distance
    /// `|to - now|`. A target that is already set leaves the ramp as it is.
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Ramp, Steps};
    /// use tutti_units::Samples;
    ///
    /// // A delay of 100 frames moves to 110 at no more than half a frame per frame:
    /// // 10 / 0.5 = 20 steps.
    /// let mut delay = Ramp::new(100.0f64);
    /// delay.retarget_by(110.0, Steps::Rate(0.5));
    /// assert_eq!(delay.block(Samples::new(20)).last(), Some(110.0));
    /// ```
    pub fn retarget_by(&mut self, to: F, steps: Steps) {
        let distance: f64 = (to - self.now()).abs().into();
        self.retarget_over(to, distance, steps);
    }
}

// Its own name rather than `retarget_by`: a position is not a `Real`, but the compiler cannot
// rule out that `tutti-units` implements `Real` for it one day.
impl Ramp<ReadPosition> {
    /// Sets the target to `to`, reached in `steps`. A rate is in frames per step, over the
    /// distance from the current value. A target that is already set leaves the ramp as it is.
    pub fn retarget_position(&mut self, to: ReadPosition, steps: Steps) {
        let counts = to.get().abs_diff(self.now().get());
        self.retarget_over(to, counts as f64 / ReadPosition::COUNTS_PER_FRAME, steps);
    }
}

/// The values of a [`Ramp`] over one block of frames, from [`Ramp::block`].
///
/// Iterating gives one value per frame. [`blended`](Self::blended) is the number of leading frames
/// that are still interpolating, so a caller whose work is cheaper for a constant value (a copy
/// instead of a multiply) can test `blended() == 0` and use the target.
///
/// ```
/// use tutti_dsp_interpolation::Ramp;
/// use tutti_units::Samples;
///
/// let mut width = Ramp::new(1.0f32).steps(Samples::new(8));
/// let at_rest = width.block(Samples::new(64));
/// assert_eq!(at_rest.blended(), Samples::ZERO);
///
/// width.retarget(0.0);
/// let block = width.block(Samples::new(4));
/// assert_eq!(block.blended(), Samples::new(4));
/// assert_eq!(block.at(0), 0.875);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RampBlock<T> {
    ramp: Ramp<T>,
    blended: usize,
    frames: usize,
    next: usize,
}

impl<T: Lerp> RampBlock<T> {
    /// Returns the number of leading frames that are still interpolating; every later frame equals
    /// the target. Zero if the ramp started on its target.
    #[must_use]
    pub fn blended(&self) -> Samples {
        Samples::new(self.blended)
    }

    /// Returns the target, the value of every frame after the interpolating ones.
    #[must_use]
    pub fn target(&self) -> T {
        self.ramp.to
    }

    /// Returns the value for frame `frame` of the block: interpolated while `frame` is below
    /// [`blended`](Self::blended), the target after. Frames past the end of the block also give the
    /// target.
    #[inline]
    #[must_use]
    pub fn at(&self, frame: usize) -> T {
        if frame < self.blended {
            let step = self.ramp.k.saturating_add(1).saturating_add(frame as u32);
            self.ramp.at_step(step)
        } else {
            self.ramp.to
        }
    }
}

impl<T: Lerp> Iterator for RampBlock<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        (self.next < self.frames).then(|| {
            let value = self.at(self.next);
            self.next += 1;
            value
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.frames - self.next;
        (left, Some(left))
    }
}

impl<T: Lerp> ExactSizeIterator for RampBlock<T> {}

impl<T: Lerp> FusedIterator for RampBlock<T> {}

#[cfg(test)]
mod tests;
