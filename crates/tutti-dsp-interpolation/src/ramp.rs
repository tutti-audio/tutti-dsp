use core::iter::FusedIterator;

use tutti_units::{Real, Samples};

use crate::Lerp;

/// How long a ramp takes: a fixed number of steps, or as many as keep its speed under a limit.
///
/// More ways to say how long may be added, so a `match` on it needs a wildcard arm.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Ramp, Steps};
/// use tutti_units::Samples;
///
/// // From 0 to 3 at no more than one unit a step: three steps.
/// let mut ramp = Ramp::new(0.0f32);
/// ramp.retarget_by(3.0, Steps::Rate(1.0));
/// assert_eq!(ramp.block(Samples::new(4)).collect::<Vec<_>>(), [1.0, 2.0, 3.0, 3.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Steps {
    /// Takes exactly this many steps. Zero reaches the target immediately.
    Fixed(Samples),
    /// Takes `ceil(distance / rate)` steps, so the value never changes faster than `rate` per
    /// step. A delay time that moves at most `rate` frames a frame changes the pitch of what it
    /// reads by at most that fraction.
    ///
    /// `distance` is [`Lerp::distance`], and `rate` is in the same unit per step (frames per
    /// frame, for a read position). A rate of zero gives `u32::MAX` steps (about 4.3 billion, so
    /// the target is effectively never reached); a negative or NaN rate reaches the target
    /// immediately.
    Rate(f64),
}

// A ramp counts its steps in a `u32`, so a ramp stays small: a count past it is as long as a ramp
// gets.
fn step_count(frames: Samples) -> u32 {
    u32::try_from(frames.get()).unwrap_or(u32::MAX)
}

/// A value that moves in a straight line to a target over a set number of steps, so that a change
/// to a parameter does not click.
///
/// After a new target is set, step `k` of `n` is `from.lerp(to, k, n)`: each step moves the value
/// `1/n` of the way from where it was to the target, and step `n` is the target exactly. Any step
/// can be read without stepping through the ones before it, with [`value_at`](Self::value_at). A new target
/// starts from the current value, and a ramp of zero steps reaches its target at once.
///
/// A ramp is read a block at a time with [`block`](Self::block). Each call to `block` or
/// [`advance`](Self::advance) takes steps, and the first frame after a new target is step 1, not
/// step 0, so the old value is not repeated.
///
/// Setting the target a ramp already has leaves it as it is, so a value sent again every block does
/// not stretch the ramp, and a target that is not finite (a NaN or an infinity) is ignored, so a bad
/// value never reaches the output. The first value of [`new`](Self::new) is taken as given.
///
/// [`Steps`] says how long a retarget takes, and [`RampBlock`] is a ramp's values over one block of
/// frames.
///
/// Nothing a ramp does allocates, locks or loops over more than the frames asked for. A ramp flushes
/// no denormals: its values lie between its two ends, so one is denormal only if an end is.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::Ramp;
/// use tutti_units::Samples;
///
/// let mut gain = Ramp::new(0.0f32).with_steps(Samples::new(4));
/// gain.retarget(1.0);
/// let first: Vec<f32> = gain.block(Samples::new(6)).collect();
/// assert_eq!(first, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp<T> {
    from: T,
    target: T,
    k: u32,
    n: u32,
    /// The steps a [`retarget`](Self::retarget) takes.
    steps: u32,
}

impl<T: Lerp> Ramp<T> {
    /// A ramp that is already at `value`. Until [`with_steps`](Self::with_steps) is called,
    /// [`retarget`](Self::retarget) sets a new target that is reached at once.
    #[must_use]
    pub fn new(value: T) -> Self {
        Self {
            from: value,
            target: value,
            k: 0,
            n: 0,
            steps: 0,
        }
    }

    /// Returns the ramp with `steps` as the number of steps that [`retarget`](Self::retarget)
    /// takes to reach each new target.
    #[must_use]
    pub fn with_steps(self, steps: Samples) -> Self {
        Self {
            steps: step_count(steps),
            ..self
        }
    }

    /// Sets the target to `to`, reached in the ramp's own number of steps
    /// ([`with_steps`](Self::with_steps)), from the current value.
    ///
    /// A target the ramp already has, or one that is not finite, leaves it as it is.
    pub fn retarget(&mut self, to: T) {
        self.retarget_in(to, Samples::new(self.steps as usize));
    }

    /// Sets the target to `to`, reached in `steps` steps from the current value, whatever the ramp's
    /// own number of steps.
    ///
    /// A target the ramp already has, or one that is not finite, leaves it as it is.
    pub fn retarget_in(&mut self, to: T, steps: Samples) {
        if to == self.target || !self.now().distance(&to).is_finite() {
            return;
        }
        *self = Self {
            from: self.now(),
            target: to,
            k: 0,
            n: step_count(steps),
            steps: self.steps,
        };
    }

    /// Skips the remaining steps: [`now`](Self::now) returns the target from here on. The number of
    /// steps of the next [`retarget`](Self::retarget) is unchanged.
    pub fn jump_to_target(&mut self) {
        self.from = self.target;
        self.k = self.n;
    }

    /// Returns the target the ramp is moving to.
    #[must_use]
    pub fn target(&self) -> T {
        self.target
    }

    /// Returns `true` if steps remain before the target is reached. A ramp that started on its
    /// target counts no steps; one whose target was reached by [`advance`](Self::advance) or
    /// [`block`](Self::block) has taken them all.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        self.k < self.n
    }

    /// Returns the value at step `k`: the target from step `n` on, and at every step if the ramp
    /// started on its target.
    #[inline]
    #[must_use]
    pub fn value_at(&self, k: Samples) -> T {
        self.at_step(step_count(k))
    }

    #[inline]
    fn at_step(&self, k: u32) -> T {
        if k >= self.n || self.from == self.target {
            self.target
        } else {
            self.from.lerp(&self.target, k, self.n)
        }
    }

    /// Returns the value at the current step.
    #[inline]
    #[must_use]
    pub fn now(&self) -> T {
        self.at_step(self.k)
    }

    /// Advances by `frames` steps, stopping at the last; no steps change nothing. This is for reading one frame or a few at
    /// a time; use [`block`](Self::block) for a whole block.
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    /// use tutti_units::Samples;
    ///
    /// let mut ramp = Ramp::new(0.0f32).with_steps(Samples::new(4));
    /// ramp.retarget(8.0);
    /// // Step 2 of 4 can be read without stepping there.
    /// assert_eq!(ramp.value_at(Samples::new(2)), 4.0);
    /// ramp.advance(Samples::new(2));
    /// assert_eq!(ramp.now(), 4.0);
    /// // Advancing stops at the last step.
    /// ramp.advance(Samples::new(10));
    /// assert_eq!((ramp.now(), ramp.is_moving()), (8.0, false));
    /// ```
    #[inline]
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.k = if self.from == self.target {
            self.n
        } else {
            self.k.saturating_add(step_count(frames)).min(self.n)
        };
    }

    /// Returns the values for the next `frames` frames and advances the ramp past them. The first
    /// frame after a new target is step 1, so the old value is not repeated; once the ramp has
    /// arrived every frame is the target.
    ///
    /// The returned [`RampBlock`] is a copy, so the ramp can be given a new target while the
    /// block is still being read.
    #[inline]
    pub fn block(&mut self, frames: Samples) -> RampBlock<T> {
        let blended = if self.from == self.target {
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

    /// Sets the target to `to`, reached in `steps`. A [`Steps::Rate`] is taken over the
    /// [`distance`](Lerp::distance) from the current value to `to`. A target the ramp already has,
    /// or one that is not finite, leaves it as it is.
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
    pub fn retarget_by(&mut self, to: T, steps: Steps) {
        let n = match steps {
            Steps::Fixed(n) => n,
            // `as` saturates at `usize::MAX`, so a rate of zero is the slowest ramp, and a NaN
            // distance or rate is no steps.
            Steps::Rate(rate) => {
                Samples::new(<f64 as Real>::ceil(self.now().distance(&to) / rate) as usize)
            }
        };
        self.retarget_in(to, n);
    }
}

/// The values of a [`Ramp`] over one block of frames, from [`Ramp::block`].
///
/// Iterating gives one value per frame. [`blended`](Self::blended) is the number of frames at the
/// start of the block that are still moving, so a caller whose work is cheaper for a constant value
/// (a copy instead of a multiply) can test `blended() == 0` and use the target.
///
/// ```
/// use tutti_dsp_interpolation::Ramp;
/// use tutti_units::Samples;
///
/// let mut width = Ramp::new(1.0f32).with_steps(Samples::new(8));
/// let at_rest = width.block(Samples::new(64));
/// assert_eq!(at_rest.blended(), Samples::ZERO);
///
/// width.retarget(0.0);
/// let block = width.block(Samples::new(4));
/// assert_eq!(block.blended(), Samples::new(4));
/// assert_eq!(block.value_at(0), 0.875);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RampBlock<T> {
    ramp: Ramp<T>,
    blended: usize,
    frames: usize,
    next: usize,
}

impl<T: Lerp> RampBlock<T> {
    /// Returns how many frames at the start of the block are still moving; every later frame equals
    /// the [`target`](Self::target). Zero if the ramp started on its target.
    #[must_use]
    pub fn blended(&self) -> Samples {
        Samples::new(self.blended)
    }

    /// Returns the target, the value of every frame after the interpolating ones.
    #[must_use]
    pub fn target(&self) -> T {
        self.ramp.target
    }

    /// Returns the value for frame `frame` of the block: interpolated while `frame` is below
    /// [`blended`](Self::blended), the target after. Frames past the end of the block also give the
    /// target.
    #[inline]
    #[must_use]
    pub fn value_at(&self, frame: usize) -> T {
        if frame < self.blended {
            let step = self.ramp.k.saturating_add(1).saturating_add(frame as u32);
            self.ramp.at_step(step)
        } else {
            self.ramp.target
        }
    }
}

impl<T: Lerp> Iterator for RampBlock<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        (self.next < self.frames).then(|| {
            let value = self.value_at(self.next);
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
