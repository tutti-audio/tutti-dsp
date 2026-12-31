use core::iter::FusedIterator;

use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Latency, Real, Samples, Tail};

use crate::Lerp;

/// How long a ramp takes: a number of steps, or a limit on its speed.
///
/// Use [`Fixed`](Self::Fixed) when a change should always last the same time, and
/// [`Rate`](Self::Rate) when it should never move too fast. More variants may be added, so a
/// `match` needs a wildcard arm.
///
/// # Examples
///
/// From 0 to 3 at no more than one unit a step takes three steps:
///
/// ```
/// use tutti_dsp_interpolation::{Ramp, Steps};
/// use tutti_units::Samples;
///
/// let mut ramp = Ramp::new(0.0f32);
/// ramp.retarget_by(3.0, Steps::Rate(1.0));
/// assert_eq!(ramp.block(Samples::new(4)).collect::<Vec<_>>(), [1.0, 2.0, 3.0, 3.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Steps {
    /// Takes exactly this many steps. Zero reaches the target at once.
    Fixed(Samples),
    /// Takes `ceil(distance / rate)` steps, so the value never changes faster than `rate` per step.
    ///
    /// `distance` is [`Lerp::distance`], and `rate` is in its unit per step. A delay time that
    /// moves at most `rate` frames each frame bends the pitch by at most that fraction.
    ///
    /// A rate of 0 gives `u32::MAX` steps, about 4.3 billion, so the target is never reached in
    /// practice. A negative or NaN rate reaches it at once.
    Rate(f64),
}

// A ramp counts its steps in a `u32`, so a ramp stays small: a count past it is as long as a ramp
// gets.
fn step_count(frames: Samples) -> u32 {
    u32::try_from(frames.get()).unwrap_or(u32::MAX)
}

/// A value that glides in a straight line to each new target, so that a change does not click.
///
/// Set how many steps a change takes with [`with_steps`](Self::with_steps), set a target with
/// [`retarget`](Self::retarget), and read the values a block at a time with [`block`](Self::block).
/// A *block* is the run of frames an audio callback processes at once.
///
/// # Examples
///
/// A gain rising over four frames:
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
///
/// The same values come out however the frames are split into blocks:
///
/// ```
/// # use tutti_dsp_interpolation::Ramp;
/// # use tutti_units::Samples;
/// let mut gain = Ramp::new(0.0f32).with_steps(Samples::new(4));
/// gain.retarget(1.0);
/// let a: Vec<f32> = gain.block(Samples::new(1)).collect();
/// let b: Vec<f32> = gain.block(Samples::new(3)).collect();
/// assert_eq!([a, b].concat(), [0.25, 0.5, 0.75, 1.0]);
/// ```
///
/// # Targets
///
/// A new target starts from the current value. Sending the target the ramp already has changes
/// nothing, so sending it again every block does not stretch the ramp.
///
/// A NaN or infinite target is ignored, so a bad value never reaches the output. The first value,
/// given to [`new`](Self::new), is taken as given.
///
/// # How the values are computed
///
/// Step `k` of `n` is `from.lerp(to, k, n)`, computed from the two ends rather than by adding up.
/// So step `n` is the target exactly, and any step can be read with [`value_at`](Self::value_at)
/// without the ones before it. The first frame after a new target is step 1, so the old value is
/// not repeated.
///
/// # Real-time use
///
/// Nothing a ramp does allocates, locks, or loops over more than the frames asked for. It does not
/// flush denormals (tiny floats that are slow to compute with). Its values lie between its ends, so
/// one is denormal only if an end is.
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
    /// Creates a ramp that is at `value`.
    ///
    /// Until [`with_steps`](Self::with_steps) is called, a new target is reached at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    ///
    /// let mut ramp = Ramp::new(0.0f32);
    /// ramp.retarget(1.0);
    /// assert_eq!(ramp.now(), 1.0);
    /// ```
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

    /// Returns the ramp with `steps` as the number of steps each [`retarget`](Self::retarget)
    /// takes.
    ///
    /// See [`Ramp`] for an example.
    #[must_use]
    pub fn with_steps(self, steps: Samples) -> Self {
        Self {
            steps: step_count(steps),
            ..self
        }
    }

    /// Sets the target to `to`, reached in the ramp's own number of steps.
    ///
    /// A target the ramp already has, or one that is not finite, changes nothing.
    ///
    /// # Examples
    ///
    /// A new target in the middle of a ramp starts from where the ramp is:
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    /// use tutti_units::Samples;
    ///
    /// let mut ramp = Ramp::new(0.0f32).with_steps(Samples::new(4));
    /// ramp.retarget(1.0);
    /// ramp.advance(Samples::new(2));
    /// assert_eq!(ramp.now(), 0.5);
    /// ramp.retarget(0.0);
    /// assert_eq!(ramp.block(Samples::new(4)).collect::<Vec<_>>(), [0.375, 0.25, 0.125, 0.0]);
    /// // A NaN is ignored.
    /// ramp.retarget(f32::NAN);
    /// assert_eq!(ramp.target(), 0.0);
    /// ```
    pub fn retarget(&mut self, to: T) {
        self.retarget_in(to, Samples::new(self.steps as usize));
    }

    /// Sets the target to `to`, reached in `steps` steps, whatever the ramp's own number is.
    ///
    /// A target the ramp already has, or one that is not finite, changes nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    /// use tutti_units::Samples;
    ///
    /// let mut ramp = Ramp::new(0.0f32).with_steps(Samples::new(100));
    /// ramp.retarget_in(8.0, Samples::new(2));
    /// assert_eq!(ramp.block(Samples::new(2)).collect::<Vec<_>>(), [4.0, 8.0]);
    /// ```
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

    /// Skips the rest of the ramp, so [`now`](Self::now) returns the target.
    ///
    /// The number of steps of the next [`retarget`](Self::retarget) is unchanged.
    pub fn jump_to_target(&mut self) {
        self.from = self.target;
        self.k = self.n;
    }

    /// Returns the target the ramp is moving to.
    #[must_use]
    pub fn target(&self) -> T {
        self.target
    }

    /// Returns `true` if steps remain before the target.
    ///
    /// A ramp created on its target counts no steps. One that reached its target through
    /// [`advance`](Self::advance) or [`block`](Self::block) has taken them all.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        self.k < self.n
    }

    /// Returns how many steps remain before the target: 0 once it is reached.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    /// use tutti_units::Samples;
    ///
    /// let mut ramp = Ramp::new(0.0f32).with_steps(Samples::new(100));
    /// ramp.retarget(1.0);
    /// ramp.advance(Samples::new(30));
    /// assert_eq!(ramp.frames_left(), Samples::new(70));
    /// ```
    #[must_use]
    pub fn frames_left(&self) -> Samples {
        if self.from == self.target {
            return Samples::ZERO;
        }
        Samples::new(self.n.saturating_sub(self.k) as usize)
    }

    /// Returns the value at step `k`, without moving the ramp.
    ///
    /// From step `n`, the last, this is the target. So is every step of a ramp that started on its
    /// target.
    ///
    /// See [`advance`](Self::advance) for an example.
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

    /// Moves the ramp on by `frames` steps, stopping at the last.
    ///
    /// Use it to read one frame or a few at a time. Use [`block`](Self::block) for a whole block.
    ///
    /// # Examples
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

    /// Returns the values for the next `frames` frames and moves the ramp past them.
    ///
    /// The [`RampBlock`] is a copy, so the ramp can be given a new target while the block is still
    /// being read. Once the ramp has arrived, every frame is the target.
    ///
    /// # Examples
    ///
    /// Applying a gain to a block of audio:
    ///
    /// ```
    /// use tutti_dsp_interpolation::Ramp;
    /// use tutti_units::Samples;
    ///
    /// let mut gain = Ramp::new(1.0f32).with_steps(Samples::new(2));
    /// gain.retarget(0.0);
    /// let mut audio = [0.8f32; 3];
    /// for (sample, g) in audio.iter_mut().zip(gain.block(Samples::new(3))) {
    ///     *sample *= g;
    /// }
    /// assert_eq!(audio, [0.4, 0.0, 0.0]);
    /// ```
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

    /// Sets the target to `to`, taking the time `steps` says.
    ///
    /// A [`Steps::Rate`] is measured over the [`distance`](Lerp::distance) from the current value
    /// to `to`. A target the ramp already has, or one that is not finite, changes nothing.
    ///
    /// # Examples
    ///
    /// A delay of 100 frames moves to 110 at no more than half a frame per frame, which is 20
    /// steps:
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Ramp, Steps};
    /// use tutti_units::Samples;
    ///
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

/// The values of a [`Ramp`] over one block of frames, one for each frame.
///
/// Iterate over it, or read any frame with [`value_at`](Self::value_at). It comes from
/// [`Ramp::block`].
///
/// # Examples
///
/// When [`blended`](Self::blended) is 0 the value is constant, so the block can take a faster path:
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
    /// Returns how many frames at the start of the block come before the ramp arrives.
    ///
    /// Every later frame equals the [`target`](Self::target). It is 0 if the ramp started on its
    /// target.
    #[must_use]
    pub fn blended(&self) -> Samples {
        Samples::new(self.blended)
    }

    /// Returns the value of every frame after the moving ones.
    #[must_use]
    pub fn target(&self) -> T {
        self.ramp.target
    }

    /// Returns the value for frame `frame` of the block.
    ///
    /// Frames from [`blended`](Self::blended) on, and past the end of the block, give the target.
    ///
    /// See [`RampBlock`] for an example.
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

/// A ramp is the state of a processor whose one setting moves in a straight line, such as a volume:
/// no latency and no tail, at rest once it has arrived.
///
/// [`advance`](Self::advance) moves it as reading the frames would, and
/// [`reset`](StatefulProcessor::reset) takes it to its target.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::Ramp;
/// use tutti_dsp_interpolation::tutti_units::Samples;
/// use tutti_dsp_processor::StatefulProcessor;
///
/// let mut level = Ramp::new(0.0_f64).with_steps(Samples::new(16));
/// level.retarget(1.0);
/// assert!(level.is_ramping() && !level.is_at_rest());
/// StatefulProcessor::advance(&mut level, Samples::new(16));
/// assert!(level.is_at_rest());
/// assert_eq!(level.now(), 1.0);
/// ```
impl<T: Lerp + Send> StatefulProcessor for Ramp<T> {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    fn is_ramping(&self) -> bool {
        self.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        !self.is_moving()
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::jump_to_target(self);
    }
}

#[cfg(test)]
mod tests;
