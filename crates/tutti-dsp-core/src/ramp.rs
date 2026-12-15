//! [`Ramp`], a linear approach to a target in a number of steps read in closed form; [`Lerp`],
//! the blend a ramped value defines; [`Steps`], how many steps a ramp takes; and [`RampBlock`],
//! a ramp's values over one block of frames.

use tutti_buffers::Float;
use tutti_units::{Normalized, ReadPosition, Samples};

use crate::lerp;

/// A value that can be blended toward another.
///
/// A [`Ramp`] assumes the space is affine: a blend of two values is a value the reader can use.
/// A set of coefficients for which that is not true has no `Lerp`.
///
/// The step form (`k` of `n`) rather than a fraction lets an implementor blend in exact
/// arithmetic: [`ReadPosition`] interpolates in integers, so step `n` is `to` to the bit and no
/// rounding enters between the steps.
pub trait Lerp: Copy + PartialEq + core::fmt::Debug {
    /// The value `k` of `n` steps of the way from `self` to `to`, computed from the two ends and
    /// the step, never accumulated, so step `n` is `to` to the bit. Each type computes its own
    /// `k / n`, in the precision it runs in.
    #[must_use]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self;
}

/// `k / n` of the way along a ramp of `n` steps, as data of the width `F`.
#[inline]
fn along<F: Float>(k: u32, n: u32) -> F {
    F::from_unit(Normalized::from_ratio(
        Samples::new(k as usize),
        Samples::new(n as usize),
    ))
}

impl Lerp for f32 {
    #[inline]
    fn lerp(&self, to: &f32, k: u32, n: u32) -> f32 {
        lerp(*self, *to, along(k, n))
    }
}

impl Lerp for f64 {
    #[inline]
    fn lerp(&self, to: &f64, k: u32, n: u32) -> f64 {
        lerp(*self, *to, along(k, n))
    }
}

impl Lerp for ReadPosition {
    /// `from + (to - from) * k / n` in integers, truncated toward `from` to the quantum, and
    /// between the two ends for any `k`: a `k` past `n` reads the far end, never a wrap.
    #[inline]
    fn lerp(&self, to: &ReadPosition, k: u32, n: u32) -> ReadPosition {
        let from = i128::from(self.get());
        let end = i128::from(to.get());
        let at = from + (end - from) * i128::from(k) / i128::from(n.max(1));
        // In `u64`: it is between two values that are.
        ReadPosition::new(at.clamp(from.min(end), from.max(end)) as u64)
    }
}

/// How many steps a ramp takes: a number, or from how far it goes at a rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Steps {
    /// This many (zero lands at once).
    Fixed(Samples),
    /// No faster than this much a step: `ceil(distance / rate)` steps, so a length whose sweep
    /// is a pitch shift has its speed bounded whatever the distance.
    ///
    /// The rate is in the ramped value's own units per step (frames of delay per frame, for a
    /// delay), a plain positive finite number: no unit covers a dimensionless slope. A rate of
    /// zero is the slowest ramp, `u32::MAX` steps; one that is negative or NaN lands at once.
    Rate(f64),
}

/// A ramp's step counts are `u32`, so that a ramp stays small enough to keep one per control in
/// a bank: a count past it is as long as a ramp gets.
fn step_count(frames: Samples) -> u32 {
    u32::try_from(frames.get()).unwrap_or(u32::MAX)
}

/// A linear approach to a target in `n` steps, from where it was when its target was set: the
/// way a control that changes is smoothed so that it does not click.
///
/// Step `k` is `from.lerp(to, k, n)`, read in closed form by [`at`](Self::at), so it lands
/// exactly and any step can be read without stepping through the ones before. A new target
/// starts from the value in flight. `n = 0` lands at once.
///
/// A ramp is read a block at a time with [`block`](Self::block), which takes the block's steps
/// and gives the value of each frame. A reader steps before it reads: the first frame after a
/// new target reads step 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_core::Ramp;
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
    /// A ramp at rest on `value`, whose [`retarget`](Self::retarget) lands at once (see
    /// [`steps`](Self::steps)).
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

    /// The same ramp, taking `steps` steps to each target it is given by
    /// [`retarget`](Self::retarget).
    #[must_use]
    pub fn steps(self, steps: Samples) -> Self {
        Self {
            steps: step_count(steps),
            ..self
        }
    }

    /// Sets the target to `to`, reached in the ramp's own number of steps
    /// ([`steps`](Self::steps)), from the value in flight.
    pub fn retarget(&mut self, to: T) {
        self.retarget_in(to, Samples::new(self.steps as usize));
    }

    /// Sets the target to `to`, reached in `steps` steps from the value in flight.
    pub fn retarget_in(&mut self, to: T, steps: Samples) {
        *self = Self {
            from: self.now(),
            to,
            k: 0,
            n: step_count(steps),
            steps: self.steps,
        };
    }

    /// Jumps to the target now.
    pub fn jump_to_target(&mut self) {
        self.from = self.to;
        self.k = self.n;
    }

    /// The value it is moving to.
    #[must_use]
    pub fn target(&self) -> T {
        self.to
    }

    /// Whether steps remain: the last one has not been taken. A ramp whose target is the value
    /// it holds has steps left here, though every one of them reads the target and
    /// [`advance`](Self::advance) takes them all at once.
    #[must_use]
    pub fn moving(&self) -> bool {
        self.k < self.n
    }

    /// The value at step `k`: the target from step `n` on, and at every step when the ramp
    /// starts on its target.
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

    /// The value at the current step.
    #[inline]
    #[must_use]
    pub fn now(&self) -> T {
        self.at_step(self.k)
    }

    /// Takes `frames` steps (at most to the last), for a ramp read one frame or one chunk at a
    /// time. A block of frames is read with [`block`](Self::block).
    #[inline]
    pub fn advance(&mut self, frames: Samples) {
        self.k = if self.from == self.to {
            self.n
        } else {
            self.k.saturating_add(step_count(frames)).min(self.n)
        };
    }

    /// The values of the next `frames` frames, and takes those steps: frame `i` reads step
    /// `taken + 1 + i` of the blend, and the target once the blend is over.
    ///
    /// The returned [`RampBlock`] is a copy of the ramp as it was, so the ramp can go on being
    /// retargeted while the block is read.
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

    /// Sets the target to `to` at a distance `distance` from the value in flight, reached in
    /// `steps`. A target already set leaves the ramp as it is (a value sent again every block
    /// does not stretch it).
    fn retarget_over(&mut self, to: T, distance: f64, steps: Steps) {
        if to == self.to {
            return;
        }
        let n = match steps {
            Steps::Fixed(n) => n,
            // `as` saturates at `usize::MAX`, so a rate of zero is the slowest ramp.
            Steps::Rate(rate) => Samples::new(libm::ceil(distance / rate) as usize),
        };
        self.retarget_in(to, n);
    }
}

impl<F: Float + Lerp> Ramp<F> {
    /// Sets the target to `to`, reached in `steps`, with a rate taken over the distance
    /// `|to - now|`. A target already set leaves the ramp as it is.
    pub fn retarget_by(&mut self, to: F, steps: Steps) {
        let distance: f64 = (to - self.now()).abs().into();
        self.retarget_over(to, distance, steps);
    }
}

// Its own name rather than `retarget_by`: a position is not a `Float`, but the compiler cannot
// rule out that `tutti-buffers` implements `Float` for it one day.
impl Ramp<ReadPosition> {
    /// Sets the target to `to`, reached in `steps`, with a rate in frames a step taken over the
    /// distance from the value in flight. A target already set leaves the ramp as it is.
    pub fn retarget_position(&mut self, to: ReadPosition, steps: Steps) {
        let counts = to.get().abs_diff(self.now().get());
        self.retarget_over(to, counts as f64 / ReadPosition::COUNTS_PER_FRAME, steps);
    }
}

/// The values of a [`Ramp`] over one block of frames, from [`Ramp::block`].
///
/// Iterating gives one value per frame. [`blended`](Self::blended) says how many of the first
/// frames are a blend, so a caller whose work differs for a value that holds (a copy instead of a
/// multiply) can test `blended() == 0` and take the target.
///
/// ```
/// use tutti_dsp_core::Ramp;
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RampBlock<T> {
    ramp: Ramp<T>,
    blended: usize,
    frames: usize,
    next: usize,
}

impl<T: Lerp> RampBlock<T> {
    /// How many of the block's first frames read a blend, each short of the last step; the
    /// frames after them read the target. Zero when the ramp starts on its target.
    #[must_use]
    pub fn blended(&self) -> Samples {
        Samples::new(self.blended)
    }

    /// The value the ramp is moving to, which the frames after the blend read.
    #[must_use]
    pub fn target(&self) -> T {
        self.ramp.to
    }

    /// The value for frame `frame` of the block: the blend while `frame` is below
    /// [`blended`](Self::blended), the target after.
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

#[cfg(test)]
mod tests;
