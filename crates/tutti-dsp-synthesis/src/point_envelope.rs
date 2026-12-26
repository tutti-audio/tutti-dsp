use alloc::vec::Vec;
use core::num::NonZeroU32;

use tutti_dsp_interpolation::Law;
use tutti_units::{Bipolar, Real, SampleRate, Samples, Seconds};

use crate::envelope::{END_TOLERANCE, GLIDE, exact_frames};

/// The shape of the path along one segment of a [`PointEnvelope`].
///
/// [`Law`] is one. A shape that needs something of yours, such as the number of a table you keep,
/// does not implement this trait. The envelope's `_by` methods read it through a function you give
/// ([shapes you read yourself](PointEnvelope#shapes-you-read-yourself)).
///
/// A segment always ends at its point's level, whatever the shape gives there. A level the shape
/// takes outside `-1..=1` is limited to it, and a fraction that is not a number counts as 0.
///
/// # Examples
///
/// A shape of your own that stays put and then jumps:
///
/// ```
/// use tutti_dsp_synthesis::SegmentShape;
///
/// #[derive(Clone, Copy, PartialEq)]
/// struct Jump;
///
/// impl SegmentShape for Jump {
///     fn at(self, progress: f64) -> f64 {
///         if progress < 0.5 { 0.0 } else { 1.0 }
///     }
/// }
/// assert_eq!((Jump.at(0.25), Jump.at(0.75)), (0.0, 1.0));
/// ```
pub trait SegmentShape: Copy + PartialEq {
    /// Returns how far along the way the level is at `progress`, both from 0 to 1.
    ///
    /// See [`SegmentShape`] for an example.
    fn at(self, progress: f64) -> f64;
}

impl SegmentShape for Law {
    #[inline]
    fn at(self, progress: f64) -> f64 {
        self.eval_in(progress)
    }
}

/// One point of a [`PointEnvelope`]: a level and how to get there.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnvelopePoint<S = Law> {
    /// The time from the point before (for the first, from silence or from the level a note starts
    /// at). Zero takes no frame.
    pub time: Seconds,
    /// The level the segment ends at, from -1 to 1.
    pub level: Bipolar,
    /// The shape of the segment that ends here.
    pub shape: S,
}

/// A loop of segments that runs while the key is down.
///
/// On reaching the sustain point the envelope goes on again from the point after `from`, up to the
/// sustain point. It starts from the level it is at, so there is no step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PointRepeat {
    /// The index of the point where the repeated segments start. It is before the sustain point.
    pub from: usize,
    /// How many times they repeat, or `None` for as long as the key is down. After the last the
    /// envelope rests at the sustain point.
    pub times: Option<NonZeroU32>,
}

/// The points given to a [`PointEnvelope`]. It borrows them, and the envelope copies them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopePoints<'a, S = Law> {
    /// The points, at least one.
    pub points: &'a [EnvelopePoint<S>],
    /// The index of the point the envelope waits at until the release, or `None` to run through
    /// every point whatever the key does.
    pub sustain: Option<usize>,
    /// The repeat, which needs a sustain point.
    pub repeat: Option<PointRepeat>,
}

/// Why a list of points was refused. A refused list changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PointError {
    /// There are no points.
    #[error("an envelope of no points")]
    Empty,
    /// There are more points than the envelope was built for.
    #[error("{points} points do not fit an envelope of {capacity}")]
    TooMany {
        /// How many points the list has.
        points: usize,
        /// How many the envelope takes.
        capacity: usize,
    },
    /// The sustain point is not one of the points.
    #[error("sustain point {sustain} is past {points} points")]
    SustainPastPoints {
        /// The sustain index asked for.
        sustain: usize,
        /// How many points there are.
        points: usize,
    },
    /// A repeat with no sustain point, or one that starts at or after it.
    #[error("a repeat from point {from} does not start before a sustain point")]
    RepeatNotBeforeSustain {
        /// The repeat's first point.
        from: usize,
    },
}

/// A segment as it runs.
#[derive(Clone, Copy, Debug)]
struct Segment<S> {
    start: f64,
    end: f64,
    /// The frames from `start` to `end`.
    frames: f64,
    /// The point's own frames, of which `frames` is a share after a rewrite.
    nominal: f64,
    shape: Option<S>,
}

impl<S: Copy> Segment<S> {
    fn level_after(&self, elapsed: f64, read: &impl Fn(S, f64) -> f64) -> f64 {
        if elapsed >= self.frames * (1.0 - END_TOLERANCE) {
            return self.end;
        }
        let progress = elapsed / self.frames;
        let way = self.shape.map_or(progress, |shape| read(shape, progress));
        let way = if way.is_finite() { way } else { 0.0 };
        (self.start + (self.end - self.start) * way).clamp(-1.0, 1.0)
    }
}

/// Where a [`PointEnvelope`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointStage {
    /// On the segment that ends at this point.
    Moving(usize),
    /// At the sustain point, until the release.
    Sustain(usize),
    /// Past the last segment. The level stays.
    Finished,
}

/// A stored point, in frames.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stored<S> {
    frames: f64,
    level: f64,
    shape: S,
}

/// An envelope you draw: a list of points, each with a time, a level and a shape.
///
/// It starts at silence and moves from point to point. Use it where [`Envelope`](crate::Envelope)'s
/// fixed stages are not enough.
///
/// # Examples
///
/// Up to full, down to half and wait there; on release, down to silence:
///
/// ```
/// use tutti_dsp_interpolation::Law;
/// use tutti_dsp_synthesis::{EnvelopePoint, EnvelopePoints, PointEnvelope, PointStage};
/// use tutti_units::{Bipolar, SampleRate, Samples, Seconds};
///
/// let point = |time, level| EnvelopePoint {
///     time: Seconds::new(time),
///     level: Bipolar::new(level).unwrap(),
///     shape: Law::Linear,
/// };
/// let points = [point(0.01, 1.0), point(0.01, 0.5), point(0.02, 0.0)];
/// // Room for 8 points, at 1000 frames a second.
/// let mut envelope = PointEnvelope::new(8, SampleRate::new(1_000.0).unwrap());
/// envelope.start(EnvelopePoints { points: &points, sustain: Some(1), repeat: None })?;
/// envelope.advance(Samples::new(100));
/// assert_eq!(envelope.stage(), PointStage::Sustain(1));
/// assert_eq!(envelope.level().get(), 0.5);
/// envelope.release();
/// envelope.advance(Samples::new(10));
/// assert_eq!(envelope.level().get(), 0.25);
/// # Ok::<(), tutti_dsp_synthesis::PointError>(())
/// ```
///
/// # How it runs
///
/// At the sustain point the envelope rests until [`release`](Self::release), which goes on to the
/// next segment from the level it is at. A release before the sustain point goes there at once.
/// With a [`PointRepeat`] it loops instead of resting while the key is down.
///
/// Past the last point the level stays where that point left it. A retrigger starts again from the
/// current level.
///
/// A segment of zero time takes no frame, and a repeat whose segments together take less than one
/// frame is not taken. A time is kept exactly, as a possibly fractional number of frames, and read
/// at whole frames. So any way of splitting the frames gives the same levels, bit for bit.
///
/// [`new`](Self::new) allocates. Nothing after it does.
///
/// # Points that change while it sounds
///
/// [`retarget`](Self::retarget) takes new points at any frame, and the level does not jump.
///
/// A segment whose time alone changes keeps the fraction of the way it is along. One whose level or
/// shape changes carries on from the current level over what was left of its time.
///
/// A rewritten segment never moves faster than the whole scale in 5 ms, unless it keeps its end and
/// was already due to end sooner. A resting level that changes moves there over 5 ms.
///
/// # Shapes you read yourself
///
/// Each point stores its shape by value, so a shape read from a table you keep is a small value
/// naming it, such as an index. [`level_by`](Self::level_by) and the other `_by` methods take the
/// function that reads it, `(shape, progress) -> fraction`, which may borrow your tables. The
/// envelope borrows nothing.
///
/// A [`SegmentShape`] reads itself, and the methods without `_by` use [`SegmentShape::at`].
///
/// The function is read when a level is: by [`level_by`](Self::level_by),
/// [`process_by`](Self::process_by), and the calls that go on from the current level
/// ([`release_by`](Self::release_by), [`retrigger_by`](Self::retrigger_by),
/// [`retarget_by`](Self::retarget_by)). Give them all the same reading, or the level jumps.
/// [`advance`](Self::advance) reads no shape.
///
/// Here each point names a curve of `curves`:
///
/// ```
/// use tutti_dsp_synthesis::{EnvelopePoint, EnvelopePoints, PointEnvelope};
/// use tutti_units::{Bipolar, SampleRate, Samples, Seconds};
///
/// let curves = vec![[0.0, 0.75, 1.0]];
/// let read = |curve: usize, progress: f64| curves[curve][(progress * 2.0).round() as usize];
/// let point = EnvelopePoint {
///     time: Seconds::new(0.01),
///     level: Bipolar::new(1.0).unwrap(),
///     shape: 0_usize,
/// };
/// let mut envelope = PointEnvelope::new(1, SampleRate::new(1_000.0).unwrap());
/// envelope.start(EnvelopePoints { points: &[point], sustain: None, repeat: None })?;
/// envelope.advance(Samples::new(5));
/// assert_eq!(envelope.level_by(read).get(), 0.75);
/// # Ok::<(), tutti_dsp_synthesis::PointError>(())
/// ```
#[derive(Clone, Debug)]
pub struct PointEnvelope<S = Law> {
    rate: SampleRate,
    capacity: usize,
    points: Vec<Stored<S>>,
    sustain: Option<usize>,
    repeat: Option<PointRepeat>,
    stage: PointStage,
    segment: Segment<S>,
    /// How far into the segment its first frame is.
    lead: f64,
    /// The whole frames since that first one.
    count: u64,
    released: bool,
    repeated: u32,
}

impl<S: Copy + PartialEq> PointEnvelope<S> {
    /// Creates an envelope at silence with room for `capacity` points, at `rate`. It counts as
    /// finished until [`start`](Self::start).
    ///
    /// See [`PointEnvelope`] for an example.
    #[must_use]
    pub fn new(capacity: usize, rate: SampleRate) -> Self {
        Self {
            rate,
            capacity,
            points: Vec::with_capacity(capacity),
            sustain: None,
            repeat: None,
            stage: PointStage::Finished,
            segment: Segment {
                start: 0.0,
                end: 0.0,
                frames: f64::INFINITY,
                nominal: f64::INFINITY,
                shape: None,
            },
            lead: 0.0,
            count: 0,
            released: false,
            repeated: 0,
        }
    }

    fn load(&mut self, given: EnvelopePoints<'_, S>) -> Result<(), PointError> {
        let count = given.points.len();
        if count == 0 {
            return Err(PointError::Empty);
        }
        if count > self.capacity {
            return Err(PointError::TooMany {
                points: count,
                capacity: self.capacity,
            });
        }
        if let Some(sustain) = given.sustain.filter(|&s| s >= count) {
            return Err(PointError::SustainPastPoints {
                sustain,
                points: count,
            });
        }
        if let Some(repeat) = given.repeat
            && given.sustain.is_none_or(|sustain| repeat.from >= sustain)
        {
            return Err(PointError::RepeatNotBeforeSustain { from: repeat.from });
        }
        let rate = self.rate;
        self.points.clear();
        self.points.extend(given.points.iter().map(|point| Stored {
            frames: exact_frames(point.time, rate),
            level: point.level.get(),
            shape: point.shape,
        }));
        self.sustain = given.sustain;
        self.repeat = given.repeat;
        Ok(())
    }

    /// Takes `points` and starts from silence, with the key down.
    ///
    /// # Errors
    ///
    /// Returns a [`PointError`] if the list is empty or longer than the capacity, if the sustain
    /// point is past the points, or if a repeat does not start before a sustain point. Nothing
    /// changes then.
    ///
    /// See [`PointEnvelope`] for an example.
    pub fn start(&mut self, points: EnvelopePoints<'_, S>) -> Result<(), PointError> {
        self.load(points)?;
        self.begin_at(0.0);
        Ok(())
    }

    /// [`retrigger`](Self::retrigger), with the shapes read by `shape`.
    ///
    /// See [the type's page](Self#shapes-you-read-yourself) for an example of reading shapes.
    pub fn retrigger_by(&mut self, shape: impl Fn(S, f64) -> f64) {
        if !self.points.is_empty() {
            self.begin_at(self.level_by(shape).get());
        }
    }

    fn begin_at(&mut self, level: f64) {
        self.released = false;
        self.repeated = 0;
        self.enter(0, level);
    }

    /// [`release`](Self::release), with the shapes read by `shape`.
    ///
    /// See [the type's page](Self#shapes-you-read-yourself) for an example of reading shapes.
    pub fn release_by(&mut self, shape: impl Fn(S, f64) -> f64) {
        if self.released {
            return;
        }
        self.released = true;
        let Some(sustain) = self.sustain else {
            return;
        };
        let before = match self.stage {
            PointStage::Moving(at) => at <= sustain,
            PointStage::Sustain(_) => true,
            PointStage::Finished => false,
        };
        if before {
            self.enter(sustain + 1, self.level_by(shape).get());
        }
    }

    /// [`retarget`](Self::retarget), with the shapes read by `shape`.
    ///
    /// # Errors
    ///
    /// Returns a [`PointError`] for a list that [`start`](Self::start) would refuse. Nothing
    /// changes then.
    ///
    /// See [the type's page](Self#shapes-you-read-yourself) for an example of reading shapes.
    pub fn retarget_by(
        &mut self,
        points: EnvelopePoints<'_, S>,
        shape: impl Fn(S, f64) -> f64,
    ) -> Result<(), PointError> {
        let before = match self.stage {
            PointStage::Moving(at) => self.points.get(at).copied(),
            PointStage::Sustain(_) | PointStage::Finished => None,
        };
        self.load(points)?;
        match self.stage {
            PointStage::Sustain(at) => {
                if self.sustain == Some(at) && !self.released {
                    self.glide_to(self.points[at].level, self.level_by(&shape).get());
                } else {
                    self.after(at, self.level_by(&shape).get());
                }
            }
            PointStage::Finished => {
                if let Some(last) = self.points.last() {
                    self.glide_to(last.level, self.level_by(&shape).get());
                }
            }
            // An equal point leaves its segment as it is, a glide it was rewritten to included.
            PointStage::Moving(at) => {
                if self.points.get(at).copied() != before {
                    self.rewrite(at, &shape);
                }
            }
        }
        Ok(())
    }

    fn glide_frames(&self) -> f64 {
        exact_frames(GLIDE, self.rate)
    }

    /// Moves a resting level to `to`, keeping the stage.
    fn glide_to(&mut self, to: f64, level: f64) {
        if self.segment.end == to {
            return;
        }
        self.segment = Segment {
            start: level,
            end: to,
            frames: self.glide_frames().max(1.0),
            nominal: f64::INFINITY,
            shape: None,
        };
        (self.lead, self.count) = (0.0, 0);
    }

    fn rewrite(&mut self, at: usize, read: &impl Fn(S, f64) -> f64) {
        let level = self.level_by(read).get();
        let elapsed = self.lead + self.count as f64;
        let old = self.segment;
        let Some(&point) = self.points.get(at) else {
            self.finish(level);
            return;
        };
        let way = if old.frames > 0.0 {
            (elapsed / old.frames).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let share = if old.nominal > 0.0 && old.nominal.is_finite() {
            (old.frames / old.nominal).min(1.0)
        } else {
            1.0
        };
        let same = point.level == old.end && old.shape == Some(point.shape);
        let (mut frames, mut start, mut lead) = if same {
            let frames = share * point.frames;
            (frames, old.start, way * frames)
        } else {
            ((1.0 - way) * share * point.frames, level, 0.0)
        };
        let now = if same {
            Segment {
                start,
                frames,
                shape: Some(point.shape),
                ..old
            }
            .level_after(lead, read)
        } else {
            level
        };
        // Never faster than the whole scale in the glide. A segment that keeps its end and was
        // already on its way to end sooner may.
        let mut least = (point.level - now).abs() * self.glide_frames();
        if point.level == old.end {
            least = least.min(old.frames - elapsed);
        }
        let mut shape = Some(point.shape);
        if frames - lead < least {
            (frames, start, lead, shape) = (least, now, 0.0, None);
        }
        self.segment = Segment {
            start,
            end: point.level,
            frames,
            nominal: point.frames,
            shape,
        };
        (self.lead, self.count) = (lead, 0);
        if self.is_segment_over(lead) {
            self.after(at, point.level);
        }
    }

    fn is_segment_over(&self, elapsed: f64) -> bool {
        elapsed >= self.segment.frames * (1.0 - END_TOLERANCE)
    }

    /// Whether the repeated segments take a frame or more.
    fn repeat_takes_time(&self, from: usize, sustain: usize) -> bool {
        self.points[from + 1..=sustain]
            .iter()
            .map(|point| point.frames)
            .sum::<f64>()
            >= 1.0
    }

    /// The segment that follows the one ending at point `at`, from `level`.
    fn after(&mut self, at: usize, level: f64) {
        if !self.released && self.sustain == Some(at) {
            if let Some(repeat) = self.repeat
                && repeat.times.is_none_or(|n| self.repeated < n.get())
                && self.repeat_takes_time(repeat.from, at)
            {
                self.repeated = self.repeated.saturating_add(1);
                self.enter(repeat.from + 1, level);
                return;
            }
            self.stage = PointStage::Sustain(at);
            self.rest_at(level);
            return;
        }
        self.enter(at + 1, level);
    }

    fn rest_at(&mut self, level: f64) {
        self.segment = Segment {
            start: level,
            end: level,
            frames: f64::INFINITY,
            nominal: f64::INFINITY,
            shape: None,
        };
        (self.lead, self.count) = (0.0, 0);
    }

    fn finish(&mut self, level: f64) {
        self.stage = PointStage::Finished;
        self.rest_at(level);
    }

    /// Enters the segment that ends at point `at` from `level`, passing over those of no time.
    fn enter(&mut self, mut at: usize, level: f64) {
        let mut level = level;
        while let Some(&point) = self.points.get(at) {
            if point.frames > 0.0 {
                self.stage = PointStage::Moving(at);
                self.segment = Segment {
                    start: level,
                    end: point.level,
                    frames: point.frames,
                    nominal: point.frames,
                    shape: Some(point.shape),
                };
                (self.lead, self.count) = (0.0, 0);
                return;
            }
            level = point.level;
            if !self.released && self.sustain == Some(at) {
                // A repeat of no time is not taken, so this rests.
                return self.after(at, level);
            }
            at += 1;
        }
        self.finish(level);
    }

    /// Moves on by `frames`, as that many one-frame calls would, bit for bit.
    ///
    /// A resting envelope takes constant time. A moving one costs a short search for each segment
    /// it passes.
    ///
    /// See [`PointEnvelope`] for an example.
    pub fn advance(&mut self, frames: Samples) {
        let mut left = frames.get() as u64;
        loop {
            let reach = self.count.saturating_add(left);
            if !self.is_segment_over(self.lead + reach as f64) {
                self.count = reach;
                return;
            }
            let (mut low, mut end) = (self.count, reach);
            while low < end {
                let mid = low + (end - low) / 2;
                if self.is_segment_over(self.lead + mid as f64) {
                    end = mid;
                } else {
                    low = mid + 1;
                }
            }
            left -= end - self.count;
            let over = (self.lead + end as f64 - self.segment.frames).max(0.0);
            let level = self.segment.end;
            match self.stage {
                PointStage::Moving(at) => {
                    self.after(at, level);
                    if matches!(self.stage, PointStage::Moving(_)) {
                        self.lead = over;
                    }
                }
                // The end of a glide of a resting level.
                PointStage::Sustain(_) | PointStage::Finished => self.rest_at(level),
            }
        }
    }

    /// [`process`](Self::process), with the shapes read by `shape`.
    ///
    /// See [the type's page](Self#shapes-you-read-yourself) for an example of reading shapes.
    pub fn process_by<F: Real>(&mut self, levels: &mut [F], shape: impl Fn(S, f64) -> f64) {
        for out in levels {
            *out = F::from_design(self.level_by(&shape).get());
            self.advance(Samples::new(1));
        }
    }

    /// Returns the level now, with the shape read by `shape`.
    ///
    /// See [the type's page](Self#shapes-you-read-yourself) for an example.
    #[must_use]
    pub fn level_by(&self, shape: impl Fn(S, f64) -> f64) -> Bipolar {
        Bipolar::clamped(
            self.segment
                .level_after(self.lead + self.count as f64, &shape),
        )
    }

    /// Returns where the envelope is.
    #[must_use]
    pub fn stage(&self) -> PointStage {
        self.stage
    }

    /// Returns `true` once every segment has run.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.stage == PointStage::Finished
    }
}

impl<S: SegmentShape> PointEnvelope<S> {
    /// Starts again from the current level, with the key down. Before a [`start`](Self::start) it
    /// does nothing.
    pub fn retrigger(&mut self) {
        self.retrigger_by(S::at);
    }

    /// Lets the key go: the envelope moves on past the sustain point from its current level.
    ///
    /// A second release, or a release with no sustain point, does nothing.
    pub fn release(&mut self) {
        self.release_by(S::at);
    }

    /// Takes `points` from this frame on, keeping the level.
    ///
    /// See [the rules](Self#points-that-change-while-it-sounds). The sustain point and repeat apply
    /// from here on. Points equal to the current ones change nothing. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns a [`PointError`] for a list that [`start`](Self::start) would refuse. Nothing
    /// changes then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Law;
    /// use tutti_dsp_synthesis::{EnvelopePoint, EnvelopePoints, PointEnvelope};
    /// use tutti_units::{Bipolar, SampleRate, Seconds};
    ///
    /// let point = [EnvelopePoint {
    ///     time: Seconds::new(0.1),
    ///     level: Bipolar::new(1.0).unwrap(),
    ///     shape: Law::Linear,
    /// }];
    /// let points = EnvelopePoints { points: &point, sustain: None, repeat: None };
    /// let mut envelope = PointEnvelope::new(4, SampleRate::HZ_48000);
    /// envelope.start(points)?;
    /// let before = envelope.level();
    /// envelope.retarget(points)?; // the same points: nothing changes
    /// assert_eq!(envelope.level(), before);
    /// # Ok::<(), tutti_dsp_synthesis::PointError>(())
    /// ```
    pub fn retarget(&mut self, points: EnvelopePoints<'_, S>) -> Result<(), PointError> {
        self.retarget_by(points, S::at)
    }

    /// Writes the level of each frame into `levels` and moves on.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Law;
    /// use tutti_dsp_synthesis::{EnvelopePoint, EnvelopePoints, PointEnvelope};
    /// use tutti_units::{Bipolar, SampleRate, Seconds};
    ///
    /// let point = [EnvelopePoint {
    ///     time: Seconds::new(0.004),
    ///     level: Bipolar::new(1.0).unwrap(),
    ///     shape: Law::Linear,
    /// }];
    /// let mut envelope = PointEnvelope::new(1, SampleRate::new(1_000.0).unwrap());
    /// envelope.start(EnvelopePoints { points: &point, sustain: None, repeat: None })?;
    /// let mut levels = [0.0f32; 5];
    /// envelope.process(&mut levels);
    /// assert_eq!(levels, [0.0, 0.25, 0.5, 0.75, 1.0]);
    /// # Ok::<(), tutti_dsp_synthesis::PointError>(())
    /// ```
    pub fn process<F: Real>(&mut self, levels: &mut [F]) {
        self.process_by(levels, S::at);
    }

    /// Returns the level now.
    #[must_use]
    pub fn level(&self) -> Bipolar {
        self.level_by(S::at)
    }
}

#[cfg(test)]
mod tests;
