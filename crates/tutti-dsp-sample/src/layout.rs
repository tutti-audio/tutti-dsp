use core::num::{NonZeroU32, NonZeroUsize};
use core::ops::Range;

use tutti_dsp_interpolation::FadeLaw;
use tutti_units::Samples;

/// The blend at the end of each pass of a loop.
///
/// Over the last `frames` frames of a pass, the tail of the pass fades out and the material that
/// leads into the next pass, one loop length back along the pass, fades in: before the loop's start
/// for a [`LoopType::Forward`] loop, and after its end, read backwards, for a
/// [`LoopType::Backward`] one. The frame before the wrap is then almost all lead-in, so the step
/// across the wrap is the sample's own step. A [`LoopType::Alternating`] loop has no wrap and takes
/// no crossfade.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Crossfade {
    /// How long the blend lasts, in frames of the sample.
    pub frames: NonZeroUsize,
    /// The two gains: equal amplitude where the tail and the lead-in are in phase, equal power
    /// where they are not.
    pub law: FadeLaw,
}

/// The order a loop's frames are read in as it goes round: the three loop types of the RIFF
/// `smpl` chunk.
///
/// The sample plays forward from the region's start into the loop, so each type starts its own
/// order at the loop's last frame. Every order is measured in the direction of play
/// ([`Direction`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LoopType {
    /// Each pass plays the loop from its start to its end.
    #[default]
    Forward,
    /// The loop turns round at each of its two end frames, `end - 1` and `start`, and no frame is
    /// played twice at a turn. A repeat is one round trip, down to `start` and back to `end - 1`,
    /// so the sample goes on from the loop's end without a step.
    Alternating,
    /// Each pass plays the loop from its end to its start. A pass is the loop's frames read
    /// downward from `end - 2` to `start` and then `end - 1`, so the loop's frames are played once
    /// each and the sample goes on from `end - 1` to `end` when the loop finishes.
    Backward,
}

/// A loop over the stored frames `start..end`: its [`LoopType`], how many times it repeats, and a
/// [`Crossfade`] or none.
///
/// `end` is the first frame after the loop: it is equivalent to `start` and is not played while
/// the loop goes round (the loop points of SoundFont 2.04, section 6.3).
///
/// With the `serde` feature a loop saves as `start`, `end`, `crossfade`, `loop_type` and
/// `repeats`, and is read back through [`new`](Self::new), [`with_type`](Self::with_type),
/// [`with_crossfade`](Self::with_crossfade) and [`with_repeats`](Self::with_repeats), so a loop
/// with no frame or a crossfade that does not fit is refused with their [`LoopError`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_sample::Loop;
/// use tutti_units::Samples;
///
/// let looped = Loop::new(Samples::new(100)..Samples::new(400))?;
/// assert_eq!(looped.span(), Samples::new(100)..Samples::new(400));
/// assert!(Loop::new(Samples::new(400)..Samples::new(400)).is_err());
/// # Ok::<(), tutti_dsp_sample::LoopError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "LoopForm", try_from = "LoopForm")
)]
pub struct Loop {
    start: Samples,
    end: Samples,
    crossfade: Option<Crossfade>,
    loop_type: LoopType,
    repeats: Option<NonZeroU32>,
}

/// Why a [`Loop`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LoopError {
    /// The end is not after the start.
    #[error("a loop of {start}..{end} frames has no frame")]
    Empty {
        /// The start asked for.
        start: Samples,
        /// The end asked for.
        end: Samples,
    },
    /// The crossfade is longer than the loop.
    #[error("a crossfade of {crossfade} frames does not fit a loop of {length}")]
    CrossfadeLongerThanLoop {
        /// The crossfade asked for.
        crossfade: Samples,
        /// The loop's length.
        length: Samples,
    },
    /// A crossfade on a [`LoopType::Alternating`] loop, which has no wrap to blend.
    #[error("an alternating loop has no wrap to crossfade")]
    CrossfadeOnAlternating,
}

impl Loop {
    /// Creates the forward loop over `span`, repeating without end, with no crossfade.
    ///
    /// # Errors
    ///
    /// [`LoopError::Empty`] when `span.end` is not after `span.start`.
    pub fn new(span: Range<Samples>) -> Result<Self, LoopError> {
        if span.end <= span.start {
            return Err(LoopError::Empty {
                start: span.start,
                end: span.end,
            });
        }
        Ok(Self {
            start: span.start,
            end: span.end,
            crossfade: None,
            loop_type: LoopType::Forward,
            repeats: None,
        })
    }

    /// Returns this loop with `crossfade` at the end of each pass.
    ///
    /// The lead-in it blends in must exist in the sample; [`SampleLayout::with_loop`] checks that.
    ///
    /// # Errors
    ///
    /// [`LoopError::CrossfadeLongerThanLoop`] when the crossfade is longer than the loop, and
    /// [`LoopError::CrossfadeOnAlternating`] on an alternating one.
    pub fn with_crossfade(self, crossfade: Crossfade) -> Result<Self, LoopError> {
        if self.loop_type == LoopType::Alternating {
            return Err(LoopError::CrossfadeOnAlternating);
        }
        let length = Samples::new(self.end.get() - self.start.get());
        let frames = Samples::new(crossfade.frames.get());
        if frames > length {
            return Err(LoopError::CrossfadeLongerThanLoop {
                crossfade: frames,
                length,
            });
        }
        Ok(Self {
            crossfade: Some(crossfade),
            ..self
        })
    }

    /// Returns this loop read in the order of `loop_type`.
    ///
    /// # Errors
    ///
    /// [`LoopError::CrossfadeOnAlternating`] when a crossfaded loop is made alternating.
    pub fn with_type(self, loop_type: LoopType) -> Result<Self, LoopError> {
        if loop_type == LoopType::Alternating && self.crossfade.is_some() {
            return Err(LoopError::CrossfadeOnAlternating);
        }
        Ok(Self { loop_type, ..self })
    }

    /// Returns this loop repeating `repeats` times, after which the position goes on to the end
    /// of the region.
    ///
    /// The repeats are on top of what the sample plays of the loop on its way into it: a forward
    /// loop repeated 3 times is heard 4 times. A release ends a
    /// [`LoopMode::UntilRelease`] loop before its repeats are done; it does not end a
    /// [`LoopMode::Continuous`] one, which stops only when they are.
    #[must_use]
    pub fn with_repeats(self, repeats: NonZeroU32) -> Self {
        Self {
            repeats: Some(repeats),
            ..self
        }
    }

    /// The order the loop's frames are read in.
    #[must_use]
    pub fn loop_type(&self) -> LoopType {
        self.loop_type
    }

    /// How many times the loop repeats, or `None` for a loop that repeats without end.
    #[must_use]
    pub fn repeats(&self) -> Option<NonZeroU32> {
        self.repeats
    }

    /// The stored frames of the loop.
    #[must_use]
    pub fn span(&self) -> Range<Samples> {
        self.start..self.end
    }

    /// The crossfade, if the loop has one.
    #[must_use]
    pub fn crossfade(&self) -> Option<Crossfade> {
        self.crossfade
    }
}

/// How a sample loops: the sample modes of SoundFont 2.04 (generator 54).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LoopMode {
    /// The region plays once.
    #[default]
    NoLoop,
    /// The loop goes round for as long as the reader is read, or until its repeats are done; a
    /// release does not end it.
    Continuous(Loop),
    /// The loop goes round while the key is down and its repeats are not done. After [`release`](crate::SampleReader::release)
    /// the position passes the loop's end and plays on to the end of the region.
    UntilRelease(Loop),
}

/// Which way a sample is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Direction {
    /// From the first frame of the region to the last.
    #[default]
    Forward,
    /// From the last frame of the region to the first: the sample read backwards, with the region,
    /// the loop and its crossfade applied to the reversed signal.
    Reverse,
}

/// Which part of a sample of a given length plays, and how: a region, a [`LoopMode`] and a
/// [`Direction`], checked against each other.
///
/// The region and the loop are in stored frames, whatever the direction. The region bounds the
/// positions that sound; an interpolating read still reaches the sample's frames on either side of
/// it.
///
/// A loop must end at or before the region's end and after the region's start. It may start
/// before the region does. A crossfade needs as many frames as it is long beyond the loop, in the
/// direction of play: before it for a forward loop, after it for a backward one. So set
/// [`Direction::Reverse`] before a forward loop whose lead-in lies only after its stored end.
///
/// With the `serde` feature a layout saves as `frames`, `start`, `end`, `loop_mode` and
/// `direction`, and is read back through [`new`](Self::new) and the three `with_` methods, so a
/// layout that does not fit its sample is refused with their [`LayoutError`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_sample::{Loop, LoopMode, SampleLayout};
/// use tutti_units::Samples;
///
/// let looped = Loop::new(Samples::new(100)..Samples::new(400))?;
/// let layout = SampleLayout::new(Samples::new(1_000))?
///     .with_region(Samples::new(10)..Samples::new(900))?
///     .with_loop(LoopMode::UntilRelease(looped))?;
/// assert_eq!(layout.frames(), Samples::new(1_000));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SampleLayoutForm", try_from = "SampleLayoutForm")
)]
pub struct SampleLayout {
    frames: Samples,
    start: Samples,
    end: Samples,
    loop_mode: LoopMode,
    direction: Direction,
}

/// Why a [`SampleLayout`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutError {
    /// The sample is `2^32` frames or longer, past what a read position counts.
    #[error("a sample of {frames} frames is longer than a read position counts")]
    TooLong {
        /// The sample's length.
        frames: Samples,
    },
    /// The region's end is not after its start.
    #[error("a region of {start}..{end} frames has no frame")]
    EmptyRegion {
        /// The region's start.
        start: Samples,
        /// The region's end.
        end: Samples,
    },
    /// The region ends past the sample.
    #[error("a region ending at {end} is past a sample of {frames} frames")]
    RegionPastSample {
        /// The region's end.
        end: Samples,
        /// The sample's length.
        frames: Samples,
    },
    /// The loop ends past the region.
    #[error("a loop ending at {loop_end} is past a region ending at {end}")]
    LoopPastRegion {
        /// The loop's end.
        loop_end: Samples,
        /// The region's end.
        end: Samples,
    },
    /// The loop ends at or before the region's start.
    #[error("a loop ending at {loop_end} is before a region starting at {start}")]
    LoopBeforeRegion {
        /// The loop's end.
        loop_end: Samples,
        /// The region's start.
        start: Samples,
    },
    /// The sample has fewer frames beyond the loop, on the side the crossfade blends in from
    /// (before it for a forward loop, after it for a backward one, in the direction of play), than
    /// the crossfade is long.
    #[error("a crossfade of {crossfade} frames has a lead-in of {available}")]
    NoLeadIn {
        /// The crossfade asked for.
        crossfade: Samples,
        /// The frames the sample has on that side of the loop.
        available: Samples,
    },
}

/// A layout in playback positions: frames from the sample's first frame in the direction of play.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Path {
    pub(crate) frames: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) looped: Option<PathLoop>,
    pub(crate) reverse: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PathLoop {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) loop_type: LoopType,
    pub(crate) repeats: Option<NonZeroU32>,
    pub(crate) crossfade: Option<Crossfade>,
    pub(crate) until_release: bool,
}

impl SampleLayout {
    /// Creates the layout of a sample of `frames` frames: all of it, once, forward.
    ///
    /// # Errors
    ///
    /// [`LayoutError::TooLong`] for `2^32` frames or more, and [`LayoutError::EmptyRegion`] for
    /// none.
    pub fn new(frames: Samples) -> Result<Self, LayoutError> {
        Self {
            frames,
            start: Samples::ZERO,
            end: frames,
            loop_mode: LoopMode::NoLoop,
            direction: Direction::Forward,
        }
        .checked()
    }

    /// Returns this layout playing `region`: the start and end offsets of a sample.
    ///
    /// # Errors
    ///
    /// [`LayoutError::EmptyRegion`] or [`LayoutError::RegionPastSample`], or the error of a loop
    /// that no longer fits.
    pub fn with_region(self, region: Range<Samples>) -> Result<Self, LayoutError> {
        Self {
            start: region.start,
            end: region.end,
            ..self
        }
        .checked()
    }

    /// Returns this layout looping as `loop_mode` says.
    ///
    /// # Errors
    ///
    /// [`LayoutError::LoopPastRegion`], [`LayoutError::LoopBeforeRegion`] or
    /// [`LayoutError::NoLeadIn`].
    pub fn with_loop(self, loop_mode: LoopMode) -> Result<Self, LayoutError> {
        Self { loop_mode, ..self }.checked()
    }

    /// Returns this layout read in `direction`.
    ///
    /// # Errors
    ///
    /// [`LayoutError::NoLeadIn`] when the loop's crossfade has no lead-in that way.
    pub fn with_direction(self, direction: Direction) -> Result<Self, LayoutError> {
        Self { direction, ..self }.checked()
    }

    /// The length of the sample.
    #[must_use]
    pub fn frames(&self) -> Samples {
        self.frames
    }

    /// The stored frames that play.
    #[must_use]
    pub fn region(&self) -> Range<Samples> {
        self.start..self.end
    }

    /// How the sample loops.
    #[must_use]
    pub fn loop_mode(&self) -> LoopMode {
        self.loop_mode
    }

    /// Which way the sample is read.
    #[must_use]
    pub fn direction(&self) -> Direction {
        self.direction
    }

    fn looped(&self) -> Option<(Loop, bool)> {
        match self.loop_mode {
            LoopMode::NoLoop => None,
            LoopMode::Continuous(looped) => Some((looped, false)),
            LoopMode::UntilRelease(looped) => Some((looped, true)),
        }
    }

    fn checked(self) -> Result<Self, LayoutError> {
        let Self {
            frames, start, end, ..
        } = self;
        if frames.get() as u64 > u64::from(u32::MAX) {
            return Err(LayoutError::TooLong { frames });
        }
        if end <= start {
            return Err(LayoutError::EmptyRegion { start, end });
        }
        if end > frames {
            return Err(LayoutError::RegionPastSample { end, frames });
        }
        if let Some((looped, _)) = self.looped() {
            if looped.end > end {
                return Err(LayoutError::LoopPastRegion {
                    loop_end: looped.end,
                    end,
                });
            }
            if looped.end <= start {
                return Err(LayoutError::LoopBeforeRegion {
                    loop_end: looped.end,
                    start,
                });
            }
            if let Some(crossfade) = looped.crossfade {
                let before = looped.start;
                let after = Samples::new(frames.get() - looped.end.get());
                let available = match (looped.loop_type, self.direction) {
                    (LoopType::Backward, Direction::Forward) => after,
                    (LoopType::Backward, Direction::Reverse) => before,
                    (_, Direction::Forward) => before,
                    (_, Direction::Reverse) => after,
                };
                let crossfade = Samples::new(crossfade.frames.get());
                if crossfade > available {
                    return Err(LayoutError::NoLeadIn {
                        crossfade,
                        available,
                    });
                }
            }
        }
        Ok(self)
    }

    /// This layout in playback positions.
    pub(crate) fn path(&self) -> Path {
        let frames = self.frames.get();
        let reverse = self.direction == Direction::Reverse;
        let played = |span: Range<Samples>| {
            let (start, end) = (span.start.get(), span.end.get());
            if reverse {
                (frames - end, frames - start)
            } else {
                (start, end)
            }
        };
        let (start, end) = played(self.region());
        let looped = self.looped().map(|(looped, until_release)| {
            let (start, end) = played(looped.span());
            PathLoop {
                start,
                end,
                loop_type: looped.loop_type,
                repeats: looped.repeats,
                crossfade: looped.crossfade,
                until_release,
            }
        });
        Path {
            frames,
            start,
            end,
            looped,
            reverse,
        }
    }
}

/// The saved form of [`Loop`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Loop")]
struct LoopForm {
    start: Samples,
    end: Samples,
    crossfade: Option<Crossfade>,
    loop_type: LoopType,
    repeats: Option<NonZeroU32>,
}

#[cfg(feature = "serde")]
impl From<Loop> for LoopForm {
    fn from(looped: Loop) -> Self {
        Self {
            start: looped.start,
            end: looped.end,
            crossfade: looped.crossfade,
            loop_type: looped.loop_type,
            repeats: looped.repeats,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<LoopForm> for Loop {
    type Error = LoopError;

    fn try_from(form: LoopForm) -> Result<Self, LoopError> {
        let mut looped = Self::new(form.start..form.end)?.with_type(form.loop_type)?;
        if let Some(crossfade) = form.crossfade {
            looped = looped.with_crossfade(crossfade)?;
        }
        if let Some(repeats) = form.repeats {
            looped = looped.with_repeats(repeats);
        }
        Ok(looped)
    }
}

/// The saved form of [`SampleLayout`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "SampleLayout")]
struct SampleLayoutForm {
    frames: Samples,
    start: Samples,
    end: Samples,
    loop_mode: LoopMode,
    direction: Direction,
}

#[cfg(feature = "serde")]
impl From<SampleLayout> for SampleLayoutForm {
    fn from(layout: SampleLayout) -> Self {
        Self {
            frames: layout.frames,
            start: layout.start,
            end: layout.end,
            loop_mode: layout.loop_mode,
            direction: layout.direction,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SampleLayoutForm> for SampleLayout {
    type Error = LayoutError;

    fn try_from(form: SampleLayoutForm) -> Result<Self, LayoutError> {
        Self::new(form.frames)?
            .with_direction(form.direction)?
            .with_region(form.start..form.end)?
            .with_loop(form.loop_mode)
    }
}

#[cfg(test)]
mod tests;
