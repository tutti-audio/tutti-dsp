use core::num::NonZeroUsize;
use core::ops::Range;

use tutti_dsp_interpolation::FadeLaw;
use tutti_units::Samples;

/// The blend at the end of each pass of a loop.
///
/// Over the last `frames` frames of a pass, the tail of the loop fades out and the material one
/// loop length earlier, which leads into the loop's start, fades in. The frame before the wrap is
/// then almost all lead-in, so the step across the wrap is the sample's own step into the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crossfade {
    /// How long the blend lasts, in frames of the sample.
    pub frames: NonZeroUsize,
    /// The two gains: equal amplitude where the tail and the lead-in are in phase, equal power
    /// where they are not.
    pub law: FadeLaw,
}

/// A loop over the stored frames `start..end`, with or without a [`Crossfade`].
///
/// `end` is the first frame after the loop: it is equivalent to `start` and is not played while
/// the loop goes round (the loop points of SoundFont 2.04, section 6.3).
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
pub struct Loop {
    start: Samples,
    end: Samples,
    crossfade: Option<Crossfade>,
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
}

impl Loop {
    /// Creates the loop over `span`, with no crossfade.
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
        })
    }

    /// Returns this loop with `crossfade` at the end of each pass.
    ///
    /// The lead-in it blends in must exist in the sample; [`SampleLayout::with_loop`] checks that.
    ///
    /// # Errors
    ///
    /// [`LoopError::CrossfadeLongerThanLoop`] when the crossfade is longer than the loop.
    pub fn with_crossfade(self, crossfade: Crossfade) -> Result<Self, LoopError> {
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
pub enum LoopMode {
    /// The region plays once.
    #[default]
    NoLoop,
    /// The loop goes round for as long as the reader is read; a release does not end it.
    Continuous(Loop),
    /// The loop goes round while the key is down. After [`release`](crate::SampleReader::release)
    /// the position passes the loop's end and plays on to the end of the region.
    UntilRelease(Loop),
}

/// Which way a sample is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
/// before the region does. A crossfade needs as many frames before the loop, in the direction of
/// play, as it is long: set [`Direction::Reverse`] before a loop whose lead-in lies only after its
/// stored end.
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
    /// The sample has fewer frames before the loop, in the direction of play, than the crossfade
    /// blends in.
    #[error("a crossfade of {crossfade} frames has a lead-in of {available}")]
    NoLeadIn {
        /// The crossfade asked for.
        crossfade: Samples,
        /// The frames the sample has before the loop.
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
                let available = match self.direction {
                    Direction::Forward => looped.start,
                    Direction::Reverse => Samples::new(frames.get() - looped.end.get()),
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

#[cfg(test)]
mod tests;
