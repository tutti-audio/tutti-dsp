use core::cell::Cell;

use tutti_buffers::{BlockMismatch, Float, PlanesMut, Sample};
use tutti_units::{ReadPosition, Samples};

use super::{Interpolation, ReadError, SamplePoint, SampleReader, Sparse, Weights};
use crate::FrameAccess;

/// A place in a sample as it plays, which may be before its first frame.
///
/// It counts frames from the sample's first frame in the direction of play, in units of `2^-32`
/// frames, like a [`ReadPosition`], and it is negative before that frame. Use it for
/// [`SampleReader::read_along`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_sample::PlaybackPosition;
/// use tutti_units::ReadPosition;
///
/// let half_a_frame_early = PlaybackPosition::new(-(1 << 31));
/// assert!(half_a_frame_early < PlaybackPosition::from(ReadPosition::ZERO));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaybackPosition(i128);

impl PlaybackPosition {
    /// Creates the position `count / 2^32` frames.
    ///
    /// See [`PlaybackPosition`] for an example.
    #[must_use]
    pub const fn new(count: i128) -> Self {
        Self(count)
    }

    /// Returns the position as a count of `2^-32` frames.
    ///
    /// See [`PlaybackPosition`] for an example.
    #[must_use]
    pub const fn get(self) -> i128 {
        self.0
    }
}

impl From<ReadPosition> for PlaybackPosition {
    fn from(position: ReadPosition) -> Self {
        Self(i128::from(position.get()))
    }
}

/// What one [`SampleReader::read_along`] did.
///
/// See [`SampleReader::read_along`] for an example.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadAlong {
    /// The output frames that reached an absent frame of the sample. They are silent.
    pub missing: Samples,
}

impl SampleReader {
    /// Fills `out` with the sample at a list of positions, one for each output frame.
    ///
    /// Use it when you decide where each frame comes from, such as for scratching or
    /// time-stretching. The reader does not move, and no output frame depends on the block it is
    /// in. The layout's loop and repeats fold each position as [`locate`](Self::locate) does, and a
    /// released key stays released. A position before 0, or past the region with no loop left,
    /// reads silence.
    ///
    /// `positions` has one entry more than `out` has frames: the last is where the path goes after
    /// the block. A sinc takes its cutoff from the distance from each position to the next. So give
    /// the positions of one continuous path. Where the path jumps, make a separate call, with the
    /// entry after the last position before the jump being where the path was going.
    ///
    /// # Absent frames
    ///
    /// The frames come from `sample`, which may not have them all. An output frame whose
    /// interpolation asks for an absent frame, its crossfade's lead-in included, is silent in every
    /// channel, and `missing` says which these are, one flag for each output frame. A frame silent
    /// because of its position is not missing: nothing is asked for it.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::SampleFrames`] when `sample` is not as long as the layout, and
    /// [`ReadError::Block`] when `out` has another width than `sample`, or `positions` or `missing`
    /// has another length than the block takes. A refused read writes nothing.
    ///
    /// # Examples
    ///
    /// Reading every one and a half frames, starting a frame before the sample:
    ///
    /// ```
    /// use tutti_buffers::{Planes, PlanesMut};
    /// use tutti_dsp_sample::{Interpolation, PlaybackPosition, SampleLayout, SampleReader};
    /// use tutti_units::Samples;
    ///
    /// let sample = [0.0f32, 0.25, 0.5, 0.75];
    /// let reader = SampleReader::new(SampleLayout::new(Samples::new(4))?);
    ///
    /// // Five positions for four frames: -1, 0.5, 2, 3.5 and 5.
    /// let positions: [PlaybackPosition; 5] =
    ///     core::array::from_fn(|n| PlaybackPosition::new((3 * n as i128 - 2) << 31));
    /// let mut out = [9.0f32; 4];
    /// let mut missing = [false; 4];
    /// let read = reader.read_along(
    ///     &Planes::mono(&sample),
    ///     Interpolation::Linear,
    ///     &positions,
    ///     &mut PlanesMut::mono(&mut out),
    ///     &mut missing,
    /// )?;
    /// assert_eq!(out, [0.0, 0.125, 0.5, 0.375]);
    /// assert_eq!(read.missing, Samples::ZERO);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_along<F: Float, A: FrameAccess + ?Sized>(
        &self,
        sample: &A,
        interpolation: Interpolation<'_, F>,
        positions: &[PlaybackPosition],
        out: &mut PlanesMut<'_, F>,
        missing: &mut [bool],
    ) -> Result<ReadAlong, ReadError>
    where
        A::Sample: SamplePoint<F>,
    {
        if sample.frames().get() != self.path.frames {
            return Err(ReadError::SampleFrames {
                expected: self.layout.frames(),
                found: sample.frames(),
            });
        }
        if out.channels() != sample.channels() {
            return Err(ReadError::Block(BlockMismatch::Output {
                expected: sample.channels(),
                found: out.channels(),
            }));
        }
        let frames = out.frames().get();
        for (found, expected) in [(positions.len(), frames + 1), (missing.len(), frames)] {
            if found != expected {
                return Err(ReadError::Block(BlockMismatch::Frames {
                    expected: Samples::new(expected),
                    found: Samples::new(found),
                }));
            }
        }

        let channels = sample.channels().count();
        let mut probe = self.clone();
        let mut weights = Weights::new();
        let mut lost = 0;
        // Whether a whole position, a frame before the next, reads that frame as it is stored.
        let copies = match interpolation {
            Interpolation::Linear | Interpolation::CubicHermite => true,
            Interpolation::Sinc(band) => band.gives_frames(1.0),
        };
        let one = i128::from(super::FRAME);
        let a_frame_on = |n: usize| positions[n + 1].get() - positions[n].get() == one;
        let mut n = 0;
        while n < frames {
            let (at, next) = (positions[n].get(), positions[n + 1].get());
            if copies && at >= 0 && at % one == 0 && a_frame_on(n) {
                probe.locate(ReadPosition::new(u64::try_from(at).unwrap_or(u64::MAX)));
                if let Some((from, most)) = probe.straight() {
                    let most = most.min(frames - n);
                    let mut count = 1;
                    while count < most && a_frame_on(n + count) {
                        count += 1;
                    }
                    for c in 0..channels {
                        let piece = sample.frames_from(c, from);
                        count = count.min(piece.map_or(0, <[_]>::len));
                    }
                    if count > 0 {
                        for c in 0..channels {
                            let Some(piece) = sample.frames_from(c, from) else {
                                continue;
                            };
                            let out = &mut out.plane_mut(c)[n..n + count];
                            for (out, &value) in out.iter_mut().zip(piece) {
                                *out = value.convert_to();
                            }
                        }
                        missing[n..n + count].fill(false);
                        n += count;
                        continue;
                    }
                }
            }
            // A position past what a `ReadPosition` counts stays at its end.
            let sounds = at >= 0 && {
                probe.locate(ReadPosition::new(u64::try_from(at).unwrap_or(u64::MAX)));
                !probe.is_ended()
            };
            let absent = Cell::new(false);
            if sounds {
                let step = next.abs_diff(at) as f64 / ReadPosition::COUNTS_PER_FRAME;
                for c in 0..channels {
                    let channel = Sparse {
                        sample,
                        channel: c,
                        absent: &absent,
                    };
                    out.plane_mut(c)[n] = probe.frame(&channel, interpolation, step, &mut weights);
                }
            }
            if !sounds || absent.get() {
                for c in 0..channels {
                    out.plane_mut(c)[n] = F::ZERO;
                }
            }
            missing[n] = absent.get();
            lost += usize::from(absent.get());
            n += 1;
        }
        Ok(ReadAlong {
            missing: Samples::new(lost),
        })
    }
}

#[cfg(test)]
mod tests;
