use tutti_buffers::{BlockMismatch, Float, I24, Planes, PlanesMut, Sample};
use tutti_dsp_interpolation::{Modulation, cubic_hermite, lerp};
use tutti_units::{ReadPosition, Real, SampleSpan, Samples};

use crate::layout::Path;
use crate::{BandLimit, ReadRate, SampleLayout};

/// One frame of a read position, in its counts.
const FRAME: u64 = 1 << ReadPosition::FRACTION_BITS;

/// How a [`SampleReader`] reads between two frames.
///
/// At rate 1 from a whole frame, each gives the stored frames (the sinc with a cutoff of 1, to
/// rounding).
#[derive(Clone, Copy, Debug)]
pub enum Interpolation<'a, F> {
    /// The line between the two frames around the position. It does not band-limit.
    Linear,
    /// The Catmull-Rom cubic through the four frames around the position
    /// ([`cubic_hermite`]). It does not band-limit.
    CubicHermite,
    /// A windowed sinc whose cutoff follows the rate up to [`BandLimit::max_rate`].
    Sinc(&'a BandLimit<F>),
}

mod sealed {
    pub trait Sealed<F> {}
}

/// A stored format a reader of `F` reads: `F` itself, or `i16`, [`I24`] or `i32`, whose full
/// scale reads as 1.
///
/// Float data of the other width is not read: converting it is the caller's choice.
pub trait SamplePoint<F: Float>: Sample + sealed::Sealed<F> {}

impl sealed::Sealed<f32> for f32 {}
impl SamplePoint<f32> for f32 {}
impl sealed::Sealed<f64> for f64 {}
impl SamplePoint<f64> for f64 {}
impl<F: Float> sealed::Sealed<F> for i16 {}
impl<F: Float> SamplePoint<F> for i16 {}
impl<F: Float> sealed::Sealed<F> for I24 {}
impl<F: Float> SamplePoint<F> for I24 {}
impl<F: Float> sealed::Sealed<F> for i32 {}
impl<F: Float> SamplePoint<F> for i32 {}

/// What one [`SampleReader::read`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Read {
    /// The frames at the start of the block that came from the sample. The rest of the block is
    /// silence.
    pub frames: Samples,
    /// How many of those frames had a modulated rate outside [`ReadRate`]'s range and were read at
    /// the nearest rate of the range.
    pub saturated: Samples,
}

/// Why a [`SampleReader::read`] was refused. A refused read writes nothing and does not move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ReadError {
    /// The sample is not as long as the layout says.
    #[error("the sample has {found} frames; its layout is of {expected}")]
    SampleFrames {
        /// The layout's length.
        expected: Samples,
        /// The sample's length.
        found: Samples,
    },
    /// The output has another width than the sample, or the modulation is shorter than the block.
    #[error(transparent)]
    Block(#[from] BlockMismatch),
}

/// Where the key that started a sample is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Down,
    /// Released inside a crossfade: the loop goes round once more.
    LastPass,
    Released,
}

/// Reads a sample at a position that moves by a rate, and loops it as its [`SampleLayout`] says.
///
/// The reader holds a position and no audio: the sample is passed to each
/// [`read`](Self::read), as planes of one length, and every plane is read at the same position.
/// Samples that must keep step but lie apart, such as a SoundFont's linked stereo pair, take a
/// reader each and the same rate and modulation.
///
/// **Positions** are *playback* positions: frames from the sample's first frame in the direction of
/// play, in counts of `2^-32` frames. A frame sounds while its position is below the region's end,
/// or while the loop goes round; after that the output is silence.
///
/// **Loops.** A hard loop `s..e` is read as the sequence that repeats `s..e` for ever, so the
/// frames an interpolation reaches across the seam are the ones that play there, for every kernel.
/// With a [`Crossfade`](crate::Crossfade), the last frames of each pass are two positions blended,
/// this one and the one a loop length earlier, by the crossfade's gains.
///
/// **Outside the sample** an interpolation reads silence.
///
/// Nothing allocates, locks or waits.
///
/// # Examples
///
/// A four-frame sample, looped, read at twice its rate:
///
/// ```
/// use tutti_buffers::{Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_sample::{Interpolation, Loop, LoopMode, ReadRate, SampleLayout, SampleReader};
/// use tutti_units::Samples;
///
/// let sample = [0.0f32, 0.25, 0.5, 0.75];
/// let layout = SampleLayout::new(Samples::new(4))?
///     .with_loop(LoopMode::Continuous(Loop::new(Samples::ZERO..Samples::new(4))?))?;
/// let mut reader = SampleReader::new(layout);
///
/// let still = [0.0f32; 4];
/// let mut out = [0.0f32; 4];
/// let read = reader.read(
///     Planes::mono(&sample),
///     Interpolation::Linear,
///     ReadRate::new(2.0).unwrap(),
///     Modulation { law: Offset::Octaves, frames: &still },
///     &mut PlanesMut::mono(&mut out),
/// )?;
/// assert_eq!(out, [0.0, 0.5, 0.0, 0.5]);
/// assert_eq!(read.frames, Samples::new(4));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct SampleReader {
    layout: SampleLayout,
    path: Path,
    /// The playback position, in counts.
    position: u64,
    /// Whether the position is on the loop by having gone round.
    wrapped: bool,
    key: Key,
}

/// The frames of one plane as an interpolation reaches them.
struct Taps<'a, S> {
    plane: &'a [S],
    reverse: bool,
    /// The loop's first and end frames.
    span: (i64, i64),
    /// Whether a frame at or past the loop's end is the loop's.
    ahead: bool,
    /// Whether a frame before the loop's start is the loop's.
    behind: bool,
}

impl<S: Sample> Taps<'_, S> {
    #[inline]
    fn at<F: Float>(&self, frame: i64) -> F {
        let (start, end) = self.span;
        let frame = if (self.ahead && frame >= end) || (self.behind && frame < start) {
            start + (frame - start).rem_euclid(end - start)
        } else {
            frame
        };
        let len = self.plane.len() as i64;
        if frame < 0 || frame >= len {
            return F::ZERO;
        }
        let index = if self.reverse { len - 1 - frame } else { frame };
        self.plane[index as usize].convert_to()
    }

    /// The signal `fraction` counts past `frame`, read at `rate`.
    #[inline]
    fn interpolate<F: Float>(
        &self,
        interpolation: Interpolation<'_, F>,
        frame: i64,
        fraction: u64,
        rate: f64,
    ) -> F {
        let t = F::from_fraction_bits(fraction << ReadPosition::FRACTION_BITS);
        match interpolation {
            Interpolation::Linear if fraction == 0 => self.at(frame),
            Interpolation::Linear => lerp(self.at(frame), self.at(frame + 1), t),
            Interpolation::CubicHermite if fraction == 0 => self.at(frame),
            Interpolation::CubicHermite => cubic_hermite(
                self.at(frame - 1),
                self.at(frame),
                self.at(frame + 1),
                self.at(frame + 2),
                t,
            ),
            Interpolation::Sinc(band) => {
                let offset = fraction as f64 / FRAME as f64;
                let scale = band.scale(rate);
                let reach = band.half_width() / scale;
                let first = <f64 as Real>::ceil(offset - reach) as i64;
                let last = <f64 as Real>::floor(offset + reach) as i64;
                let mut sum = F::ZERO;
                for k in first..=last {
                    let distance = <f64 as Real>::abs(k as f64 - offset);
                    sum += band.weight(distance * scale) * self.at(frame + k);
                }
                sum * F::from_design(scale)
            }
        }
    }
}

impl SampleReader {
    /// A reader at the start of `layout`'s region, with the key down.
    #[must_use]
    pub fn new(layout: SampleLayout) -> Self {
        let path = layout.path();
        Self {
            layout,
            path,
            position: path.start as u64 * FRAME,
            wrapped: false,
            key: Key::Down,
        }
    }

    /// The layout this reads.
    #[must_use]
    pub fn layout(&self) -> SampleLayout {
        self.layout
    }

    /// The playback position of the next frame.
    #[must_use]
    pub fn position(&self) -> ReadPosition {
        ReadPosition::new(self.position)
    }

    /// Whether no further frame will sound.
    #[must_use]
    pub fn is_ended(&self) -> bool {
        !self.is_looping() && self.position >= self.path.end as u64 * FRAME
    }

    /// Releases the key, which ends the loop of a
    /// [`LoopMode::UntilRelease`](crate::LoopMode::UntilRelease) and nothing else.
    ///
    /// The position passes the loop's end the next time it reaches it (SoundFont 2.04, section
    /// 9.1.2). A release inside a crossfade lets that pass finish its blend and wrap, and the pass
    /// after it goes through.
    pub fn release(&mut self) {
        let Some(looped) = self.path.looped else {
            return;
        };
        if !looped.until_release || self.key != Key::Down {
            return;
        }
        let blending = looped.crossfade.is_some_and(|fade| {
            let before = (looped.end - fade.frames.get() - 1) as u64 * FRAME;
            self.position > before && self.position < looped.end as u64 * FRAME
        });
        self.key = if blending {
            Key::LastPass
        } else {
            Key::Released
        };
    }

    /// Moves to `position`, a playback position counted as if the sample played straight on: while
    /// the loop goes round, a position at or past the loop's end is folded onto the loop. It does
    /// not undo a release.
    pub fn locate(&mut self, position: ReadPosition) {
        self.position = position.get();
        self.wrapped = false;
        self.fold();
    }

    /// Fills `out` with the next frames of `sample`.
    ///
    /// The position moves by `rate` for each frame, moved by `modulation`'s offset for that frame
    /// ([`Offset::Octaves`](tutti_dsp_interpolation::Offset::Octaves) for pitch). A frame whose
    /// offset is not finite, or whose result is not, moves at `rate` ([`Modulation::apply`]). A
    /// rate the offset takes outside [`ReadRate`]'s range is limited to it and counted in
    /// [`Read::saturated`].
    ///
    /// # Errors
    ///
    /// [`ReadError::SampleFrames`] when `sample` is not as long as the layout, and
    /// [`ReadError::Block`] when `out` has another width than `sample` or `modulation` is shorter
    /// than `out`.
    pub fn read<F: Float, S: SamplePoint<F>>(
        &mut self,
        sample: Planes<'_, S>,
        interpolation: Interpolation<'_, F>,
        rate: ReadRate,
        modulation: Modulation<'_, F>,
        out: &mut PlanesMut<'_, F>,
    ) -> Result<Read, ReadError> {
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
        let frames = out.frames();
        modulation.check(frames)?;
        let still = modulation.is_zero(frames);

        let mut played = 0;
        let mut saturated = 0;
        while played < frames.get() && !self.is_ended() {
            let mut at = rate;
            if !still {
                let moved = modulation.apply(rate.get(), played);
                at = ReadRate::clamped(moved);
                saturated += usize::from(ReadRate::new(moved).is_none());
            }
            for c in 0..sample.channels().count() {
                out.plane_mut(c)[played] = self.frame(sample.plane(c), interpolation, at.get());
            }
            self.advance(at);
            played += 1;
        }
        for c in 0..sample.channels().count() {
            out.plane_mut(c)[played..].fill(F::ZERO);
        }
        Ok(Read {
            frames: Samples::new(played),
            saturated: Samples::new(saturated),
        })
    }

    fn is_looping(&self) -> bool {
        // Only a release of a loop that ends on one leaves the key `Released`.
        self.path.looped.is_some() && self.key != Key::Released
    }

    /// The frame of `plane` at the position.
    #[inline]
    fn frame<F: Float, S: Sample>(
        &self,
        plane: &[S],
        interpolation: Interpolation<'_, F>,
        rate: f64,
    ) -> F {
        let whole = (self.position >> ReadPosition::FRACTION_BITS) as i64;
        let fraction = self.position % FRAME;
        let looping = self.is_looping();
        let mut taps = Taps {
            plane,
            reverse: self.path.reverse,
            span: (0, 1),
            ahead: false,
            behind: false,
        };
        let Some(looped) = self.path.looped else {
            return taps.interpolate(interpolation, whole, fraction, rate);
        };
        taps.span = (looped.start as i64, looped.end as i64);
        taps.ahead = looping;
        // What played before a hard loop's start, once round, is the loop's end. Before a
        // crossfaded one it is the lead-in, which the sample holds there.
        taps.behind = self.wrapped && looped.crossfade.is_none() && whole >= looped.start as i64;
        let value = taps.interpolate(interpolation, whole, fraction, rate);

        let Some(fade) = looped.crossfade.filter(|_| looping) else {
            return value;
        };
        let length = fade.frames.get();
        let before = (looped.end - length - 1) as u64 * FRAME;
        if self.position <= before {
            return value;
        }
        let progress = (self.position - before) as f64 / FRAME as f64 / (length + 1) as f64;
        let (out, incoming) = fade.law.gains_at::<F>(progress);
        taps.ahead = false;
        taps.behind = false;
        let earlier = whole - (looped.end - looped.start) as i64;
        out * value + incoming * taps.interpolate(interpolation, earlier, fraction, rate)
    }

    fn advance(&mut self, rate: ReadRate) {
        let step = ReadPosition::from_span(SampleSpan::clamped(rate.get()));
        self.position = self.position.saturating_add(step.get());
        if self.fold() && self.key == Key::LastPass {
            self.key = Key::Released;
        }
    }

    /// Puts a position at or past the end of a loop that goes round back onto it, and says whether
    /// it did.
    fn fold(&mut self) -> bool {
        let Some(looped) = self.path.looped else {
            return false;
        };
        let (start, end) = (looped.start as u64 * FRAME, looped.end as u64 * FRAME);
        if !self.is_looping() || self.position < end {
            return false;
        }
        self.position = start + (self.position - start) % (end - start);
        self.wrapped = true;
        true
    }
}

#[cfg(test)]
mod tests;
