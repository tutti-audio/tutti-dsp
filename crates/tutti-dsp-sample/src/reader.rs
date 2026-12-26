use core::cell::Cell;
use core::ops::Range;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, I24, Planes, PlanesMut, Sample};
use tutti_dsp_interpolation::{Modulation, cubic_hermite, lerp};
use tutti_units::{ReadPosition, Real, SampleSpan, Samples};

use crate::layout::{Path, PathLoop};
use crate::{BandLimit, Direction, FrameAccess, LayoutError, LoopType, ReadRate, SampleLayout};

mod along;
mod spans;
mod state;

pub use along::{PlaybackPosition, ReadAlong};
pub use spans::TouchedSpans;
pub use state::ReaderState;

/// One frame of a read position, in its counts.
const FRAME: u64 = 1 << ReadPosition::FRACTION_BITS;

/// How a [`SampleReader`] works out the sound between two stored frames (*interpolation*).
///
/// At rate 1 from a whole frame, each gives the stored frames (the sinc with a cutoff of 1, to
/// rounding).
///
/// # Examples
///
/// Reading halfway between two frames:
///
/// ```
/// use tutti_buffers::{Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_sample::{Interpolation, ReadRate, SampleLayout, SampleReader};
/// use tutti_units::Samples;
///
/// let sample = [0.0f32, 1.0, 0.0, 0.0];
/// let mut reader = SampleReader::new(SampleLayout::new(Samples::new(4))?);
/// let still = [0.0f32; 2];
/// let mut out = [0.0f32; 2];
/// reader.read(
///     Planes::mono(&sample),
///     Interpolation::Linear,
///     ReadRate::new(0.5).unwrap(),
///     Modulation { law: Offset::Octaves, frames: &still },
///     &mut PlanesMut::mono(&mut out),
/// )?;
/// assert_eq!(out, [0.0, 0.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub enum Interpolation<'a, F> {
    /// A straight line between the two frames around the position. The cheapest, and it does not
    /// filter out what aliases.
    Linear,
    /// A smooth curve (Catmull-Rom) through the four frames around the position, by
    /// [`cubic_hermite`]. It does not filter out what aliases either.
    CubicHermite,
    /// A windowed sinc that filters out what would alias, up to [`BandLimit::max_rate`].
    Sinc(&'a BandLimit<F>),
}

mod sealed {
    pub trait Sealed<F> {}
}

/// A format a sample can be stored in, for reading into `F`.
///
/// These are `F` itself, `i16`, [`I24`] and `i32`, whose full scale (the largest value) reads as 1.
/// Float data of the other width is not read: converting it is the caller's choice. You do not
/// implement this trait.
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
///
/// See [`SampleReader`] for an example.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Read {
    /// The frames at the start of the block that came from the sample. The rest of the block is
    /// silence.
    pub frames: Samples,
    /// How many of those frames had a modulated rate outside [`ReadRate`]'s range and were read at
    /// the nearest rate of the range.
    pub saturated: Samples,
}

/// Why a read was refused. A refused read writes nothing and does not move the reader.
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
    /// The output has another width than the sample, or the modulation or a flag list is the wrong
    /// length.
    #[error(transparent)]
    Block(#[from] BlockMismatch),
}

/// What a loop's positions are, in frames, and how it goes back to the sample.
#[derive(Clone, Copy)]
struct Cycle {
    /// The path frame each pass starts from: the loop's start, or its last frame for the types
    /// that turn round there.
    anchor: i64,
    /// The path frames of one pass.
    period: i64,
    /// The wraps a counted loop takes.
    wraps: u64,
    /// What a position past the loop's last pass is moved back by to lie on the sample.
    shift: i64,
    start: i64,
    length: i64,
    loop_type: LoopType,
}

impl Cycle {
    fn new(looped: PathLoop) -> Self {
        let (start, length) = (looped.start as i64, (looped.end - looped.start) as i64);
        let (anchor, period) = match looped.loop_type {
            LoopType::Forward => (start, length),
            LoopType::Alternating => (start + length - 1, (2 * (length - 1)).max(1)),
            LoopType::Backward => (start + length - 1, length),
        };
        let repeats = looped.repeats.map_or(u64::MAX, |n| u64::from(n.get()));
        let (wraps, shift) = match looped.loop_type {
            LoopType::Forward => (repeats, 0),
            // The first pass is entered from the sample, not by a wrap.
            _ if looped.repeats.is_some() => (repeats - 1, period),
            _ => (repeats, period),
        };
        Self {
            anchor,
            period,
            wraps,
            shift,
            start,
            length,
            loop_type: looped.loop_type,
        }
    }

    /// The position where the pass wraps.
    fn wrap(&self) -> i64 {
        self.anchor + self.period
    }

    /// The stored path frame the loop plays at path frame `n`.
    #[inline]
    fn frame(&self, n: i64) -> i64 {
        match self.loop_type {
            LoopType::Forward => self.start + (n - self.start).rem_euclid(self.length),
            LoopType::Backward => self.anchor - (n - self.anchor).rem_euclid(self.length),
            LoopType::Alternating => {
                let turn = (n - self.anchor).rem_euclid(self.period);
                if turn < self.length {
                    self.anchor - turn
                } else {
                    self.start + turn - (self.length - 1)
                }
            }
        }
    }

    /// Whether the loop reads downward from path frame `n` to the next.
    fn falls_at(&self, n: i64) -> bool {
        match self.loop_type {
            LoopType::Forward => false,
            LoopType::Backward => true,
            LoopType::Alternating => (n - self.anchor).rem_euclid(self.period) < self.length - 1,
        }
    }
}

/// How the positions of a reader map onto the sample: see [`Cycle`].
#[derive(Clone, Copy)]
struct Course {
    cycle: Cycle,
    /// From where the positions are the sample's again, moved back by the second number; `None`
    /// while the loop goes round.
    exit: Option<(i64, i64)>,
}

/// Where the key that started a sample is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Down,
    /// Released inside a crossfade: the loop goes round once more.
    LastPass,
    Released,
}

/// Plays a sample: a position that moves by a rate and loops as its [`SampleLayout`] says.
///
/// The reader holds a position and no audio. You pass the sample to each [`read`](Self::read), as
/// one *plane* (a slice) for each channel, all of one length. Every plane is read at the same
/// position.
///
/// # Examples
///
/// Play a sample once, and see it end:
///
/// ```
/// use tutti_buffers::{Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_sample::{Interpolation, ReadRate, SampleLayout, SampleReader};
/// use tutti_units::Samples;
///
/// let sample = [0.25f32, 0.5];
/// let mut reader = SampleReader::new(SampleLayout::new(Samples::new(2))?);
/// let still = [0.0f32; 4];
/// let mut out = [9.0f32; 4];
/// let read = reader.read(
///     Planes::mono(&sample),
///     Interpolation::Linear,
///     ReadRate::new(1.0).unwrap(),
///     Modulation { law: Offset::Octaves, frames: &still },
///     &mut PlanesMut::mono(&mut out),
/// )?;
/// // Past the end is silence.
/// assert_eq!(out, [0.25, 0.5, 0.0, 0.0]);
/// assert_eq!(read.frames, Samples::new(2));
/// assert!(reader.is_ended());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Samples that must keep step but lie apart, such as the two halves of a SoundFont stereo pair,
/// take a reader each and the same rate and modulation.
///
/// # Positions
///
/// A *position* is counted in frames from the sample's first frame in the direction of play, to a
/// fraction of a frame (`2^-32` frames). A frame sounds while its position is below the region's
/// end, or while the loop goes round. After that the output is silence, and an interpolation that
/// reaches outside the sample reads silence.
///
/// While an alternating or backward loop goes round, a position counts along its pass, past the
/// loop's last frame. Once it has left the loop it counts on the sample again.
///
/// # Loops
///
/// A loop without a crossfade is read as what plays there, each pass after the last. So the frames
/// an interpolation reaches across a seam or a turn are the ones heard on either side of it, with
/// every kind of interpolation.
///
/// With a [`Crossfade`](crate::Crossfade), the last frames of each pass blend two positions, this
/// one and the one that leads into the next pass. A counted loop's last pass has no blend: it goes
/// on into the sample.
///
/// # Real-time use
///
/// Nothing allocates, locks or waits.
#[derive(Clone, Debug)]
pub struct SampleReader {
    layout: SampleLayout,
    path: Path,
    /// The playback position, in counts.
    position: u64,
    /// Whether the position is on the loop by having gone round.
    wrapped: bool,
    /// The wraps the loop has taken.
    wraps: u64,
    /// Whether the loop is behind the position or has been given up before it was entered.
    left: bool,
    key: Key,
}

/// The taps a sinc's weights are kept for at a time: a half-width of 8 up to a rate of 16. A wider
/// read works them out a span at a time.
const TAPS: usize = 256;

/// The running sums a sinc's taps are added in. A sum of one running total waits for each
/// addition before the next; these do not wait for each other.
const SUMS: usize = 8;

/// The weights of a sinc read, kept from one channel of a frame to the next and to every frame
/// after it that reads the same fraction at the same rate.
struct Weights<F> {
    /// The fraction, the rate's bits and the first tap the weights are of.
    of: Option<(u64, u64, i64)>,
    weights: [F; TAPS],
}

impl<F: Float> Weights<F> {
    fn new() -> Self {
        Self {
            of: None,
            weights: [F::ZERO; TAPS],
        }
    }

    /// The weights of the `len` taps from `first` for a read `fraction` counts past a frame at
    /// `rate`.
    #[inline]
    fn span(
        &mut self,
        band: &BandLimit<F>,
        fraction: u64,
        rate: f64,
        first: i64,
        len: usize,
    ) -> &[F] {
        let of = Some((fraction, rate.to_bits(), first));
        if self.of != of {
            self.of = of;
            let offset = fraction as f64 / FRAME as f64;
            let scale = band.scale(rate);
            for (k, weight) in (first..).zip(&mut self.weights[..len]) {
                let distance = <f64 as Real>::abs(k as f64 - offset);
                *weight = band.weight(distance * scale);
            }
        }
        &self.weights[..len]
    }
}

/// One channel of a stored sample.
trait Channel<F: Float> {
    type Sample: SamplePoint<F>;

    /// The value of the stored frame `index`.
    fn at(&self, index: usize) -> F;

    /// The stored frames from `index` on that lie in one piece: [`FrameAccess::frames_from`].
    fn frames_from(&self, index: usize) -> Option<&[Self::Sample]>;
}

impl<F: Float, S: SamplePoint<F>> Channel<F> for &[S] {
    type Sample = S;

    #[inline]
    fn at(&self, index: usize) -> F {
        self[index].convert_to()
    }

    #[inline]
    fn frames_from(&self, index: usize) -> Option<&[S]> {
        Some(&self[index..])
    }
}

/// One channel of a sample that may lack frames: an absent one reads as zero and sets `absent`.
struct Sparse<'a, A: ?Sized> {
    sample: &'a A,
    channel: usize,
    absent: &'a Cell<bool>,
}

impl<F: Float, A: FrameAccess + ?Sized> Channel<F> for Sparse<'_, A>
where
    A::Sample: SamplePoint<F>,
{
    type Sample = A::Sample;

    #[inline]
    fn at(&self, index: usize) -> F {
        match self.sample.get(self.channel, index) {
            Some(value) => value.convert_to(),
            None => {
                self.absent.set(true);
                F::ZERO
            }
        }
    }

    #[inline]
    fn frames_from(&self, index: usize) -> Option<&[A::Sample]> {
        self.sample.frames_from(self.channel, index)
    }
}

/// The sum of each weight times its frame, both in order, in the same [`SUMS`] running sums as
/// [`Taps::dot`] adds them one at a time: the two give the same bits.
#[inline]
fn dot<F: Float, S: SamplePoint<F>>(weights: &[F], frames: &[S]) -> F {
    let (groups, rest) = weights.as_chunks::<SUMS>();
    let (frame_groups, frame_rest) = frames.as_chunks::<SUMS>();
    let mut sums = [F::ZERO; SUMS];
    for (weights, frames) in groups.iter().zip(frame_groups) {
        for i in 0..SUMS {
            sums[i] += weights[i] * frames[i].convert_to();
        }
    }
    for ((&weight, &frame), sum) in rest.iter().zip(frame_rest).zip(&mut sums) {
        *sum += weight * frame.convert_to();
    }
    sums.into_iter().fold(F::ZERO, |total, sum| total + sum)
}

/// The frames of one channel as an interpolation reaches them: `map` takes a path frame to the
/// frame of the path that sounds there, and `channel` reads a frame of the sample.
struct Taps<'a, C, M> {
    channel: &'a C,
    frames: usize,
    reverse: bool,
    map: M,
    /// Path frames of the sample that `map` leaves where they are.
    plain: Range<i64>,
}

impl<C, M: Fn(i64) -> i64> Taps<'_, C, M> {
    #[inline]
    fn at<F: Float>(&self, frame: i64) -> F
    where
        C: Channel<F>,
    {
        let frame = (self.map)(frame);
        let len = self.frames as i64;
        if frame < 0 || frame >= len {
            return F::ZERO;
        }
        let index = if self.reverse { len - 1 - frame } else { frame };
        self.channel.at(index as usize)
    }

    /// The `N` frames from `first` where they play as they lie, going forward, in one piece of
    /// memory: the values [`at`](Self::at) gives, taken at once. `None` where it does not tell.
    #[inline]
    fn piece<F: Float, const N: usize>(&self, first: i64) -> Option<[F; N]>
    where
        C: Channel<F>,
    {
        if self.reverse || first < self.plain.start || first + N as i64 > self.plain.end {
            return None;
        }
        let frames = self
            .channel
            .frames_from(first as usize)?
            .first_chunk::<N>()?;
        Some(frames.map(Sample::convert_to))
    }

    /// The sum of each weight times its frame, the first at `first`, added in [`SUMS`] running
    /// sums.
    #[inline]
    fn dot<F: Float>(&self, first: i64, weights: &[F]) -> F
    where
        C: Channel<F>,
    {
        // Frames that play as they lie, going forward, are taken where they are.
        let end = first + weights.len() as i64;
        if !self.reverse
            && first >= self.plain.start
            && end <= self.plain.end
            && let Some(frames) = self.channel.frames_from(first as usize)
            && let Some(frames) = frames.get(..weights.len())
        {
            return dot(weights, frames);
        }
        let (groups, rest) = weights.as_chunks::<SUMS>();
        let mut sums = [F::ZERO; SUMS];
        let mut frame = first;
        for weights in groups {
            for (i, (&weight, sum)) in weights.iter().zip(&mut sums).enumerate() {
                *sum += weight * self.at(frame + i as i64);
            }
            frame += SUMS as i64;
        }
        for (i, (&weight, sum)) in rest.iter().zip(&mut sums).enumerate() {
            *sum += weight * self.at(frame + i as i64);
        }
        sums.into_iter().fold(F::ZERO, |total, sum| total + sum)
    }

    /// The signal `fraction` counts past `frame`, read at `rate`.
    #[inline]
    fn interpolate<F: Float>(
        &self,
        interpolation: Interpolation<'_, F>,
        frame: i64,
        fraction: u64,
        rate: f64,
        weights: &mut Weights<F>,
    ) -> F
    where
        C: Channel<F>,
    {
        let t = F::from_fraction_bits(fraction << ReadPosition::FRACTION_BITS);
        match interpolation {
            Interpolation::Linear if fraction == 0 => self.at(frame),
            Interpolation::Linear => {
                let [a, b] = self
                    .piece(frame)
                    .unwrap_or_else(|| [self.at(frame), self.at(frame + 1)]);
                lerp(a, b, t)
            }
            Interpolation::CubicHermite if fraction == 0 => self.at(frame),
            Interpolation::CubicHermite => {
                let [a, b, c, d] = self.piece(frame - 1).unwrap_or_else(|| {
                    [
                        self.at(frame - 1),
                        self.at(frame),
                        self.at(frame + 1),
                        self.at(frame + 2),
                    ]
                });
                cubic_hermite(a, b, c, d, t)
            }
            Interpolation::Sinc(band) if fraction == 0 && band.gives_frames(rate) => self.at(frame),
            Interpolation::Sinc(band) => {
                let offset = fraction as f64 / FRAME as f64;
                let scale = band.scale(rate);
                let reach = band.half_width() / scale;
                let first = <f64 as Real>::ceil(offset - reach) as i64;
                let last = <f64 as Real>::floor(offset + reach) as i64;
                let mut sum = F::ZERO;
                let mut from = first;
                while from <= last {
                    let len = ((last - from + 1) as usize).min(TAPS);
                    let span = weights.span(band, fraction, rate, from, len);
                    sum += self.dot(frame + from, span);
                    from += len as i64;
                }
                sum * F::from_design(scale)
            }
        }
    }
}

impl SampleReader {
    /// Creates a reader at the start of `layout`'s region, with the key down.
    ///
    /// See [`SampleReader`] for an example.
    #[must_use]
    pub fn new(layout: SampleLayout) -> Self {
        let path = layout.path();
        Self {
            layout,
            path,
            position: path.start as u64 * FRAME,
            wrapped: false,
            wraps: 0,
            left: false,
            key: Key::Down,
        }
    }

    /// Returns the layout this reads.
    #[must_use]
    pub fn layout(&self) -> SampleLayout {
        self.layout
    }

    /// Returns the position of the next frame.
    ///
    /// While an alternating or backward loop goes round it counts along the loop's pass.
    #[must_use]
    pub fn position(&self) -> ReadPosition {
        match self.course().and_then(|course| course.exit) {
            Some((from, shift)) if self.position >= from as u64 * FRAME => {
                ReadPosition::new(self.position - shift as u64 * FRAME)
            }
            _ => ReadPosition::new(self.position),
        }
    }

    /// Returns `true` when no further frame will sound.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_sample::{SampleLayout, SampleReader};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut reader = SampleReader::new(SampleLayout::new(Samples::new(2))?);
    /// assert!(!reader.is_ended());
    /// reader.locate(ReadPosition::new(2 << ReadPosition::FRACTION_BITS));
    /// assert!(reader.is_ended());
    /// # Ok::<(), tutti_dsp_sample::LayoutError>(())
    /// ```
    #[must_use]
    pub fn is_ended(&self) -> bool {
        let shift = match self.course() {
            Some(Course { exit: None, .. }) => return false,
            Some(Course {
                exit: Some((_, shift)),
                ..
            }) => shift as u64,
            None => 0,
        };
        self.position >= (self.path.end as u64 + shift) * FRAME
    }

    /// Releases the key, which ends the loop of a
    /// [`LoopMode::UntilRelease`](crate::LoopMode::UntilRelease) and does nothing else.
    ///
    /// # Examples
    ///
    /// A looped sample plays on to its end after release:
    ///
    /// ```
    /// use tutti_buffers::{Planes, PlanesMut};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_dsp_sample::{Interpolation, Loop, LoopMode, ReadRate, SampleLayout, SampleReader};
    /// use tutti_units::Samples;
    ///
    /// let sample = [1.0f32, 2.0, 3.0];
    /// // Loop the first two frames while the key is down.
    /// let looped = Loop::new(Samples::ZERO..Samples::new(2))?;
    /// let layout = SampleLayout::new(Samples::new(3))?.with_loop(LoopMode::UntilRelease(looped))?;
    /// let mut reader = SampleReader::new(layout);
    /// let mut read = |reader: &mut SampleReader| {
    ///     let mut out = [0.0f32; 4];
    ///     let still = [0.0f32; 4];
    ///     reader.read(
    ///         Planes::mono(&sample),
    ///         Interpolation::Linear,
    ///         ReadRate::new(1.0).unwrap(),
    ///         Modulation { law: Offset::Octaves, frames: &still },
    ///         &mut PlanesMut::mono(&mut out),
    ///     )
    ///     .unwrap();
    ///     out
    /// };
    /// assert_eq!(read(&mut reader), [1.0, 2.0, 1.0, 2.0]);
    /// reader.release();
    /// assert_eq!(read(&mut reader), [1.0, 2.0, 3.0, 0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # How each loop type ends
    ///
    /// A forward loop goes on until the position reaches its end, and then passes it (SoundFont
    /// 2.04, section 9.1.2). An alternating or backward loop finishes its pass and then goes on
    /// from the loop's end; released before the position has entered the loop, it never goes round.
    /// A release inside a crossfade lets that pass finish its blend and wrap, and the pass after it
    /// goes through.
    pub fn release(&mut self) {
        let Some(looped) = self.path.looped else {
            return;
        };
        if !looped.until_release || self.key != Key::Down {
            return;
        }
        let cycle = Cycle::new(looped);
        let blending = self.course().is_some_and(|course| course.exit.is_none())
            && looped.crossfade.is_some_and(|fade| {
                let before = (cycle.wrap() - fade.frames.get() as i64 - 1) as u64 * FRAME;
                self.position > before && self.position < cycle.wrap() as u64 * FRAME
            });
        if blending {
            self.key = Key::LastPass;
            return;
        }
        self.key = Key::Released;
        let entered = self.wrapped || self.position > cycle.anchor as u64 * FRAME;
        if looped.loop_type != LoopType::Forward && !entered {
            self.left = true;
        }
    }

    /// Turns playing round while it sounds, as when a tape is played the other way.
    ///
    /// The next frame is the one at the stored position the reader is at, and the frames after it
    /// go the other way. The layout's [`Direction`] changes, and the region, the loop and its
    /// crossfade apply to it as to a layout built that way. A counted loop's wraps and a release
    /// are kept. A position beyond the loop, in the new direction, plays on to the region's end
    /// without going round.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError::NoLeadIn`] when the loop's crossfade has no lead-in in the new
    /// direction. The reader is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_sample::{Direction, SampleLayout, SampleReader};
    /// use tutti_units::Samples;
    ///
    /// let mut reader = SampleReader::new(SampleLayout::new(Samples::new(100))?);
    /// reader.reverse()?;
    /// assert_eq!(reader.layout().direction(), Direction::Reverse);
    /// # Ok::<(), tutti_dsp_sample::LayoutError>(())
    /// ```
    pub fn reverse(&mut self) -> Result<(), LayoutError> {
        let whole = (self.position >> ReadPosition::FRACTION_BITS) as i64;
        let fraction = (self.position % FRAME) as i64;
        let (stored, falls) = match self.course() {
            Some(course) => {
                let Course { cycle, exit } = course;
                let past = exit.filter(|&(from, _)| whole >= from);
                match past {
                    Some((_, shift)) => (whole - shift, false),
                    None if whole >= cycle.anchor || self.wrapped => {
                        (cycle.frame(whole), cycle.falls_at(whole))
                    }
                    None => (whole, false),
                }
            }
            None => (whole, false),
        };
        let last = (self.path.frames as i64 - 1) * FRAME as i64;
        let stored = stored * FRAME as i64 + if falls { -fraction } else { fraction };
        let mirror =
            |position: i64, reverse: bool| if reverse { last - position } else { position };
        let in_sample = mirror(stored, self.path.reverse).clamp(0, last);
        // Reading upward in the sample turns to reading downward, and the reverse.
        let upward = falls == self.path.reverse;
        let direction = if upward {
            Direction::Reverse
        } else {
            Direction::Forward
        };
        let layout = self.layout.with_direction(direction)?;
        self.layout = layout;
        self.path = layout.path();
        self.position = mirror(in_sample, self.path.reverse) as u64;
        self.wrapped = false;
        if self.key == Key::LastPass {
            self.key = Key::Released;
        }
        self.left = self.key == Key::Released
            || self
                .path
                .looped
                .is_some_and(|looped| self.position >= looped.end as u64 * FRAME);
        Ok(())
    }

    /// Jumps to `position`, counted as if the sample played straight on.
    ///
    /// While the loop goes round, a position at or past a pass's end is folded onto the loop, and
    /// past the last repeat of a counted loop the sample goes on. A release is not undone.
    ///
    /// # Examples
    ///
    /// Jumping 25 frames into a sample that loops its first 10:
    ///
    /// ```
    /// use tutti_dsp_sample::{Loop, LoopMode, SampleLayout, SampleReader};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let looped = Loop::new(Samples::ZERO..Samples::new(10))?;
    /// let layout = SampleLayout::new(Samples::new(100))?.with_loop(LoopMode::Continuous(looped))?;
    /// let mut reader = SampleReader::new(layout);
    /// let frames = |n: u64| ReadPosition::new(n << ReadPosition::FRACTION_BITS);
    /// reader.locate(frames(25));
    /// assert_eq!(reader.position(), frames(5));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn locate(&mut self, position: ReadPosition) {
        self.position = position.get();
        self.wrapped = false;
        self.wraps = 0;
        self.left = self.key == Key::Released;
        self.fold();
    }

    /// Fills `out` with the next frames of `sample` and moves on.
    ///
    /// The position moves by `rate` for each frame, moved by `modulation`'s offset for that frame
    /// (use [`Offset::Octaves`](tutti_dsp_interpolation::Offset::Octaves) for pitch). A frame whose
    /// offset is not finite, or whose result is not, moves at `rate`. A rate that the offset takes
    /// outside [`ReadRate`]'s range is limited to it and counted in [`Read::saturated`].
    ///
    /// See [`SampleReader`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::SampleFrames`] when `sample` is not as long as the layout, and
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
        self.check(sample.frames(), sample.channels(), &modulation, out)?;
        Ok(self.fill(
            |c| sample.plane(c),
            |_| false,
            interpolation,
            rate,
            modulation,
            out,
        ))
    }

    /// Fills `out` like [`read`](Self::read), from a sample that may not have all its frames.
    ///
    /// The position moves as `read` moves it, whatever is absent: the reader does not wait. An
    /// output frame whose interpolation reached an absent frame, in any channel, is zero in every
    /// channel and `true` in `missing`. Every other entry of `missing` is `false`, and every other
    /// frame has the bits `read` gives over the same sample in [`Planes`].
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read), and [`ReadError::Block`] when `missing` is not as long as `out`.
    ///
    /// # Examples
    ///
    /// A sample of which the first two frames are in memory:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, PlanesMut};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_dsp_sample::{FrameAccess, Interpolation, ReadRate, SampleLayout, SampleReader};
    /// use tutti_units::Samples;
    ///
    /// struct Head;
    ///
    /// impl FrameAccess for Head {
    ///     type Sample = f32;
    ///
    ///     fn frames(&self) -> Samples {
    ///         Samples::new(4)
    ///     }
    ///
    ///     fn channels(&self) -> ChannelCount {
    ///         ChannelCount::MONO
    ///     }
    ///
    ///     fn get(&self, _channel: usize, frame: usize) -> Option<f32> {
    ///         [0.25, 0.5].get(frame).copied()
    ///     }
    /// }
    ///
    /// let mut reader = SampleReader::new(SampleLayout::new(Samples::new(4))?);
    /// let still = [0.0f32; 4];
    /// let (mut out, mut missing) = ([0.0f32; 4], [false; 4]);
    /// reader.read_from(
    ///     &Head,
    ///     Interpolation::Linear,
    ///     ReadRate::new(1.0).unwrap(),
    ///     Modulation { law: Offset::Octaves, frames: &still },
    ///     &mut PlanesMut::mono(&mut out),
    ///     &mut missing,
    /// )?;
    /// assert_eq!(out, [0.25, 0.5, 0.0, 0.0]);
    /// assert_eq!(missing, [false, false, true, true]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_from<F: Float, A: FrameAccess + ?Sized>(
        &mut self,
        sample: &A,
        interpolation: Interpolation<'_, F>,
        rate: ReadRate,
        modulation: Modulation<'_, F>,
        out: &mut PlanesMut<'_, F>,
        missing: &mut [bool],
    ) -> Result<Read, ReadError>
    where
        A::Sample: SamplePoint<F>,
    {
        self.check(sample.frames(), sample.channels(), &modulation, out)?;
        if missing.len() != out.frames().get() {
            return Err(ReadError::Block(BlockMismatch::Frames {
                expected: out.frames(),
                found: Samples::new(missing.len()),
            }));
        }
        missing.fill(false);
        let absent = Cell::new(false);
        Ok(self.fill(
            |channel| Sparse {
                sample,
                channel,
                absent: &absent,
            },
            |frame| {
                missing[frame] = absent.replace(false);
                missing[frame]
            },
            interpolation,
            rate,
            modulation,
            out,
        ))
    }

    /// Refuses a read of a sample of `frames` frames and `channels` channels into `out`.
    fn check<F: Float>(
        &self,
        frames: Samples,
        channels: ChannelCount,
        modulation: &Modulation<'_, F>,
        out: &PlanesMut<'_, F>,
    ) -> Result<(), ReadError> {
        if frames.get() != self.path.frames {
            return Err(ReadError::SampleFrames {
                expected: self.layout.frames(),
                found: frames,
            });
        }
        if out.channels() != channels {
            return Err(ReadError::Block(BlockMismatch::Output {
                expected: channels,
                found: out.channels(),
            }));
        }
        Ok(modulation.check(out.frames())?)
    }

    /// The one loop of [`read`](Self::read) and [`read_from`](Self::read_from), over channels
    /// that `channel` gives. `after` is told each frame that sounded, once all its channels are
    /// written; a frame it says nothing absent about is left as read, and an absent one is zeroed.
    #[inline]
    fn fill<F: Float, C: Channel<F>>(
        &mut self,
        channel: impl Fn(usize) -> C,
        mut after: impl FnMut(usize) -> bool,
        interpolation: Interpolation<'_, F>,
        rate: ReadRate,
        modulation: Modulation<'_, F>,
        out: &mut PlanesMut<'_, F>,
    ) -> Read {
        let frames = out.frames();
        let channels = out.channels().count();
        let still = modulation.is_zero(frames);

        let mut weights = Weights::new();
        let mut played = 0;
        let mut saturated = 0;
        while played < frames.get() && !self.is_ended() {
            let mut at = rate;
            if !still {
                let moved = modulation.apply(rate.get(), played);
                at = ReadRate::clamped(moved);
                saturated += usize::from(ReadRate::new(moved).is_none());
            }
            for c in 0..channels {
                out.plane_mut(c)[played] =
                    self.frame(&channel(c), interpolation, at.get(), &mut weights);
            }
            if after(played) {
                for c in 0..channels {
                    out.plane_mut(c)[played] = F::ZERO;
                }
            }
            self.advance(at);
            played += 1;
        }
        for c in 0..channels {
            out.plane_mut(c)[played..].fill(F::ZERO);
        }
        Read {
            frames: Samples::new(played),
            saturated: Samples::new(saturated),
        }
    }

    /// The loop's cycle and where it lets go, or `None` with no loop.
    #[inline]
    fn course(&self) -> Option<Course> {
        let cycle = Cycle::new(self.path.looped?);
        let exit = if self.left {
            Some((cycle.anchor, 0))
        } else if self.key == Key::Released || self.wraps >= cycle.wraps {
            Some((cycle.wrap(), cycle.shift))
        } else {
            None
        };
        Some(Course { cycle, exit })
    }

    /// The stored frame at a whole position, and how many positions from it on, a frame apart,
    /// play the stored frames from there on in order. `None` where there are none, or where this
    /// does not tell: a read frame by frame gives the same there.
    fn straight(&self) -> Option<(usize, usize)> {
        if self.path.reverse {
            return None;
        }
        let whole = (self.position >> ReadPosition::FRACTION_BITS) as i64;
        let region_end = self.path.end as i64;
        let end = match (self.path.looped, self.course()) {
            (Some(looped), Some(Course { cycle, exit })) => {
                let forward = looped.loop_type == LoopType::Forward;
                match exit {
                    Some((_, 0)) if forward => region_end,
                    Some(_) => return None,
                    None => {
                        // A crossfade blends the last frames of a pass.
                        let fade = looped.crossfade.map_or(0, |f| f.frames.get() as i64);
                        let plain = cycle.wrap() - fade;
                        match forward {
                            true => plain,
                            false if self.wrapped => return None,
                            false => plain.min(cycle.anchor + 1),
                        }
                    }
                }
            }
            _ => region_end,
        };
        let frames = usize::try_from(end - whole).ok().filter(|&n| n > 0)?;
        Some((whole as usize, frames))
    }

    /// The frame at the position of the channel `stored` reads.
    #[inline]
    fn frame<F: Float, C: Channel<F>>(
        &self,
        channel: &C,
        interpolation: Interpolation<'_, F>,
        rate: f64,
        weights: &mut Weights<F>,
    ) -> F {
        let whole = (self.position >> ReadPosition::FRACTION_BITS) as i64;
        let fraction = self.position % FRAME;
        let (frames, reverse) = (self.path.frames, self.path.reverse);
        let (Some(looped), Some(Course { cycle, exit })) = (self.path.looped, self.course()) else {
            let taps = Taps {
                channel,
                frames,
                reverse,
                map: |n| n,
                plain: 0..frames as i64,
            };
            return taps.interpolate(interpolation, whole, fraction, rate, weights);
        };
        // What played before a pass's first frame, once round, is the pass before. Before a
        // crossfaded one it is the lead-in, which the sample has there.
        let behind = self.wrapped && whole >= cycle.anchor;
        let crossfaded = looped.crossfade.is_some();
        let mirrored = looped.loop_type == LoopType::Backward;
        // Frames the map below gives back unchanged: not necessarily all of them, since a span
        // outside these is read through the map.
        let plain = match exit {
            Some((_, shift)) if shift != 0 => 0..0,
            _ => {
                let len = frames as i64;
                match looped.loop_type {
                    LoopType::Forward => {
                        let low = if behind && !crossfaded {
                            cycle.start
                        } else {
                            0
                        };
                        low..if exit.is_some() { len } else { cycle.wrap() }
                    }
                    _ if behind => 0..0,
                    _ => {
                        0..if exit.is_some() {
                            len
                        } else {
                            cycle.anchor + 1
                        }
                    }
                }
            }
        };
        let taps = Taps {
            channel,
            frames,
            reverse,
            plain,
            map: |n| match exit {
                Some((from, shift)) if n >= from => n - shift,
                _ if n >= cycle.anchor || (behind && !crossfaded) => cycle.frame(n),
                _ if behind && mirrored => 2 * cycle.anchor - n,
                _ => n,
            },
        };
        let value = taps.interpolate(interpolation, whole, fraction, rate, weights);

        let Some(fade) = looped.crossfade.filter(|_| exit.is_none()) else {
            return value;
        };
        let length = fade.frames.get();
        let before = (cycle.wrap() - length as i64 - 1) as u64 * FRAME;
        if self.position <= before {
            return value;
        }
        let progress = (self.position - before) as f64 / FRAME as f64 / (length + 1) as f64;
        let (out, incoming) = fade.law.gains_at::<F>(progress);
        let lead_in = Taps {
            channel,
            frames,
            reverse,
            plain: 0..0,
            map: |n| {
                if mirrored {
                    2 * cycle.anchor + cycle.period - n
                } else {
                    n - cycle.period
                }
            },
        };
        out * value + incoming * lead_in.interpolate(interpolation, whole, fraction, rate, weights)
    }

    fn advance(&mut self, rate: ReadRate) {
        let step = ReadPosition::from_span(SampleSpan::clamped(rate.get()));
        self.position = self.position.saturating_add(step.get());
        if self.fold() && self.key == Key::LastPass {
            self.key = Key::Released;
        }
    }

    /// Puts a position at or past the end of a pass that wraps back onto the loop, and says
    /// whether it did.
    fn fold(&mut self) -> bool {
        let Some(Course { cycle, exit: None }) = self.course() else {
            return false;
        };
        let (anchor, period) = (cycle.anchor as u64 * FRAME, cycle.period as u64 * FRAME);
        if self.position < anchor + period {
            return false;
        }
        let wraps = ((self.position - anchor) / period).min(cycle.wraps - self.wraps);
        self.position -= wraps * period;
        self.wraps = self.wraps.saturating_add(wraps);
        self.wrapped = true;
        true
    }
}

#[cfg(test)]
mod tests;
