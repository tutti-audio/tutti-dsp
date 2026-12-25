use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::{Samples, Tail};

use crate::vocoder::lock::PhaseLock;
use crate::{ColaGeometry, FftFloat, Stft};

/// Where a [`PlacedVocoder`]'s hop grid sits: the fraction of a hop its frames start past the
/// stream's frame 0.
///
/// There is no default. Vocoders that share a grid all transform in the same block; numbered
/// ones, spread, take turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HopOffset(u32);

impl HopOffset {
    /// The offset of the `index`th of a set of vocoders: `0`, a half, a quarter, three quarters,
    /// an eighth and so on of a hop (van der Corput's sequence), so that any number of them,
    /// counted from 0, lie about evenly over a hop.
    #[must_use]
    pub const fn spread(index: u32) -> Self {
        Self(index.reverse_bits())
    }

    /// The offset in frames of a hop of `hop` frames, below `hop`.
    #[must_use]
    pub fn frames(self, hop: Samples) -> Samples {
        // Below `hop`, since the fraction is below 1.
        Samples::new(((u128::from(self.0) * hop.get() as u128) >> 32) as usize)
    }
}

/// Why a [`Frame`] refused the position stated for it. Nothing changes then.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PlaceError {
    /// The position is before the last frame's.
    #[error("position {to} is before the last frame's {from}")]
    Backward {
        /// The last frame's stated position.
        from: i64,
        /// The position refused.
        to: i64,
    },
    /// The position is more than a window and one frame past the last frame's: the phase advance
    /// over such a step is not measurable.
    #[error("position {to} is more than a window and a frame past the last frame's {from}")]
    TooFar {
        /// The last frame's stated position.
        from: i64,
        /// The position refused.
        to: i64,
    },
}

/// The last frame's position.
#[derive(Clone, Copy, Debug)]
struct Position {
    /// As the caller stated it.
    stated: i64,
    /// Where its window was read around: the stated one, or one window past the one before.
    taken: i64,
}

/// A phase vocoder whose caller places every analysis frame: time-scale modification along any
/// forward path through a signal the caller has at random access.
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Time Scale Modification", with identity
/// phase locking (Laroche and Dolson, "Improved phase vocoder time-scale modification of audio",
/// IEEE Trans. Speech and Audio Processing 7(3), 1999), the phase solution of
/// [`PhaseVocoder`](crate::PhaseVocoder). Frames of the output start on a grid, `hop` apart,
/// [`HopOffset`] past the stream's frame 0. For each, the caller says where in the signal the
/// frame's centre is, in whole frames, and gives the window of signal around it: its path, and so
/// the speed, is its own, and may change from frame to frame. The vocoder measures each partial's
/// frequency over the distance between two positions and carries its phase on by that over a hop.
///
/// # Using it
///
/// 1. [`start`](Self::start) at the first output frame wanted.
/// 2. While [`ready`](Self::ready) is zero, take [`next_frame`](Self::next_frame), place it
///    ([`Frame::at`]) and give its window ([`Placed::analyse`]).
/// 3. [`read`](Self::read) what is ready, and go back to 2.
///
/// **Priming.** The frames that overlap the first wanted output come first, those that start up
/// to a window before it: `length / hop` of them. Each is synthesised, so the first output frame
/// read is as full as any later one, and what lies before it is never read. A caller runs them at
/// once or one at a time; the samples are the same. The first of them has nothing before it and
/// keeps the phases it was read with, so the output's phases run on from that frame's.
///
/// **Alignment.** The vocoder has no latency: output frame `n` comes from frames that start at or
/// before `n`, whose centres are up to half a window past it. A position is where the frame's
/// centre is in the signal, and the frame's centre is at [`Frame::centre`] of the output, so a
/// path `p(n)` is followed by placing each frame at `p(centre)`, rounded. With `p(n) = n + d`
/// every frame's output is the signal `d` frames on, to the rounding of the transforms.
///
/// **Holding.** The same position again measures nothing, so each partial runs on at the frequency
/// last measured, or at its bin's where none has been.
///
/// **Ring-out.** [`tail`](Self::tail) is a window less one frame: a frame that holds the last of
/// the signal writes no further.
///
/// Built on the control side; nothing after allocates, locks or waits.
///
/// # Examples
///
/// A sine at half speed:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_stft::{ColaGeometry, HopOffset, HopSize, PlacedVocoder, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// let geometry = ColaGeometry::try_from(geometry)?;
/// let mut vocoder = PlacedVocoder::<f64>::new(ChannelCount::MONO, geometry, HopOffset::spread(0));
/// let signal = |n: i64| (n as f64 * 0.05).sin();
///
/// let mut out = vec![0.0; 2_048];
/// let mut written = 0;
/// let mut window = vec![0.0; 1_024];
/// vocoder.start(0);
/// while written < out.len() {
///     if let Some(frame) = vocoder.next_frame() {
///         // Half speed: the signal at half the output's frame.
///         let centre = frame.centre();
///         let placed = frame.at(centre.div_euclid(2))?;
///         let first = placed.position() - 512;
///         for (i, x) in window.iter_mut().enumerate() {
///             *x = signal(first + i as i64);
///         }
///         placed.analyse(Planes::mono(&window))?;
///     }
///     let read = vocoder.read(PlanesMut::mono(&mut out[written..]))?;
///     written += read.get();
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct PlacedVocoder<F: Float + FftFloat> {
    stft: Stft<F>,
    lock: PhaseLock<F>,
    /// The grid's offset, in frames.
    offset: i64,
    /// The output frame the next frame starts on.
    next: i64,
    last: Option<Position>,
}

impl<F: Float + FftFloat> fmt::Debug for PlacedVocoder<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlacedVocoder")
            .field("stft", &self.stft)
            .field("offset", &self.offset)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> PlacedVocoder<F> {
    /// A vocoder of `width` channels on `geometry`, its grid at `offset`, started at output frame
    /// 0. Allocates.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry, offset: HopOffset) -> Self {
        let offset = offset.frames(geometry.geometry().hop()).get() as i64;
        let mut vocoder = Self {
            stft: Stft::windowed(width, geometry),
            lock: PhaseLock::new(geometry.geometry().bins().get()),
            offset,
            next: 0,
            last: None,
        };
        vocoder.start(0);
        vocoder
    }

    /// The channels of every window it takes and block it writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// The frames of a window.
    #[must_use]
    pub fn length(&self) -> Samples {
        Samples::new(self.stft.length())
    }

    /// The frames the output reaches past the last one that holds any of a frame's signal: a
    /// window less one.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.stft.tail()
    }

    /// Forgets every frame and starts the output at frame `first`, counted from the stream's
    /// frame 0, the one the grid is offset from.
    ///
    /// The next frame is the first on the grid that overlaps `first`.
    pub fn start(&mut self, first: i64) {
        let (length, hop) = (self.stft.length() as i64, self.stft.hop() as i64);
        let earliest = first - length + 1;
        self.next = earliest + (self.offset - earliest).rem_euclid(hop);
        self.stft.clear();
        self.stft.skip_output((first - self.next) as usize);
        self.last = None;
    }

    /// Makes the next frame take any position, forward or back, and keep the phases it is read
    /// with, as after [`start`](Self::start); the output goes on, and the frames on either side
    /// overlap. For a jump there is no time to prime.
    pub fn relocate(&mut self) {
        self.last = None;
    }

    /// The output frames that are finished and not read.
    #[must_use]
    pub fn ready(&self) -> Samples {
        Samples::new(self.stft.unread())
    }

    /// The frame to place, or `None` while output is [ready](Self::ready): a frame is run when the
    /// output before it has been read.
    pub fn next_frame(&mut self) -> Option<Frame<'_, F>> {
        (self.stft.unread() == 0).then_some(Frame { vocoder: self })
    }

    /// Writes ready output to the front of `output`, as much as it has room for, and returns the
    /// frames written. The rest of `output` is left as it is.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not [`width`](Self::width) channels.
    pub fn read(&mut self, mut output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        self.stft.check_output(&output)?;
        Ok(Samples::new(self.stft.read_finished(&mut output)))
    }
}

/// The next analysis frame of a [`PlacedVocoder`].
#[derive(Debug)]
pub struct Frame<'a, F: Float + FftFloat> {
    vocoder: &'a mut PlacedVocoder<F>,
}

impl<'a, F: Float + FftFloat> Frame<'a, F> {
    /// The output frame the window's centre falls on, `length / 2` past its start: it may be
    /// before the first one wanted, or before 0.
    #[must_use]
    pub fn centre(&self) -> i64 {
        self.vocoder.next + (self.vocoder.stft.length() / 2) as i64
    }

    /// States where the frame's centre is in the signal, in whole frames.
    ///
    /// A step of exactly a window and one frame, which rounding a path at the fastest speed can
    /// give, is taken as a window: [`Placed::position`] is where to read.
    ///
    /// # Errors
    ///
    /// [`PlaceError`] when `position` is before the last frame's, or more than a window and a
    /// frame past it.
    pub fn at(self, position: i64) -> Result<Placed<'a, F>, PlaceError> {
        let length = self.vocoder.stft.length() as i64;
        let taken = match self.vocoder.last {
            None => position,
            Some(last) => {
                let (from, to) = (last.stated, position);
                if to < from {
                    return Err(PlaceError::Backward { from, to });
                }
                if to.saturating_sub(from) > length + 1 {
                    return Err(PlaceError::TooFar { from, to });
                }
                to.min(last.taken.saturating_add(length))
            }
        };
        Ok(Placed {
            vocoder: self.vocoder,
            position: Position {
                stated: position,
                taken,
            },
        })
    }
}

/// A frame whose position is stated and whose window is still to come.
#[derive(Debug)]
pub struct Placed<'a, F: Float + FftFloat> {
    vocoder: &'a mut PlacedVocoder<F>,
    position: Position,
}

impl<F: Float + FftFloat> Placed<'_, F> {
    /// The frame of the signal to centre the window on: the window is the `length` frames from
    /// `length / 2` before it, with silence where the signal has none.
    #[must_use]
    pub fn position(&self) -> i64 {
        self.position.taken
    }

    /// Runs the frame over `window`, which finishes a hop of output.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `window` is not [`width`](PlacedVocoder::width) channels and
    /// [`BlockMismatch::Frames`] when it is not a [`length`](PlacedVocoder::length) long. Nothing
    /// changes then.
    pub fn analyse(self, window: Planes<'_, F>) -> Result<(), BlockMismatch> {
        let vocoder = self.vocoder;
        vocoder.stft.check_input(&window)?;
        let (length, hop) = (vocoder.stft.length(), vocoder.stft.hop());
        if window.frames().get() != length {
            return Err(BlockMismatch::Frames {
                expected: Samples::new(length),
                found: window.frames(),
            });
        }
        // At most a window, as `at` placed it.
        let analysis = vocoder
            .last
            .map(|last| (self.position.taken - last.taken) as usize);
        let lock = &mut vocoder.lock;
        vocoder
            .stft
            .run_window(&window, analysis, &mut |frame, spectra| {
                lock.rotate(&frame, spectra, length, hop);
            });
        vocoder.last = Some(self.position);
        vocoder.next += hop as i64;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
