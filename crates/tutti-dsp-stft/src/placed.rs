use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::{Samples, Tail};

use crate::vocoder::lock::PhaseLock;
use crate::{ColaGeometry, FftFloat, Stft};

/// The transients a vocoder can have ahead of it at once.
const AHEAD: usize = 8;

/// Whether a [`PlacedVocoder`] keeps a transient whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Transients {
    /// The frames over a [`transient`](PlacedVocoder::transient) are read at unit step, so their
    /// copies of it coincide, and its bins keep their analysis phases.
    #[default]
    Preserve,
    /// Transients are not told apart: every frame is read where the path says.
    Off,
}

/// Why [`PlacedVocoder::transient`] left a transient to be read as any other sound. Nothing
/// changes then.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TransientError {
    /// The first frame over it has been run, a frame has already been read too far on in the
    /// signal, or it is before one already given.
    #[error("the transient is too close to the frames already run")]
    TooLate,
    /// It is a window or more after the first of the transients taken as one before it, and less
    /// than a window after the last: it can be neither one of them nor on its own.
    #[error("the transient is too close to the ones before it")]
    TooClose,
    /// Eight transients are ahead already.
    #[error("no room for another transient ahead")]
    Full,
}

/// A transient ahead, or in hand.
#[derive(Clone, Copy, Debug, Default)]
struct Zone {
    /// The output frame it lands on.
    output: i64,
    /// Where it is in the signal.
    position: i64,
    /// The frames from it to the last transient that is taken as one with it.
    reach: i64,
}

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
    /// The path's position: the stated one, or one window past the path's before.
    path: i64,
    /// Where its window was read around: the path's position, moved by a transient near it.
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
/// **Transients.** A phase vocoder spreads an attack over the positions its path gives the frames
/// that cover it. A caller that knows where one is, from a
/// [`TransientDetector`](crate::TransientDetector) reading ahead, says so with
/// [`transient`](Self::transient): where it is in the signal and the output frame the path puts it
/// on. Then, unless [`Transients::Off`]:
///
/// - the frames centred within half a window and a hop of that output frame are read at unit step
///   about the transient, so each has it at the same output frame: there is one copy, on the frame
///   given;
/// - the bins that rise in those frames keep their analysis phases (Röbel 2003), and every other
///   bin, such as a tone's under the attack, carries its phase on as before;
/// - the frames before are kept from reading into it, and the frames after from going back: a
///   slow path waits there, a fast one jumps, each partial running on at its measured frequency.
///
/// The path is so left for up to `(window / 2 + hop) |1 - speed|` frames of the signal near one
/// transient, and for under `(window * 3 / 2 + hop) |1 - speed|` near several taken as one. With
/// [`Transients::Off`] an attack can come out anywhere within `window / (2 speed) + window / 2`
/// of where the path puts it: that far are the frames that read it, and their ends.
///
/// Transients less than a window apart in the signal are taken as one: each keeps its distance
/// from the first in the output as in the signal, not where the path puts it. A series of them longer
/// than that is not followed to its end: what is a window or more after the first and less than a
/// window after the last is read as any other sound ([`TransientError::TooClose`]), so the path is
/// never left for longer. From a window apart each lands where the path puts it, once. Where they are less than a window and two
/// hops apart, in the signal or in the output, they divide the frames between them: the position
/// of each may then be out by less than a hop, and, at a speed over 1, where they are less than a
/// window apart in the output, no frame can hold both as they are, so each loses the level of the
/// frames it gives up.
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
    transients: Transients,
    /// The transients ahead or in hand, in order: the first `ahead` of them.
    zones: [Zone; AHEAD],
    ahead: usize,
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
            transients: Transients::Preserve,
            zones: [Zone::default(); AHEAD],
            ahead: 0,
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
        self.ahead = 0;
    }

    /// Makes the next frame take any position, forward or back, and keep the phases it is read
    /// with, as after [`start`](Self::start); the output goes on, and the frames on either side
    /// overlap. For a jump there is no time to prime.
    /// The transients ahead are forgotten: they were placed on the path left.
    pub fn relocate(&mut self) {
        self.last = None;
        self.ahead = 0;
    }

    /// Whether transients are kept whole; [`Transients::Preserve`] unless set.
    #[must_use]
    pub fn transients(&self) -> Transients {
        self.transients
    }

    /// Sets whether transients are kept whole. [`Transients::Off`] forgets those ahead.
    pub fn set_transients(&mut self, transients: Transients) {
        self.transients = transients;
        if transients == Transients::Off {
            self.ahead = 0;
        }
    }

    /// Says that the signal has a transient at `position` which the path puts on output frame
    /// `output`. Under [`Transients::Off`] it does nothing.
    ///
    /// Transients are given in order, each in time: before the frame centred on `c` is run, every
    /// transient the path puts no further than `c + m`, or no further than `m` past its position at
    /// `c`, in the signal, where `m` is the window's length and two hops. A detector takes two
    /// hops of the signal more to tell one, so a caller reads that far ahead of its path.
    ///
    /// # Errors
    ///
    /// [`TransientError`]: it is then read as any other sound.
    pub fn transient(&mut self, output: i64, position: i64) -> Result<(), TransientError> {
        if self.transients == Transients::Off {
            return Ok(());
        }
        let length = self.stft.length() as i64;
        let (margin, hop) = (self.margin(), self.stft.hop() as i64);
        // The centre of the last frame run.
        let last_centre = self.next + length / 2 - hop;
        let mut before = margin;
        if let Some(zone) = self.zones[..self.ahead].last_mut() {
            if position < zone.position {
                return Err(TransientError::TooLate);
            }
            let end = (zone.position + zone.reach, zone.output + zone.reach);
            let apart = (position - end.0).min(output - end.1);
            if position - zone.position < length {
                // A frame past the ones it shares has been run.
                if self.last.is_some() && last_centre > end.1 + margin {
                    return Err(TransientError::TooLate);
                }
                zone.reach = zone.reach.max(position - zone.position);
                return Ok(());
            }
            if position - end.0 < length {
                return Err(TransientError::TooClose);
            }
            before = margin.min(apart / 2).max(0);
        }
        if self
            .last
            .is_some_and(|last| last_centre > output - before || last.taken > position - before)
        {
            return Err(TransientError::TooLate);
        }
        let Some(zone) = self.zones.get_mut(self.ahead) else {
            return Err(TransientError::Full);
        };
        *zone = Zone {
            output,
            position,
            reach: 0,
        };
        self.ahead += 1;
        Ok(())
    }

    /// The frames each side of a transient that are read at unit step about it, and by as much
    /// the others keep from it: half a window, so that no other frame reads it, and a hop, by
    /// which the position given may be out.
    fn margin(&self) -> i64 {
        (self.stft.length() / 2 + self.stft.hop()) as i64
    }

    /// The margin between the transient at `index` and the one after it: the whole one, or half
    /// of what lies between them, in the signal or in the output, when that is less.
    fn between(&self, index: usize) -> i64 {
        let zone = self.zones[index];
        match self.zones[..self.ahead].get(index + 1) {
            None => self.margin(),
            Some(next) => {
                let apart = (next.position - zone.position).min(next.output - zone.output);
                self.margin().min((apart - zone.reach) / 2).max(0)
            }
        }
    }

    /// Where to read the frame centred on output frame `centre`, whose path position is `path`,
    /// and whether it is one of a transient's.
    fn steer(&self, centre: i64, path: i64) -> (i64, bool) {
        let mut taken = path;
        let mut before = self.margin();
        for (index, zone) in self.zones[..self.ahead].iter().enumerate() {
            let past = centre - zone.output;
            if past < -before {
                return (taken.min(zone.position - before), false);
            }
            let after = self.between(index);
            if past <= zone.reach + after {
                return (zone.position + past, true);
            }
            taken = taken.max(zone.position + zone.reach + after);
            before = after;
        }
        (taken, false)
    }

    /// Forgets the transients the frames and the path are past.
    fn retire(&mut self, centre: i64, path: i64) {
        while self.ahead > 0 {
            let zone = self.zones[0];
            let after = zone.reach + self.between(0);
            if centre <= zone.output + after || path < zone.position + after {
                return;
            }
            self.zones.copy_within(1..self.ahead, 0);
            self.ahead -= 1;
        }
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
        let path = match self.vocoder.last {
            None => position,
            Some(last) => {
                let (from, to) = (last.stated, position);
                if to < from {
                    return Err(PlaceError::Backward { from, to });
                }
                if to.saturating_sub(from) > length + 1 {
                    return Err(PlaceError::TooFar { from, to });
                }
                to.min(last.path.saturating_add(length))
            }
        };
        let (mut taken, transient) = self.vocoder.steer(self.centre(), path);
        if let Some(last) = self.vocoder.last {
            taken = taken.max(last.taken);
        }
        Ok(Placed {
            vocoder: self.vocoder,
            position: Position {
                stated: position,
                path,
                taken,
            },
            transient,
        })
    }
}

/// A frame whose position is stated and whose window is still to come.
#[derive(Debug)]
pub struct Placed<'a, F: Float + FftFloat> {
    vocoder: &'a mut PlacedVocoder<F>,
    position: Position,
    /// Whether the frame is one of a transient's.
    transient: bool,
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
        // A step past a window, as round a transient, measures nothing: the partials run on as
        // last measured, as over a step of nothing.
        let analysis = vocoder.last.map(|last| {
            let step = (self.position.taken - last.taken) as usize;
            if step > length { 0 } else { step }
        });
        let centre = vocoder.next + (length / 2) as i64;
        let lock = &mut vocoder.lock;
        lock.set_transient(self.transient);
        vocoder
            .stft
            .run_window(&window, analysis, &mut |frame, spectra| {
                lock.rotate(&frame, spectra, length, hop);
            });
        vocoder.retire(centre, self.position.path);
        vocoder.last = Some(self.position);
        vocoder.next += hop as i64;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
