use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::{Samples, Tail};

use crate::vocoder::lock::PhaseLock;
use crate::{ColaGeometry, FftFloat, Stft};

/// The transients a vocoder can have ahead of it at once.
const AHEAD: usize = 8;

mod reads;

pub use reads::PlacedReads;

/// Whether a [`PlacedVocoder`] keeps a sharp attack whole.
///
/// A transient is a sudden onset, such as a drum hit. A phase vocoder smears one unless it is told
/// where it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Transients {
    /// Keep each [`transient`](PlacedVocoder::transient) reported as one sharp copy.
    ///
    /// The frames over it are read at unit speed, and the bins that rise keep their original
    /// phases.
    #[default]
    Preserve,
    /// Treat transients as any other sound.
    Off,
}

/// Why [`PlacedVocoder::transient`] ignored a transient. Nothing changes then.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TransientError {
    /// It came too late. A frame over it has run, a frame has read too far past it in the
    /// recording, or it is before one already given.
    #[error("the transient is too close to the frames already run")]
    TooLate,
    /// It is too far after the first of a group to join it, and too near the last to stand alone.
    #[error("the transient is too close to the ones before it")]
    TooClose,
    /// Eight transients are already waiting.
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

/// How far into a hop a [`PlacedVocoder`]'s frames start.
///
/// A vocoder does its transform once per hop. Vocoders with the same offset all work in the same
/// block. Different offsets, from [`spread`](Self::spread), make them take turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HopOffset(u32);

impl HopOffset {
    /// Returns the offset for the `index`th of a set of vocoders.
    ///
    /// The offsets are 0, 1/2, 1/4, 3/4, 1/8 and so on of a hop, so any number of them counted from
    /// 0 spread about evenly.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_stft::HopOffset;
    /// use tutti_units::Samples;
    ///
    /// let hop = Samples::new(256);
    /// let frames: Vec<usize> = (0..4).map(|i| HopOffset::spread(i).frames(hop).get()).collect();
    /// assert_eq!(frames, [0, 128, 64, 192]);
    /// ```
    #[must_use]
    pub const fn spread(index: u32) -> Self {
        Self(index.reverse_bits())
    }

    /// Returns the offset in frames for a hop of `hop` frames. It is below `hop`.
    ///
    /// See [`spread`](Self::spread) for an example.
    #[must_use]
    pub fn frames(self, hop: Samples) -> Samples {
        // Below `hop`, since the fraction is below 1.
        Samples::new(((u128::from(self.0) * hop.get() as u128) >> 32) as usize)
    }
}

/// Why [`Frame::at`] refused a position. Nothing changes then.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PlaceError {
    /// The position is before the last frame's.
    #[error("position {to} is before the last frame's {from}")]
    Backward {
        /// The last frame's position.
        from: i64,
        /// The position refused.
        to: i64,
    },
    /// The position is more than a window and one frame past the last one.
    ///
    /// The phase change over such a step cannot be measured.
    #[error("position {to} is more than a window and a frame past the last frame's {from}")]
    TooFar {
        /// The last frame's position.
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

/// A phase vocoder where you choose which part of a recording each output frame comes from.
///
/// Use it to play a recording you have in memory along your own path: slow, fast, speeding up, or
/// paused. For each frame you give the position in the recording and the window of samples around
/// it. The pitch stays the same however the position moves, as long as it does not go backwards.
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
///
/// # The loop
///
/// 1. [`start`](Self::start) at the first output frame you want.
/// 2. While [`ready`](Self::ready) is zero, take [`next_frame`](Self::next_frame), place it with
///    [`Frame::at`] and give its window to [`Placed::analyse`].
/// 3. [`read`](Self::read) what is ready, and go back to 2.
///
/// # Where does a frame land?
///
/// The vocoder has no latency. Output frame `n` comes from frames that start at or before `n`. A
/// position names the sample at the frame's centre, and the frame's centre falls on output frame
/// [`Frame::centre`]. So to follow a path `p(n)`, place each frame at `p(centre)`, rounded. With
/// `p(n) = n + d` the output is the recording `d` frames on, to the rounding of the transforms.
///
/// # How does a start sound?
///
/// [`start`](Self::start) first runs the frames that begin up to a window before the output you
/// asked for: `length / hop` of them. So the first frame you read is as full as any later one. You
/// may run them all at once or one at a time, with the same samples either way. The very first
/// keeps the phases it was read with.
///
/// # How do I keep attacks sharp?
///
/// A [`TransientDetector`](crate::TransientDetector) reads ahead and finds them. Report each with
/// [`transient`](Self::transient), giving its position in the recording and the output frame your
/// path puts it on. Then, unless [`Transients::Off`]:
///
/// - Frames centred within half a window and a hop of that output frame are read at unit speed
///   about the transient. There is one copy, on the frame given.
/// - Bins that rise in those frames keep their original phases (Röbel 2003). Other bins, such as a
///   steady tone under the hit, carry on as before.
/// - Frames before are kept from reading into it, and frames after from going back. A slow path
///   waits there and a fast one jumps.
///
/// Near one transient the path is left for up to `(window / 2 + hop) * |1 - speed|` frames of the
/// recording. Near a group it is under `(window * 3 / 2 + hop) * |1 - speed|`. With
/// [`Transients::Off`] an attack can land anywhere within `window / (2 * speed) + window / 2` of
/// where the path puts it.
///
/// To load what a stretch of output reads, ask [`PlacedReads`].
///
/// # What if attacks are very close together?
///
/// Transients less than a window apart in the recording are one group. Each keeps its distance from
/// the first, not the place the path puts it. From a window apart, each lands where the path puts
/// it, once.
///
/// A group longer than a window is cut off. A transient a window or more after its first, and less
/// than a window after its last, is refused with [`TransientError::TooClose`]. So the path is never
/// left for longer.
///
/// Where two are less than a window and two hops apart, they share the frames between them. Each
/// may then be out by less than a hop. At a speed over 1, two under a window apart in the output
/// also lose level in the frames they give up.
///
/// # Pausing
///
/// The same position twice measures nothing. Each partial then runs on at the frequency last
/// measured, or at its bin's frequency if none has been.
///
/// # Ring-out
///
/// [`tail`](Self::tail) is a window less one frame.
///
/// # Allocation
///
/// [`new`](Self::new) allocates everything. Nothing after that allocates, locks or waits.
///
/// # Background
///
/// This is time scale modification with identity phase locking, as in
/// [`PhaseVocoder`](crate::PhaseVocoder) (Julius O. Smith, *Spectral Audio Signal Processing*,
/// "Time Scale Modification"; Laroche and Dolson, IEEE Trans. Speech and Audio Processing 7(3),
/// 1999). Each partial's frequency is measured over the distance between two positions, and its
/// phase is carried on by that over one hop.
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
    /// Creates a vocoder of `width` channels, started at output frame 0.
    ///
    /// It allocates. See [`PlacedVocoder`] for an example.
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

    /// Returns the number of channels of each window and output block.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// Returns what it may read for a stretch of output, as it now treats transients.
    ///
    /// See [`PlacedReads`] for an example.
    #[must_use]
    pub fn reads(&self) -> PlacedReads {
        PlacedReads {
            length: self.stft.length() as i64,
            hop: self.stft.hop() as i64,
            transients: self.transients,
        }
    }

    /// Returns the window length.
    #[must_use]
    pub fn length(&self) -> Samples {
        Samples::new(self.stft.length())
    }

    /// Returns how far output reaches past the last frame holding a sample: a window less one.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.stft.tail()
    }

    /// Forgets every frame and starts the output at frame `first`.
    ///
    /// Frame 0 is the one [`HopOffset`] is measured from. The next frame run is the earliest on the
    /// grid that overlaps `first`.
    ///
    /// See [`PlacedVocoder`] for an example.
    pub fn start(&mut self, first: i64) {
        let (length, hop) = (self.stft.length() as i64, self.stft.hop() as i64);
        let earliest = first - length + 1;
        self.next = earliest + (self.offset - earliest).rem_euclid(hop);
        self.stft.clear();
        self.stft.skip_output((first - self.next) as usize);
        self.last = None;
        self.ahead = 0;
    }

    /// Lets the next frame take any position, forward or back, without restarting the output.
    ///
    /// Use it to jump when there is no time to prime. The next frame keeps the phases it is read
    /// with, and the frames on either side overlap. Waiting transients are forgotten, since they
    /// belonged to the old path.
    pub fn relocate(&mut self) {
        self.last = None;
        self.ahead = 0;
    }

    /// Returns whether transients are kept whole. The default is [`Transients::Preserve`].
    #[must_use]
    pub fn transients(&self) -> Transients {
        self.transients
    }

    /// Sets whether transients are kept whole.
    ///
    /// [`Transients::Off`] forgets the waiting ones.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_stft::{
    ///     ColaGeometry, HopOffset, HopSize, PlacedVocoder, StftGeometry, Transients, WindowLength,
    /// };
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// let mut vocoder = PlacedVocoder::<f32>::new(
    ///     ChannelCount::MONO,
    ///     ColaGeometry::try_from(geometry)?,
    ///     HopOffset::spread(0),
    /// );
    /// vocoder.set_transients(Transients::Off);
    /// assert_eq!(vocoder.transients(), Transients::Off);
    /// // With transients off, a report is accepted and ignored.
    /// assert_eq!(vocoder.transient(5_000, 5_000), Ok(()));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_transients(&mut self, transients: Transients) {
        self.transients = transients;
        if transients == Transients::Off {
            self.ahead = 0;
        }
    }

    /// Reports a transient at `position` in the recording, which your path puts on output frame
    /// `output`.
    ///
    /// Report them in order, and early. Let `m` be the window length plus two hops. Before you run
    /// the frame centred on `c`, report every transient your path puts no later than `c + m`. Also
    /// report those no more than `m` past the path's position at `c`. A
    /// [`TransientDetector`](crate::TransientDetector) needs two more hops of input to find one, so
    /// read that far ahead.
    ///
    /// Under [`Transients::Off`] it does nothing.
    ///
    /// # Errors
    ///
    /// Returns a [`TransientError`], and the transient is then treated as any other sound.
    ///
    /// See [`set_transients`](Self::set_transients) for an example.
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

    /// Returns how many finished output frames are waiting to be read.
    #[must_use]
    pub fn ready(&self) -> Samples {
        Samples::new(self.stft.unread())
    }

    /// Returns the next frame to place, or `None` while output is [ready](Self::ready).
    ///
    /// A frame is run only after the output before it has been read.
    pub fn next_frame(&mut self) -> Option<Frame<'_, F>> {
        (self.stft.unread() == 0).then_some(Frame { vocoder: self })
    }

    /// Copies finished output to the front of `output` and returns the frames written.
    ///
    /// It writes as much as fits and leaves the rest of `output` as it was.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] when `output` does not have [`width`](Self::width)
    /// channels.
    ///
    /// See [`PlacedVocoder`] for an example.
    pub fn read(&mut self, mut output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        self.stft.check_output(&output)?;
        Ok(Samples::new(self.stft.read_finished(&mut output)))
    }
}

/// The next frame of a [`PlacedVocoder`], waiting for its position.
#[derive(Debug)]
pub struct Frame<'a, F: Float + FftFloat> {
    vocoder: &'a mut PlacedVocoder<F>,
}

impl<'a, F: Float + FftFloat> Frame<'a, F> {
    /// Returns the output frame the frame's centre falls on.
    ///
    /// It may be before the first one you want, or before 0.
    #[must_use]
    pub fn centre(&self) -> i64 {
        self.vocoder.next + (self.vocoder.stft.length() / 2) as i64
    }

    /// Places the frame's centre on sample `position` of the recording.
    ///
    /// A step of exactly a window and one frame, which rounding a path at full speed can give,
    /// counts as a window. Read the window at [`Placed::position`], which may differ from
    /// `position` near a transient.
    ///
    /// # Errors
    ///
    /// Returns [`PlaceError`] when `position` is before the last frame's, or more than a window and
    /// a frame past it.
    ///
    /// See [`PlacedVocoder`] for an example.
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

/// A frame with its position set, waiting for its samples.
#[derive(Debug)]
pub struct Placed<'a, F: Float + FftFloat> {
    vocoder: &'a mut PlacedVocoder<F>,
    position: Position,
    /// Whether the frame is one of a transient's.
    transient: bool,
}

impl<F: Float + FftFloat> Placed<'_, F> {
    /// Returns the sample of the recording to centre the window on.
    ///
    /// The window is the `length` samples starting `length / 2` before it, with silence where the
    /// recording has none.
    #[must_use]
    pub fn position(&self) -> i64 {
        self.position.taken
    }

    /// Runs the frame on `window`, which finishes one hop of output.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `window` does not have
    /// [`width`](PlacedVocoder::width) channels, and [`BlockMismatch::Frames`] when it is not
    /// [`length`](PlacedVocoder::length) samples long. Nothing changes then.
    ///
    /// See [`PlacedVocoder`] for an example.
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
