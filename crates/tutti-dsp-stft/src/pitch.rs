#[cfg(test)]
mod tests;

use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_interpolation::cubic_hermite;
use tutti_units::{Cents, Db, FrequencyRatio, Latency, Real, Samples, StretchFactor, Tail, Unit};

use crate::stft::Feed;
use crate::{ColaGeometry, FftFloat, Stft};
use tutti_dsp_processor::StatefulProcessor;

/// The finished output frames the cubic read looks ahead of its position: the frame after the
/// one it reads, and the one after that.
const LOOKAHEAD: usize = 2;

/// Frames of the lead that cover a caller rounding its output counts to whole frames: one output
/// frame is up to four input frames at the lowest stretch, and the errors of successive calls
/// partly cancel. Sixteen is three times the worst a push-driven loop met (5 frames
/// over 2000 calls with the stretch redrawn every call across its range).
const ROUNDING: usize = 16;

/// How far to move a pitch, in cents, up to two octaves either way.
///
/// A cent is a hundredth of a semitone, so 100 is a semitone, 1200 an octave and 0 no change.
/// [`new`](Self::new) returns `None` outside the range and for NaN. [`clamped`](Self::clamped)
/// limits the value instead. The whole range is allowed at any stretch.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::PitchShift;
/// use tutti_units::Cents;
///
/// assert_eq!(PitchShift::new(1_200.0).map(PitchShift::ratio), Some(2.0));
/// assert_eq!(PitchShift::new(2_401.0), None);
/// assert_eq!(PitchShift::clamped(9_000.0), PitchShift::MAX);
///
/// let fifth = PitchShift::from_cents(Cents::new(700.0)).unwrap();
/// assert_eq!(fifth.cents(), Cents::new(700.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -2400.0, max = 2400.0, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PitchShift(f64);

impl PitchShift {
    /// No shift.
    pub const UNISON: Self = Self::NEUTRAL;

    /// Creates a shift from [`Cents`], or `None` outside two octaves either way.
    ///
    /// See [`PitchShift`] for an example.
    #[must_use]
    pub fn from_cents(cents: Cents) -> Option<Self> {
        Self::new(cents.get())
    }

    /// Returns the shift in [`Cents`].
    ///
    /// See [`PitchShift`] for an example.
    #[must_use]
    pub fn cents(self) -> Cents {
        Cents::new(self.0)
    }

    /// Returns the factor the shift multiplies frequencies by: 2 for an octave up.
    ///
    /// See [`PitchShift`] for an example.
    #[must_use]
    pub fn ratio(self) -> f64 {
        self.cents().to_pitch_ratio()
    }
}

/// Moves a sound higher or lower without changing its length.
///
/// It can also stretch the sound at the same time: the output is `stretch` times as long as the
/// input and `shift` higher.
///
/// # Examples
///
/// An octave up. It takes as many frames as it gives:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, PitchShifter, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples, StretchFactor};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// let mut shifter =
///     PitchShifter::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());
/// shifter.retarget(StretchFactor::UNITY, PitchShift::new(1_200.0).unwrap());
///
/// let source = vec![0.25f32; 512];
/// let mut out = vec![0.0f32; 512];
/// let counts = shifter.process(Planes::mono(&source), PlanesMut::mono(&mut out)).unwrap();
/// assert_eq!(counts.produced.get(), 512);
/// ```
///
/// # How late is the output?
///
/// [`latency`](Self::latency) is one window plus a fixed [`lead`](Self::lead) of silence. The lead
/// is what lets the shift and stretch move freely without the input running short. A source that
/// supplies `1 / stretch` input frames for each output frame asked for is never short. At unity
/// stretch that is `n` frames in for `n` out.
///
/// # What happens when a control changes?
///
/// Both apply from the next output frame, and the phase history carries on. A shift too low for the
/// stretch is raised to the lowest one allowed, and [`shift`](Self::shift) reports what is in use.
///
/// # Background
///
/// A shift by a ratio `r` is a time stretch by `r` followed by resampling at `r`, which restores
/// the length and moves the pitch (Julius O. Smith, *Spectral Audio Signal Processing*, "Time Scale
/// Modification"). Here a [`PhaseVocoder`](crate::PhaseVocoder) stretches by `stretch * r`, and
/// each output frame reads its result `r` frames on, using [`cubic_hermite`] through four frames.
#[derive(Clone)]
pub struct PitchShifter<F: Float + FftFloat> {
    vocoder: crate::PhaseVocoder<F>,
    stretch: StretchFactor,
    shift: PitchShift,
    /// The shift in force as a frequency ratio: the finished output frames one output frame
    /// moves the read, never under what keeps a frame's step within the window.
    ratio: f64,
    /// The `ratio` in force when each frame was run, by frame index modulo its length: a frame's
    /// hop of finished output is read at the step it was made at.
    steps: Vec<f64>,
    /// Where the next output frame reads the finished output, fractional.
    read: f64,
}

impl<F: Float + FftFloat> fmt::Debug for PitchShifter<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PitchShifter")
            .field("stft", &self.vocoder.stft)
            .field("stretch", &self.stretch)
            .field("shift", &self.shift)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> PitchShifter<F> {
    /// Creates a shifter of `width` channels, at unity stretch and no shift.
    ///
    /// See [`PitchShifter`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry) -> Self {
        let (length, hop) = (geometry.length().get(), geometry.hop().get());
        let lead = Self::lead_for(length, hop);
        let finished_len = (6 * hop + 8).next_power_of_two();
        let stft = Stft::with_finished_len(width, geometry, finished_len, lead);
        let mut shifter = Self {
            vocoder: crate::PhaseVocoder::from_stft(stft),
            stretch: StretchFactor::UNITY,
            shift: PitchShift::UNISON,
            ratio: 1.0,
            steps: vec![1.0; (finished_len / hop).max(1)],
            read: 0.0,
        };
        shifter.retarget(StretchFactor::UNITY, PitchShift::UNISON);
        shifter
    }

    /// The frames of silence the stream is led with beyond the window: the read looks
    /// [`LOOKAHEAD`] finished frames ahead, a frame's position is set that far before the output
    /// reaches it, and a frame steps by at most `length / hop` input frames per hop of output.
    fn lead_for(length: usize, hop: usize) -> usize {
        (LOOKAHEAD * length).div_ceil(hop) + 2 + ROUNDING
    }

    /// Returns the number of channels, in and out.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.vocoder.width()
    }

    /// Returns the silence led in beyond the window: `2 * window / hop + 18` frames.
    ///
    /// The input asked for never runs further than this ahead of `1 / stretch` per output frame.
    #[must_use]
    pub fn lead(&self) -> Samples {
        Samples::new(self.vocoder.stft.latency().get().get() - self.vocoder.stft.length())
    }

    /// Returns the delay from an input impulse to its output at no shift and unity stretch.
    ///
    /// It is the window plus the [`lead`](Self::lead). Changing shift or stretch moves where an
    /// impulse lands, but not this figure.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.vocoder.latency()
    }

    /// Returns the stretch in use.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// Returns how long output can continue past an input impulse, at the current controls.
    ///
    /// It is `ceil(stretch / 2 + (window + 1) / ratio) - 1` frames, where `ratio` comes from
    /// [`shift`](Self::shift). A shift down makes it longer and a shift up shorter. After it the
    /// output is exactly silent. It is an upper bound. Read it again after
    /// [`retarget`](Self::retarget).
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        let window = self.vocoder.stft.length() as f64;
        let reach = 0.5 * self.stretch.get() + (window + 1.0) / self.ratio;
        match reach.ceil() as usize - 1 {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }

    /// Returns the shift in use: the one last given, or the lowest the stretch allows if higher.
    ///
    /// A frame may move at most one window through the input, so the frequency ratio cannot go
    /// below `hop / (window * stretch)`. With a hop of a quarter window or less, only a stretch
    /// under 1 can reach that limit. See [`retarget`](Self::retarget) for an example.
    #[must_use]
    pub fn shift(&self) -> PitchShift {
        // The ratio is above zero (the floor of `retarget` keeps it so), the one `FrequencyRatio` takes.
        FrequencyRatio::new(self.ratio).map_or(PitchShift::UNISON, |ratio| {
            PitchShift::clamped(Cents::from_pitch_ratio(ratio).get())
        })
    }

    /// Changes the stretch and the shift from the next output frame on, with no restart.
    ///
    /// It allocates nothing.
    ///
    /// # Examples
    ///
    /// The shortest stretch leaves no room to shift down:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, PitchShifter, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples, StretchFactor};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// let mut shifter = PitchShifter::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    /// assert_eq!(shifter.lead(), Samples::new(26));
    /// assert_eq!(shifter.latency().get(), Samples::new(1_050));
    ///
    /// shifter.retarget(StretchFactor::new(0.25).unwrap(), PitchShift::MIN);
    /// assert_eq!(shifter.shift(), PitchShift::UNISON);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn retarget(&mut self, stretch: StretchFactor, shift: PitchShift) {
        let (length, hop) = (
            self.vocoder.stft.length() as f64,
            self.vocoder.stft.hop() as f64,
        );
        self.stretch = stretch;
        self.shift = shift;
        self.ratio = shift.ratio().max(hop / (length * stretch.get()));
        self.vocoder.stft.set_rate(1.0 / stretch.get());
    }

    /// Forgets all that was heard, keeping the settings and the place in time.
    ///
    /// The windows go on falling on the input samples they would have fallen on, so what follows
    /// comes out as from one that had heard silence long enough for everything before to end. It
    /// is for a stream that goes on. After a finish or a discard, use
    /// [`restart`](Self::restart).
    pub fn reset(&mut self) {
        self.vocoder.stft.clear_sound();
        self.vocoder.lock.silence();
        self.steps.fill(self.ratio);
    }

    /// Starts a new stream, as one just built with these settings: the first window starts at
    /// the next sample.
    pub fn restart(&mut self) {
        self.vocoder.reset();
        self.read = 0.0;
        self.steps.fill(self.ratio);
    }

    /// Returns how many more input frames the next `output` frames take.
    ///
    /// Ask, read exactly that many from your source, then call [`process`](Self::process). Over a
    /// long run the figure averages `output / stretch`. One call is at most that plus
    /// `window + 2 * window / hop + 3`. It allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShifter, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// let mut shifter = PitchShifter::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    ///
    /// let needed = shifter.input_needed(Samples::new(512));
    /// let source = vec![0.25f32; needed.get()];
    /// let mut out = vec![0.0f32; 512];
    /// let counts = shifter.process(Planes::mono(&source), PlanesMut::mono(&mut out))?;
    /// assert_eq!((counts.consumed, counts.produced), (needed, Samples::new(512)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        let (required, _) = self.walk(output.get(), None);
        Samples::new(required.saturating_sub(self.vocoder.stft.fed()))
    }

    /// Reads `output` frames ahead without moving anything: the end of the last window a frame
    /// it runs needs, and the frames read. With a `budget` of input frames it stops at the first
    /// frame whose window would pass it.
    fn walk(&self, output: usize, budget: Option<usize>) -> (usize, usize) {
        let stft = &self.vocoder.stft;
        let (length, hop) = (stft.length(), stft.hop());
        let mut finished = stft.finished_frames();
        let mut last_start = stft.last_start();
        let mut slip = stft.slip();
        let mut read = self.read;
        let mut required = 0;
        for emitted in 0..output {
            let base = Real::floor(read) as usize;
            while finished < base + LOOKAHEAD + 1 {
                let extra = (finished as f64 - read) / self.ratio;
                let start = stft.place(last_start, emitted, extra, &mut slip);
                if budget.is_some_and(|budget| start + length > budget) {
                    return (required, emitted);
                }
                required = start + length;
                last_start = Some(start);
                finished += hop;
            }
            // A frame run in the walk is read at the ratio in force now; one run already, at
            // its own.
            let made = base / hop;
            read += if made < stft.frames_run() {
                self.steps[made % self.steps.len()]
            } else {
                self.ratio
            };
        }
        (required, output)
    }

    /// Moves a silent stream on by `frames` frames without the transforms.
    ///
    /// The result is bit for bit what [`process`](Self::process) would leave after `frames` of
    /// silence in and out. Use it at a stretch of 1, once the shifter has had only silence for at
    /// least [`latency`](Self::latency) plus [`tail`](Self::tail) frames, or since a
    /// [`reset`](Self::reset). Sound still inside is lost otherwise. It allocates nothing and takes
    /// time proportional to `frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShifter, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// let mut shifter = PitchShifter::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    /// // Nothing has been fed since it was built, so a second of silence can be skipped.
    /// shifter.advance(Samples::new(48_000));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let hop = self.vocoder.stft.hop();
        let mut ran = false;
        for _ in 0..frames.get() {
            let base = Real::floor(self.read) as usize;
            while self.vocoder.stft.finished_frames() < base + LOOKAHEAD + 1 {
                let slot = self.vocoder.stft.frames_run() % self.steps.len();
                self.steps[slot] = self.ratio;
                let extra = (self.vocoder.stft.finished_frames() as f64 - self.read) / self.ratio;
                self.vocoder.stft.skip_silent_frame(extra);
                ran = true;
            }
            self.read += self.steps[(base / hop) % self.steps.len()];
            self.vocoder.stft.tick(1);
        }
        self.vocoder.stft.skip_silent_input(frames.get());
        if ran {
            self.vocoder.lock.silence();
        }
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// The call takes input as the output needs it. Extra input is kept, up to about three windows.
    /// [`consumed`](StreamCounts::consumed) says how many frames to drop from the front of your
    /// input. If the input runs short, the rest of `output` is silence and
    /// [`produced`](StreamCounts::produced) says where it begins. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when a block does not have
    /// [`width`](Self::width) channels. Nothing is processed then.
    ///
    /// See [`PitchShifter`] for an example.
    pub fn process(
        &mut self,
        input: Planes<'_, F>,
        mut output: PlanesMut<'_, F>,
    ) -> Result<StreamCounts, BlockMismatch> {
        self.vocoder.stft.check_input(&input)?;
        self.vocoder.stft.check_output(&output)?;
        let wanted = output.frames().get();
        let mut feed = Feed::planes(&input);
        let produced = self.pump(&mut feed, Some(&mut output), wanted);
        let room = self.vocoder.stft.keep_room();
        let keep = room.min(feed.left());
        self.vocoder.stft.feed(&mut feed, keep);
        Ok(StreamCounts {
            consumed: Samples::new(feed.taken()),
            produced: Samples::new(produced),
        })
    }

    /// Restarts the stream at the first input frame given, with no silence ahead of it.
    ///
    /// Feed from one window before the place you want to hear. At no shift and unity stretch,
    /// output frame `k` is input frame `k`. The first window of output ramps in.
    /// [`discard`](Self::discard) skips the ramp cheaply.
    pub fn start_at_history(&mut self) {
        self.restart();
        self.vocoder.stft.start_at_history();
    }

    /// Runs the stream on by `output` frames without producing them.
    ///
    /// Phases are worked out as if the frames had been made, so what follows is in step. The counts
    /// are those [`process`](Self::process) would return. The next window of output is missing the
    /// skipped frames' share of the overlap. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels.
    /// Nothing is processed then.
    ///
    /// See [`Stft::discard`](crate::Stft::discard) for an example.
    pub fn discard(
        &mut self,
        input: Planes<'_, F>,
        output: Samples,
    ) -> Result<StreamCounts, BlockMismatch> {
        self.vocoder.stft.check_input(&input)?;
        let mut feed = Feed::planes(&input);
        self.vocoder.stft.set_discarding(true);
        let produced = self.pump(&mut feed, None, output.get());
        self.vocoder.stft.set_discarding(false);
        let keep = self.vocoder.stft.keep_room().min(feed.left());
        self.vocoder.stft.feed(&mut feed, keep);
        Ok(StreamCounts {
            consumed: Samples::new(feed.taken()),
            produced: Samples::new(produced),
        })
    }

    /// Returns how many frames [`finish`](Self::finish) would give now.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        let stft = &self.vocoder.stft;
        // A frame whose window passes the silence ends the walk; the cap is far past it.
        let (_, emitted) = self.walk(usize::MAX, Some(stft.fed() + stft.length()));
        Samples::new(emitted)
    }

    /// Writes the end of the stream, by feeding a window of silence.
    ///
    /// Call it after the last input frame has been taken, with `output` at least
    /// [`finish_len`](Self::finish_len) long. It returns the frames written, and the rest is
    /// silence. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] when `output` does not have [`width`](Self::width)
    /// channels. Nothing is processed then.
    ///
    /// See [`Stft::finish`](crate::Stft::finish) for an example.
    pub fn finish(&mut self, mut output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        self.vocoder.stft.check_output(&output)?;
        let wanted = output.frames().get();
        let mut feed = Feed::silence(self.vocoder.stft.length());
        Ok(Samples::new(self.pump(
            &mut feed,
            Some(&mut output),
            wanted,
        )))
    }

    /// Writes up to `wanted` output frames from `feed`, or runs them without the read when there is
    /// no `output`; the frames written.
    fn pump(
        &mut self,
        feed: &mut Feed<'_, '_, F>,
        mut output: Option<&mut PlanesMut<'_, F>>,
        wanted: usize,
    ) -> usize {
        let Self {
            vocoder,
            ratio,
            steps,
            read,
            ..
        } = self;
        let crate::PhaseVocoder { stft, lock, .. } = vocoder;
        let (length, hop) = (stft.length(), stft.hop());
        let width = output
            .as_ref()
            .map_or(0, |o| o.channels().count().min(stft.width().count()));
        let mut produced = 0;
        'frames: while produced < wanted {
            let base = Real::floor(*read) as usize;
            while stft.finished_frames() < base + LOOKAHEAD + 1 {
                let made = stft.frames_run();
                let slot = made % steps.len();
                steps[slot] = *ratio;
                let extra = (stft.finished_frames() as f64 - *read) / *ratio;
                let ran = stft.run_next(
                    feed,
                    &mut |frame, spectra| {
                        lock.rotate(&frame, spectra, length, hop);
                    },
                    extra,
                );
                if !ran {
                    break 'frames;
                }
            }
            if let Some(output) = output.as_deref_mut() {
                let t = F::from_design(*read - base as f64);
                for c in 0..width {
                    let at = |i: isize| stft.finished_at(c, base as isize + i);
                    output.plane_mut(c)[produced] = cubic_hermite(at(-1), at(0), at(1), at(2), t);
                }
            }
            *read += steps[(base / hop) % steps.len()];
            stft.tick(1);
            produced += 1;
        }
        if let Some(output) = output {
            for c in 0..output.channels().count() {
                let silent = if c < stft.width().count() {
                    produced
                } else {
                    0
                };
                output.plane_mut(c)[silent..].fill(F::ZERO);
            }
        }
        produced
    }
}

/// The answers are for a stretch of 1, the only one at which a shifter takes and gives the same
/// number of frames. At another it is never at rest, and its tail is [`Tail::Unknown`].
impl<F: Float + FftFloat> StatefulProcessor for PitchShifter<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        if self.stretch == StretchFactor::UNITY {
            Self::tail(self, floor)
        } else {
            Tail::Unknown
        }
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        let stft = &self.vocoder.stft;
        // The read is between two output frames, and takes two more on either side.
        self.stretch == StretchFactor::UNITY
            && stft
                .heard_end()
                .is_some_and(|end| end == 0 || self.read >= (end + 2) as f64)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}
