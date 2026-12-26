#[cfg(test)]
mod tests;

use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_interpolation::cubic_hermite;
use tutti_units::{Cents, FrequencyRatio, Latency, Real, Samples, StretchFactor, Tail, Unit};

use crate::stft::Feed;
use crate::{ColaGeometry, FftFloat, Stft};

/// The finished output frames the cubic read looks ahead of its position: the frame after the
/// one it reads, and the one after that.
const LOOKAHEAD: usize = 2;

/// Frames of the lead that cover a caller rounding its output counts to whole frames: one output
/// frame is up to four input frames at the lowest stretch, and the errors of successive calls
/// partly cancel. Sixteen is three times the worst a push-driven loop met (5 frames
/// over 2000 calls with the stretch redrawn every call across its range).
const ROUNDING: usize = 16;

/// A pitch shift: how far a [`PitchShifter`] moves the pitch, in cents, from two octaves down to
/// two octaves up.
///
/// 100 cents is a semitone and 1200 an octave; 0 leaves the pitch where it was. The range is
/// independent of the [`StretchFactor`]: a stretch of 4 takes a shift of two octaves up, though
/// the vocoder then runs at 16 times its input, and a [`retarget`](PitchShifter::retarget)
/// combines the two. [`new`](Self::new) returns `None` outside the range and for NaN, and so does
/// `TryFrom<f64>`; [`clamped`](Self::clamped) limits the value instead.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::PitchShift;
///
/// assert_eq!(PitchShift::new(1_200.0).map(PitchShift::ratio), Some(2.0));
/// assert_eq!(PitchShift::new(2_401.0), None);
/// assert_eq!(PitchShift::clamped(9_000.0), PitchShift::MAX);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -2400.0, max = 2400.0, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PitchShift(f64);

impl PitchShift {
    /// No shift.
    pub const UNISON: Self = Self::NEUTRAL;

    /// The shift by `cents`, or `None` outside two octaves either way.
    #[must_use]
    pub fn from_cents(cents: Cents) -> Option<Self> {
        Self::new(cents.get())
    }

    /// The shift in [`Cents`].
    #[must_use]
    pub fn cents(self) -> Cents {
        Cents::new(self.0)
    }

    /// The frequency ratio of the shift, `2^(cents / 1200)`: 2 for an octave up.
    #[must_use]
    pub fn ratio(self) -> f64 {
        self.cents().to_pitch_ratio()
    }
}

/// A pitch shifter over `width` channels in the float `F`: a [`PhaseVocoder`](crate::PhaseVocoder)
/// whose output is read at the frequency ratio by a cubic interpolator. The caller asks for output
/// frames and the shifter takes the input it needs.
///
/// After Julius O. Smith, *Spectral Audio Signal Processing*, "Time Scale Modification", which
/// notes that its Fourier dual, frequency scaling, can be done as time-scale modification preceded
/// or followed by sampling-rate conversion: a shift by the ratio `r` is a time-scale modification
/// by `r` followed by a resampling at `r`, which restores the duration and moves the pitch. The
/// vocoder stretches by `stretch * r` and each output frame reads the finished output `r` frames on
/// (a cubic Hermite read through four frames, [`cubic_hermite`]), so the two controls combine: the
/// output is `stretch` times as long as the input and `shift` higher.
///
/// The stream is led with a fixed [`lead`](Self::lead) of silence beyond the vocoder's window,
/// which makes the input the stream holds enough for the output it is asked for. The position of
/// each frame in the input follows the output frames read, `1 / stretch` input frames each whatever
/// the shift and however the controls change between calls, so the input
/// [`input_needed`](Self::input_needed) asks for never runs more than `lead` ahead of that
/// integral. A source whose input arrives as the integral of `1 / stretch` over the output it has
/// asked for (a processor that is given `n` input frames and asks for `n * stretch` output frames,
/// at unity stretch `n`) is never starved, at any shift, however either control moves.
/// [`latency`](Self::latency) is the window and the lead: the delay of an impulse at no shift and
/// no stretch.
///
/// Both controls apply from the next output frame read, and the phase history carries on. A shift
/// that would make a frame step through the input by more than the window is clamped to the lowest
/// the stretch allows: [`shift`](Self::shift) is the shift in force.
///
/// # Examples
///
/// A shift an octave up at unity stretch gives as many frames as it takes:
///
/// ```
/// use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};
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
    /// A shifter of `width` channels on `geometry`, at unity stretch and no shift.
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

    /// The channels of every block the shifter takes and writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.vocoder.width()
    }

    /// The frames of silence the stream is led with beyond the vocoder's window: twice the
    /// window over the hop, two, and a rounding allowance of sixteen. The input a call asks for
    /// runs at most this far ahead of the integral of `1 / stretch` over the output read, so a
    /// source that supplies that integral to within the lead is never starved.
    #[must_use]
    pub fn lead(&self) -> Samples {
        Samples::new(self.vocoder.stft.latency().get().get() - self.vocoder.stft.length())
    }

    /// The frames from an input impulse to its output at no shift and unity stretch: the window
    /// and the [`lead`](Self::lead), the lookahead of the cubic read included. A stretch or a
    /// shift moves where the impulse lands, not this figure.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.vocoder.latency()
    }

    /// The stretch in force.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// The frames the response to an input impulse reaches past the output frame the stream's
    /// clock reaches it on, then silence. A ceiling, never short of the response.
    ///
    /// An impulse at stream position `p` (the input frame plus the [`latency`](Self::latency)) is
    /// reached at output frame `stretch * p`, rounded up. The vocoder's frames that hold it finish
    /// output up to `window - 1` frames past a start that is under half a clock step beyond that
    /// frame, and the cubic read, which moves `ratio` finished frames per output frame and looks
    /// two ahead, writes output until its position passes the last of them by two. That is
    /// `ceil(stretch / 2 + (window + 1) / ratio) - 1` frames, with the `ratio` the shift in force
    /// gives (a shift down lengthens it, a shift up shortens it). Nothing follows but silence,
    /// exactly.
    ///
    /// The figure is for the controls in force; read it again after
    /// [`retarget`](Self::retarget).
    #[must_use]
    pub fn tail(&self) -> Tail {
        let window = self.vocoder.stft.length() as f64;
        let reach = 0.5 * self.stretch.get() + (window + 1.0) / self.ratio;
        match reach.ceil() as usize - 1 {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }

    /// The shift in force: the one last given, or the lowest the stretch allows if that is higher.
    ///
    /// A frame cannot step through the input by more than the window, or the phase advance of a
    /// bin is no longer measurable: the frequency ratio is clamped to `hop / (window * stretch)` or
    /// above. At a Hann, Hamming or Blackman geometry (a hop of a quarter of the window or less) it
    /// is the unison at the lowest stretch of 0.25, and a shift down is clamped there only below
    /// `hop / (window * stretch)`, which is a stretch under 1 at a quarter hop.
    #[must_use]
    pub fn shift(&self) -> PitchShift {
        // The ratio is above zero (the floor of `retarget` keeps it so), the one `FrequencyRatio` takes.
        FrequencyRatio::new(self.ratio).map_or(PitchShift::UNISON, |ratio| {
            PitchShift::clamped(Cents::from_pitch_ratio(ratio).get())
        })
    }

    /// Reads the stretch and the shift from the next output frame on; the phase history carries
    /// on. Allocates nothing.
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

    /// Back to silence at the controls in force: the stream starts again, with
    /// [`latency`](Self::latency) frames of silence ahead of it.
    pub fn reset(&mut self) {
        self.vocoder.reset();
        self.read = 0.0;
        self.steps.fill(self.ratio);
    }

    /// The input frames the next `output` frames take, beyond the input already given. No
    /// allocation.
    ///
    /// A source asks, reads exactly that many frames from wherever its cursor is, and calls
    /// [`process`](Self::process). The figure is at most `output / stretch` plus a window, twice
    /// the window over the hop, and three frames: `window + 2 * window / hop + 3`. The frames
    /// already given cover the frame in flight, which can sit up to a window behind the position
    /// the output has reached; a frame is placed up to twice the window over the hop ahead of it,
    /// where the read will want it; and the position is rounded to a whole sample. Over a long run
    /// it is `output / stretch`.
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

    /// Moves a silent stream on by `frames` frames, as [`process`](Self::process) with `frames`
    /// frames of silent input and as many of output would, without the transforms: what follows is
    /// what it would be, bit for bit. For a shifter at a stretch of 1, given nothing but silence
    /// for at least [`latency`](Self::latency) and [`tail`](Self::tail) frames (or since a
    /// [`reset`](Self::reset)), so that all it was given has come out; on one that still rings what
    /// is left is lost. Allocates nothing, and takes time linear in `frames`.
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
    /// Frames are taken from `input` as the output needs them; what the output does not need is
    /// kept up to the ring's room (about three windows) and counted in
    /// [`consumed`](StreamCounts::consumed), so the caller drops that many frames from the front of
    /// the input and no more. When the input is short of what `output` needs, the output is
    /// written as far as it reaches, the rest is silence, and [`produced`](StreamCounts::produced)
    /// says how far. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when `input` or `output` is not
    /// [`width`](Self::width) channels. Nothing is processed then.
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

    /// Back to silence like [`reset`](Self::reset), with the stream starting at the first input
    /// frame given: no silence leads it. A caller that holds the signal's own history starts a
    /// stream on it, feeding the history from `window` frames before the place it wants to hear.
    ///
    /// Output frame `k` at no shift and unity stretch is then the input's frame `k`, and the output
    /// over the first `window` frames is a ramp: the analysis frames that overlap it began before
    /// the history did. From frame `window` on it is steady, as a stream that had run all along.
    /// The frames whose output lies wholly inside the ramp need no synthesis
    /// ([`discard`](Self::discard)).
    pub fn start_at_history(&mut self) {
        self.reset();
        self.vocoder.stft.start_at_history();
    }

    /// Runs the stream `output` frames on as [`process`](Self::process) would, without the
    /// synthesis or the read: each frame is analysed and its phases solved, and nothing is
    /// inverse-transformed, overlap-added or read out.
    ///
    /// After `discard` the cursors, the phase history and the frames taken are those `process` over
    /// the same input and the same `output` leaves: the phases are as if the frames had been
    /// synthesised. What differs is the overlap-add: the frames run here added nothing to it, so
    /// the output of the next window of frames is short of the frames that would have overlapped
    /// it, and from there on it is `process`'s. The counts are `process`'s: `produced` is the
    /// output frames discarded. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not [`width`](Self::width) channels. Nothing is
    /// processed then.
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

    /// The output frames [`finish`](Self::finish) gives now: the frames a window of silence
    /// completes.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        let stft = &self.vocoder.stft;
        // A frame whose window passes the silence ends the walk; the cap is far past it.
        let (_, emitted) = self.walk(usize::MAX, Some(stft.fed() + stft.length()));
        Samples::new(emitted)
    }

    /// Feeds a window of silence after the last input frame and writes the output it completes
    /// into `output`, as far as `output` reaches: the last window of the input comes out.
    ///
    /// Call it once the last input frame has been taken, with `output` of at least
    /// [`finish_len`](Self::finish_len) frames. Returns the frames written; what follows them is
    /// silence. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not [`width`](Self::width) channels. Nothing is
    /// processed then.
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
