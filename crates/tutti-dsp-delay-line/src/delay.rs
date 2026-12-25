use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, MAX_CHANNELS};
use tutti_dsp_interpolation::{Modulation, Position, Ramp, RampBlock, Steps};
use tutti_units::{
    Bpm, Db, Feedback, Latency, ReadPosition, SampleRate, SampleSpan, Samples, Seconds, Tail,
};

use crate::ring_out::echo_train_to_input_limited;
use crate::stable_pair;
use crate::{
    ChannelTimes, DELAY_SLEW, DelayControls, DelayLayout, DelaySync, FeedbackLine, FeedbackRouting,
    InterpolationMode, NoteTimes,
};

/// The per-frame offsets a delay adds to its controls, in the audio's float. Both are required: a
/// control that nothing drives takes a signal of zeros, which leaves the control's value as it is,
/// bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](Delay::process) refuses a shorter one and renders nothing.
#[derive(Clone, Copy, Debug)]
pub struct DelaySignals<'a, F> {
    /// The offset of the delay time, of every channel, added by its law to each channel's ramped
    /// time in seconds (a [`Linear`](tutti_dsp_interpolation::Offset::Linear) offset is seconds)
    /// while the delay is [`Free`](DelaySync::Free); while it is [`Synced`](DelaySync::Synced) the
    /// signal moves nothing. The sum is clamped into the line: a delay past the longest reads the longest and one below 0
    /// is no delay.
    pub time: Modulation<'a, F>,
    /// The offset of the feedback, added by its law to the ramped feedback. The sum is clamped into
    /// `0..=`[`Feedback::MAX_STABLE`].
    pub feedback: Modulation<'a, F>,
}

/// What the frames run since the lines were last silent did: what the lines carry comes of it.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    /// The greatest gain per pass one ran.
    gain: f64,
    /// Whether the delay of one moved, or could have.
    moved: bool,
}

/// A feedback delay of any width: a [`FeedbackLine`] per channel, the loop that recirculates each
/// line's tap into itself and, through a [`FeedbackRouting`], into the others, and the ramps that
/// carry the times and the feedbacks from one control to the next (Julius O. Smith, *Physical Audio
/// Signal Processing*, "Delay Lines", "Feedback Comb Filters").
///
/// One frame of an uncoupled channel is [`FeedbackLine::tick`]: the feedback tap is read one frame
/// nearer than the output, the line takes `x + feedback * tap`, and the output is read at the delay
/// `d` after it, so the loop's period is `d` and the impulse response is `feedback^k` at `(k + 1) d`
/// frames (a whole `d`). A coupled frame reads every channel's tap before any line is written, adds
/// the routed taps scaled by the cross-feedback to each line's input, then reads the outputs. The
/// output is the delayed signal alone, the wet signal: the blend with the dry input is the graph's
/// mix.
///
/// **Time**, while the delay is [`Free`](DelaySync::Free), is channel 0's control, and the channels
/// past the first follow it ([`ChannelTimes::linked`]) or hold a time of their own. While it is
/// [`Synced`](DelaySync::Synced) each channel's time is its note's duration at the tempo, and a
/// tempo that moves moves the time through the same ramp. Every channel has a time ramp of its own,
/// so a switch between the two moves each channel from where it is. The time ramps at most
/// [`DELAY_SLEW`] frames of delay per frame (a moving delay is a pitch bend, so its speed is
/// bounded and not its duration); the feedback and the cross-feedback ramp over the `steps` the
/// delay was built with. A [`DelaySignals`] frame is added to the ramped time or feedback of that
/// frame and is never ramped itself: a delay time moved at audio rate is a flanger, and a jump of the
/// control under it still ramps.
///
/// **The loop cannot grow,** at any feedback and any movement of the time: each line is a
/// [`FeedbackLine`], which limits what it feeds back to the window's peak times `min(w, (3 + g) /
/// (4 g))`, `g` the feedback and the cross-feedback together and `w` the read's weight sum. A
/// nearest or linear read is never limited, nor a cubic read at `g` of 0.75 or less.
///
/// The delay owns its ramps, and its render does not depend on where the stream is cut into blocks.
///
/// A NaN or an infinity in the input reaches a line's loop and would recirculate: a line that was
/// pushed one is reset after the block, so the block that wrote it is passed on and the next one
/// starts from silence. The echoes in flight in that line are dropped with it.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// # Examples
///
/// A mono delay of 20 frames at a rate of 1 kHz, with the impulse appearing 20 frames later:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelaySignals, DelayTime};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{SampleRate, Samples, Seconds};
///
/// let rate = SampleRate::new(1_000.0).unwrap();
/// let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::new(Seconds::new(1.0)).unwrap());
/// let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
/// delay.retarget(&DelayControls { time: Seconds::new(0.02), ..DelayControls::DEFAULT }, None);
/// delay.jump_to_target();
///
/// let mut input = [0.0f32; 64];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// let zeros = [0.0f32; 64];
/// let silent = Modulation { law: Offset::Linear, frames: &zeros };
/// delay.process(DelaySignals { time: silent, feedback: silent }, &mut block).unwrap();
/// assert_eq!(output.iter().position(|&y| y != 0.0), Some(20));
/// ```
#[derive(Clone, Debug)]
pub struct Delay<F> {
    lines: Box<[FeedbackLine<F>]>,
    /// Each channel's feedback tap of the frame, read before any line is written (the coupled
    /// loop's).
    taps: Box<[F]>,
    interpolation: InterpolationMode,
    routing: FeedbackRouting,
    /// The routing's weights at `F`, row-major by the line fed: widened once at build.
    weights: Box<[F]>,
    times: ChannelTimes,
    notes: NoteTimes,
    rate: SampleRate,
    /// The longest delay a line holds.
    end: ReadPosition,
    /// The longest delay in seconds.
    max: Seconds,
    /// Where the times were last set from: a time signal drives the delay only while
    /// [`Free`](DelaySync::Free).
    sync: DelaySync,
    time: [Ramp<Position>; MAX_CHANNELS],
    feedback: Ramp<F>,
    cross: Ramp<F>,
    /// The steps a feedback ramp takes.
    steps: Samples,
    /// Whether the last call that ran a frame had a signal that was not zero.
    driving: bool,
    fed: Fed,
}

impl<F: Float> Delay<F> {
    /// Creates a silent delay of `layout` at `rate`: a line per channel of `ceil(max_delay * rate)`
    /// frames, starting on no delay and no feedback. The feedback and cross-feedback take `steps`
    /// frames to reach a new control. Allocates, so call it when setting up and not from a
    /// real-time audio callback.
    #[must_use]
    pub fn new(layout: &DelayLayout, rate: SampleRate, steps: Samples) -> Self {
        let width = layout.width().count();
        let cap = layout.max_delay().frames(rate);
        let routing = *layout.routing();
        Self {
            lines: (0..width)
                .map(|_| FeedbackLine::new(cap, layout.interpolation()))
                .collect(),
            taps: vec![F::ZERO; width].into_boxed_slice(),
            interpolation: layout.interpolation(),
            routing,
            weights: (0..width * width)
                .map(|k| F::from_unit(routing.weight(k / width, k % width)))
                .collect(),
            times: *layout.times(),
            notes: *layout.notes(),
            rate,
            end: ReadPosition::from_samples(cap),
            max: layout.max_delay().get(),
            sync: DelaySync::Free,
            time: [Ramp::new(Position::new(ReadPosition::ZERO)); MAX_CHANNELS],
            feedback: Ramp::new(F::ZERO),
            cross: Ramp::new(F::ZERO),
            steps,
            driving: false,
            fed: Fed::default(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.lines.len())
    }

    /// The rate the lines were sized at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Whether every line is [at rest](FeedbackLine::is_at_rest): silent input gives exactly 0 out for ever,
    /// whatever the ramps do. One comparison a channel.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.lines.iter().all(FeedbackLine::is_at_rest)
    }

    /// Silences every line. The ramps keep their targets, and [`tail`](Self::tail) no longer counts
    /// what earlier feedbacks and signals fed the lines.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
        self.taps.fill(F::ZERO);
        self.driving = false;
        self.fed = Fed::default();
    }

    /// Moves the ramps of the times, the feedback and the cross-feedback on by `frames` frames, as
    /// processing that many does, without touching the lines, in constant time. For a delay whose
    /// lines are [at rest](Self::is_at_rest) this is a run of `frames` frames of silent input at
    /// offsets of zero, bit for bit: a caller that skips such a stretch calls it with the frames it
    /// skipped, and a ramp in flight is where the run leaves it. A delay that still echoes is not
    /// moved on by this.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Delay, DelayLayout, DelayTime};
    /// use tutti_units::{SampleRate, Samples, Seconds};
    ///
    /// let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::new(Seconds::new(1.0)).unwrap());
    /// let mut delay = Delay::<f32>::new(&layout, SampleRate::HZ_48000, Samples::new(16));
    /// assert!(delay.is_at_rest());
    /// delay.advance(Samples::new(100_000));
    /// assert!(delay.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        for time in &mut self.time {
            time.advance(frames);
        }
        self.feedback.advance(frames);
        self.cross.advance(frames);
    }

    /// Moves every ramp to its target immediately, skipping the transition. Call it after the first
    /// `retarget` so the delay starts at its settings and does not fade in.
    pub fn jump_to_target(&mut self) {
        for time in &mut self.time {
            time.jump_to_target();
        }
        self.feedback.jump_to_target();
        self.cross.jump_to_target();
    }

    /// `secs` as a delay position: clamped into `0..=max_delay` and into the line. A time that is
    /// not finite is no delay.
    fn position(&self, secs: Seconds) -> ReadPosition {
        let secs = Seconds::new(
            Seconds::finite(secs.get())
                .unwrap_or(Seconds::ZERO)
                .get()
                .clamp(0.0, self.max.get()),
        );
        ReadPosition::from_seconds(secs, self.rate).min(self.end)
    }

    /// Channel `c`'s delay while [`Free`](DelaySync::Free) at `controls`: channel 0's time, which
    /// the channels past the first follow when they are linked, or the time of their own.
    fn target_of(&self, c: usize, controls: &DelayControls) -> ReadPosition {
        if c == 0 || self.times.is_linked() {
            self.position(controls.time)
        } else {
            // The layout holds one time for each channel past the first.
            self.position(self.times.fixed()[c - 1])
        }
    }

    /// Channel `c`'s note at `tempo`, as a delay position: the frames of its beats
    /// ([`Bpm::to_frames_per_beat`]), clamped into the line. A tempo too slow for a finite count of
    /// frames a beat reads as the longest delay.
    fn note_position(&self, c: usize, tempo: Bpm) -> ReadPosition {
        let beats = self.notes.channel_note(c).to_beat_duration();
        tempo
            .to_frames_per_beat(self.rate)
            .map_or(self.end, |per_beat| {
                ReadPosition::from_span(SampleSpan::clamped(per_beat.to_frames(beats)))
                    .min(self.end)
            })
    }

    /// Sets the targets of the delay's ramps from `controls` and the current `tempo` (`None` when no
    /// tempo is known yet).
    ///
    /// While [`Free`](DelaySync::Free) each channel's time goes to its seconds: a time past the
    /// longest reads as the longest and one that is not finite as none. While
    /// [`Synced`](DelaySync::Synced) it goes to its note at `tempo`, clamped into the line; with no
    /// tempo yet the times keep their targets. Either way a time reaches its target at no more than
    /// [`DELAY_SLEW`] frames of delay per frame from where it is, so switching
    /// [`DelayControls::sync`] glides the delay time (and bends the pitch briefly) instead of
    /// clicking, and setting the same target again leaves the ramp as it is.
    ///
    /// # Examples
    ///
    /// A quarter note at 120 beats a minute is 500 ms, which is 500 frames at 1 kHz:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_delay_line::{
    ///     Delay, DelayControls, DelayLayout, DelaySignals, DelaySync, DelayTime,
    /// };
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_units::{Bpm, SampleRate, Samples, Seconds};
    ///
    /// let rate = SampleRate::new(1_000.0).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::new(Seconds::new(1.0)).unwrap());
    /// let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
    /// let synced = DelayControls { sync: DelaySync::Synced, ..DelayControls::DEFAULT };
    /// delay.retarget(&synced, Some(Bpm::new(120.0).unwrap()));
    /// delay.jump_to_target();
    ///
    /// let mut input = [0.0f32; 600];
    /// input[0] = 1.0;
    /// let mut output = [0.0f32; 600];
    /// let mut block = Block::new(
    ///     Planes::new(&input, ChannelCount::MONO).unwrap(),
    ///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    /// )
    /// .unwrap();
    /// let zeros = [0.0f32; 600];
    /// let silent = Modulation { law: Offset::Linear, frames: &zeros };
    /// delay.process(DelaySignals { time: silent, feedback: silent }, &mut block).unwrap();
    /// assert_eq!(output.iter().position(|&y| y != 0.0), Some(500));
    /// ```
    pub fn retarget(&mut self, controls: &DelayControls, tempo: Option<Bpm>) {
        self.sync = controls.sync;
        let width = self.lines.len();
        let slew = Steps::Rate(DELAY_SLEW);
        match (controls.sync, tempo) {
            (DelaySync::Free, _) => {
                for c in 0..width {
                    let to = self.target_of(c, controls);
                    self.time[c].retarget_by(Position::new(to), slew);
                }
            }
            (DelaySync::Synced, Some(tempo)) => {
                for c in 0..width {
                    let to = self.note_position(c, tempo);
                    self.time[c].retarget_by(Position::new(to), slew);
                }
            }
            (DelaySync::Synced, None) => {}
        }
        let steps = Steps::Fixed(self.steps);
        let cross = if self.routing.is_none() {
            F::ZERO
        } else {
            F::from_unit(controls.cross_feedback)
        };
        self.feedback
            .retarget_by(F::from_unit(controls.feedback), steps);
        self.cross.retarget_by(cross, steps);
    }

    /// The processing latency: none, the echo is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the delay rings after its input stops, until it is `floor` down, for the controls
    /// it was last given. The result may be longer than the true ring-out but never shorter, and is
    /// at most a finite [`DelayLayout::tail`] at the same `floor`. `tutti-dsp-lti`'s `TAIL_FLOOR`
    /// is the usual `floor`.
    ///
    /// `floor` is read against the peak of the input, whatever the input: one of a single sign adds
    /// every echo, so the figure is the passes after which the echoes still to come sum to the floor
    /// (see [`echo_train_to_input_limited`]), a pass keeping `g = feedback + cross_feedback` of what it
    /// carries (a routing's rows sum to at most 1 in magnitude, and [`stable_pair`] bounds the pair
    /// to [`Feedback::MAX_STABLE`] where it is read).
    ///
    /// A pass takes at most the longest channel's delay and the spread of its read. The figure is the
    /// first echo and the passes to the floor, each that long, at the longer of the delay and the
    /// larger of the gain over the ramps where they are and where they go: a ramp in flight has each
    /// of its two feedbacks between its own ends.
    ///
    /// **What the lines already carry** was fed round by the frames that ran. Until they are silent
    /// ([`reset`](Self::reset) or [at rest](Self::is_at_rest)), the passes are counted at the
    /// greatest `g` a frame has run if it is the larger, so a lower feedback shortens the figure
    /// only then, and a time ramp or a signal that has run leaves the delay counted as moving.
    ///
    /// **A read with negative weights** (cubic, or Lagrange of order 2 or more) may answer more
    /// than the frames it reads, so past a `g` of `3 / (4 w - 1)`, `w` its weights' sum (0.75 for a
    /// cubic read), the figure is [`echo_train_to_input_limited`]'s: a pass keeps at most `(3 + g) /
    /// 4` and reads as far back as the limit's window, 1288 frames past the delay. Up to it a delay
    /// at rest is bounded through the read's response and a moving one (a time ramp on its way, or
    /// [`Synced`](DelaySync::Synced), whose tempo moves the times between blocks without a control
    /// moving) through the sum of its weights. A synced figure is for the longest delay the line
    /// holds.
    ///
    /// **With [signals](DelaySignals).** While the last call that ran a frame had one that was not
    /// zero, what the next frames are moved by is not known, so the figure is the most any signal
    /// reaches: the longest line, `g` at [`Feedback::MAX_STABLE`] and a moving time, which is
    /// [`DelayLayout::tail`]'s figure. Every delay is clamped into the line and the pair of
    /// feedbacks into the stable range whatever the signals say, and a pass keeps at most `p = min(w
    /// g, (3 + g) / 4)` of the peak it reads, so the echoes of more than `n` passes add to at most
    /// `w p^n / (1 - p)` of the input's peak: the level is covered as well as the length. Once the
    /// signals are zero again, the `g` they reached counts as what any frame ran does.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.driving {
            return self.driven_ceiling(floor);
        }
        self.ring(
            floor,
            self.sync,
            |c| self.time[c].target().get(),
            self.feedback.target(),
            self.cross.target(),
        )
    }

    /// Returns what [`tail`](Self::tail) to `floor` would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the delay. The tempo does not matter: a
    /// [`Synced`](DelaySync::Synced) delay is the longest the line holds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelayTime};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Feedback, SampleRate, Samples, Seconds};
    ///
    /// let rate = SampleRate::new(1_000.0).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::new(Seconds::new(1.0)).unwrap());
    /// let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
    /// let controls = DelayControls {
    ///     time: Seconds::new(0.1),
    ///     feedback: Feedback::new(0.5).unwrap(),
    ///     ..DelayControls::DEFAULT
    /// };
    /// let asked = delay.tail_at(&controls, TAIL_FLOOR);
    /// delay.retarget(&controls, None);
    /// assert_eq!(delay.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &DelayControls, floor: Db) -> Tail {
        if self.driving {
            return self.driven_ceiling(floor);
        }
        let cross = if self.routing.is_none() {
            F::ZERO
        } else {
            F::from_unit(controls.cross_feedback)
        };
        self.ring(
            floor,
            controls.sync,
            |c| self.target_of(c, controls),
            F::from_unit(controls.feedback),
            cross,
        )
    }

    /// The tail while signals move the time or the feedback: the longest line at the highest gain,
    /// moving.
    fn driven_ceiling(&self, floor: Db) -> Tail {
        echo_train_to_input_limited(
            (self.end.frames().get() + self.interpolation.spread()) as f64,
            2,
            self.interpolation.taps(),
            Feedback::MAX_STABLE.get(),
            true,
            floor,
        )
    }

    /// The tail of a delay in `sync` whose ramps go to `time_to(c)` for channel `c`, `feedback_to`
    /// and `cross_to`: the larger of where each ramp is and where it goes, as
    /// [`tail`](Self::tail) says.
    fn ring(
        &self,
        floor: Db,
        sync: DelaySync,
        time_to: impl Fn(usize) -> ReadPosition,
        feedback_to: F,
        cross_to: F,
    ) -> Tail {
        let larger = |ramp: &Ramp<F>, to: F| -> f64 { f64::max(ramp.now().into(), to.into()) };
        let (feedback, cross) = stable_pair(
            Feedback::clamped(larger(&self.feedback, feedback_to)),
            Feedback::clamped(larger(&self.cross, cross_to)),
        );
        let longest = if sync == DelaySync::Synced {
            self.end
        } else {
            (0..self.lines.len())
                .flat_map(|c| [self.time[c].now().get(), time_to(c)])
                .max()
                .unwrap_or(ReadPosition::ZERO)
        };
        let whole = longest.frames();
        let frames = if ReadPosition::from_samples(whole) < longest {
            whole.get() + 1
        } else {
            whole.get()
        };
        let gain = Feedback::clamped(feedback.get() + cross.get()).get();
        // Silent lines carry nothing of what fed them.
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        let gain = f64::max(gain, fed.gain);
        let moving = sync == DelaySync::Synced
            || fed.moved
            || (0..self.lines.len()).any(|c| self.time[c].now().get() != time_to(c));
        let trip = (frames + self.interpolation.spread()) as f64;
        let taps = self.interpolation.taps();
        echo_train_to_input_limited(trip, 2, taps, gain, moving, floor)
    }

    /// Runs the block's input through the delay into its output, frame `i` at the ramps' step
    /// `taken + 1 + i`.
    ///
    /// Channel `c` of the input feeds channel `c` of the output. Each channel's time is its ramped
    /// time moved by the time signal's offset of the frame, and the feedback is the ramped feedback
    /// moved by the feedback signal's: the sum is clamped into the line and into the stable range,
    /// and an offset that is not finite is 0. A signal of zeros is the controls alone, bit for bit, and a call whose signals are all zero
    /// takes the loop that reads no signal.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the delay's width, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
    pub fn process(
        &mut self,
        signals: DelaySignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let n = frames.get();
        signals.time.check(frames)?;
        signals.feedback.check(frames)?;
        let w = width.count();
        let (input, mut output) = block.split();
        let xs: [&[F]; MAX_CHANNELS] =
            core::array::from_fn(|c| if c < w { &input.plane(c)[..n] } else { &[] });
        let mut planes = output.iter_mut();
        let mut ys: [&mut [F]; MAX_CHANNELS] = core::array::from_fn(|_| match planes.next() {
            Some(plane) => &mut plane[..n],
            None => &mut [],
        });

        let coupled = !self.routing.is_none()
            && (self.cross.now() != F::ZERO || self.cross.target() != F::ZERO);
        // Lines at rest carry nothing of an earlier call.
        if self.is_at_rest() {
            self.fed = Fed::default();
        }
        let from: (f64, f64) = (self.feedback.now().into(), self.cross.now().into());
        let times: [RampBlock<Position>; MAX_CHANNELS] =
            core::array::from_fn(|c| self.time[c].block(frames));
        let feedback = self.feedback.block(frames);
        let cross = self.cross.block(frames);

        // Self- and cross-feedback feed the same loop, so they are bounded as a pair whatever
        // moves them.
        let bounded = |feedback: f64, cross: f64| -> (F, F) {
            let (feedback, cross) =
                stable_pair(Feedback::clamped(feedback), Feedback::clamped(cross));
            (F::from_unit(feedback), F::from_unit(cross))
        };
        // A time signal moves the delay only while it is timed in seconds.
        let free = self.sync == DelaySync::Free;
        let moving = times[..w].iter().any(|t| t.blended().get() > 0)
            || feedback.blended().get() > 0
            || cross.blended().get() > 0;
        // Offsets of zero move nothing by any law, so the cells alone are the result, bit for bit,
        // and the loop reads no signal. The choice is made for the whole call, and the bits do not
        // depend on it, so where the stream is cut changes nothing.
        let at_zero = signals.feedback.is_zero(frames) && (!free || signals.time.is_zero(frames));
        if n > 0 {
            self.driving = !at_zero;
            // The ramps are straight lines, so no frame's feedback is past both ends.
            let (fb, cf) = bounded(
                from.0.max(self.feedback.now().into()),
                from.1.max(self.cross.now().into()),
            );
            self.fed.gain = self.fed.gain.max(fb.into() + cf.into());
            self.fed.moved |= !at_zero || !free || times[..w].iter().any(|t| t.blended().get() > 0);
        }
        if at_zero && !moving {
            // Nothing moves and nothing is driven: every control is a constant of the loop.
            let (fb, cf) = bounded(feedback.target().into(), cross.target().into());
            self.run(
                &xs[..w],
                &mut ys[..w],
                coupled,
                |_| (fb, cf),
                |c, _| times[c].target().get(),
            );
        } else if at_zero {
            self.run(
                &xs[..w],
                &mut ys[..w],
                coupled,
                |i| bounded(feedback.value_at(i).into(), cross.value_at(i).into()),
                |c, i| times[c].value_at(i).get(),
            );
        } else {
            // The design of a frame is a pure function of the ramped values and the frame's offset,
            // so the last one is kept and a frame that repeats it costs a compare and no law.
            let mut last_gain: Option<([u64; 3], (F, F))> = None;
            let mut greatest = self.fed.gain;
            let gain = |i: usize| -> (F, F) {
                let (ramped, cross) = (feedback.value_at(i).into(), cross.value_at(i).into());
                let offset = signals.feedback.offset(i);
                let key = [ramped, cross, offset].map(f64::to_bits);
                if let Some((k, pair)) = last_gain
                    && k == key
                {
                    return pair;
                }
                let pair = bounded(signals.feedback.apply(ramped, i), cross);
                greatest = greatest.max(pair.0.into() + pair.1.into());
                last_gain = Some((key, pair));
                pair
            };
            let rate = self.rate.get();
            let mut last_delay: [Option<([u64; 2], ReadPosition)>; MAX_CHANNELS] =
                [None; MAX_CHANNELS];
            let delay_at = |c: usize, i: usize| -> ReadPosition {
                let ramped = times[c].value_at(i).get();
                if !free {
                    return ramped;
                }
                let offset = signals.time.offset(i);
                let key = [ramped.get(), offset.to_bits()];
                if let Some((k, at)) = last_delay[c]
                    && k == key
                {
                    return at;
                }
                // The law runs in seconds and the move is added to the position in frames, so an
                // offset of 0 is the position itself and the line's own fraction is not rounded
                // through seconds.
                let seconds = ramped.span().get() / rate;
                let moved = signals.time.apply(seconds, i);
                let at = ramped.saturating_add_frames((moved - seconds) * rate);
                last_delay[c] = Some((key, at));
                at
            };
            self.run(&xs[..w], &mut ys[..w], coupled, gain, delay_at);
            if n > 0 {
                self.fed.gain = greatest;
            }
        }
        for line in &mut self.lines {
            if !line.is_finite() {
                line.reset();
            }
        }
        Ok(())
    }

    /// The block, `gain(i)` the bounded `(feedback, cross)` pair at frame `i` and `delay_at(c, i)`
    /// channel `c`'s delay. Constant closures compile down to constants.
    #[inline(always)]
    fn run(
        &mut self,
        xs: &[&[F]],
        ys: &mut [&mut [F]],
        coupled: bool,
        mut gain: impl FnMut(usize) -> (F, F),
        mut delay_at: impl FnMut(usize, usize) -> ReadPosition,
    ) {
        let width = xs.len();
        if !coupled {
            // Independent channels: channel-outer, one line at a time.
            for (c, line) in self.lines.iter_mut().enumerate() {
                for (i, (y, &x)) in ys[c].iter_mut().zip(xs[c]).enumerate() {
                    let (fb, _) = gain(i);
                    *y = line.tick(x, delay_at(c, i), fb);
                }
            }
            return;
        }
        // Cross-fed: every channel's feedback tap is read before any line is written, so the loop
        // is frame-outer.
        for i in 0..ys[0].len() {
            let (fb, cf) = gain(i);
            for (c, line) in self.lines.iter().enumerate() {
                self.taps[c] = line.loop_tap(delay_at(c, i), fb + cf);
            }
            for (c, line) in self.lines.iter_mut().enumerate() {
                let mut sum = xs[c][i] + self.taps[c] * fb;
                for (&w, &tap) in self.weights[c * width..(c + 1) * width]
                    .iter()
                    .zip(&self.taps)
                {
                    if w != F::ZERO {
                        sum += w * cf * tap;
                    }
                }
                line.push(sum);
            }
            for (c, line) in self.lines.iter().enumerate() {
                ys[c][i] = line.read(delay_at(c, i));
            }
        }
    }
}

#[cfg(test)]
mod tests;
