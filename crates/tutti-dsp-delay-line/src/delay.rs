use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_processor::StatefulProcessor;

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

/// Per-frame changes to a delay's time and feedback while it processes a block.
///
/// Use it to *modulate* a delay: move its time or feedback sample by sample. A short delay whose
/// time is moved by a low-frequency oscillator is a flanger.
///
/// Each signal is applied on top of the settings from [`Delay::retarget`], after their smoothing,
/// and is not smoothed itself. Both are required, and at least as long as the block.
///
/// # Examples
///
/// Frames of 0 with [`Offset::Linear`](tutti_dsp_interpolation::Offset::Linear) leave a setting
/// alone. Here the time is moved from 20 ms to 30 ms, and the feedback is not moved:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelaySignals, DelayTime};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{SampleRate, Samples, Seconds};
///
/// let rate = SampleRate::new(1_000.0).unwrap();
/// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
/// let layout = DelayLayout::new(ChannelCount::MONO, longest).unwrap();
/// let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
/// let controls = DelayControls { time: Seconds::new(0.02), ..DelayControls::DEFAULT };
/// delay.retarget(&controls, None);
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
/// let later = [0.01f32; 64];
/// let zeros = [0.0f32; 64];
/// let signals = DelaySignals {
///     time: Modulation { law: Offset::Linear, frames: &later },
///     feedback: Modulation { law: Offset::Linear, frames: &zeros },
/// };
/// delay.process(signals, &mut block).unwrap();
/// assert!((output[30] - 1.0).abs() < 1e-4);
/// assert_eq!(output[20], 0.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct DelaySignals<'a, F> {
    /// The offset of the delay time, applied to every channel.
    ///
    /// The signal's *law* says how a value is applied to the time in seconds. With
    /// [`Linear`](tutti_dsp_interpolation::Offset::Linear) it is added, so the values are seconds.
    ///
    /// The result is clamped to between 0 and the longest delay. The signal has no effect while the
    /// delay is [`Synced`](DelaySync::Synced) to the tempo.
    pub time: Modulation<'a, F>,
    /// The offset of the feedback, applied by its law.
    ///
    /// The result is clamped to `0..=`[`Feedback::MAX_STABLE`].
    pub feedback: Modulation<'a, F>,
}

/// What the frames run since the lines were last silent did: what the lines carry comes of it.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    /// The greatest gain per pass one ran.
    gain: f64,
    /// Whether the delay of one moved, or could have.
    moved: bool,
    /// The longest delay one could have read at: a pass of the echoes took up to this long, also
    /// where the delay has since been made shorter.
    longest: ReadPosition,
    /// The silent input frames since the last that was not.
    silent: usize,
    /// The silent input frames from which every pass of the echoes takes up to `since_longest`,
    /// set by the last block that had sound or a signal, or moved the delay: where `silent` stands
    /// when that move ends, which may be still to come.
    since: usize,
    since_longest: ReadPosition,
}

/// An echo effect: plays its input again after a delay, and again, a little quieter each time.
///
/// The *delay time* sets how far apart the echoes are. The *feedback* sets how much of each echo
/// goes round again: at 0 there is one echo, and near 1 they fade very slowly.
///
/// Each channel has its own delay line. A [`FeedbackRouting`] can send one channel's echoes into
/// another, which makes a ping-pong delay.
///
/// The output holds only the echoes, so mix the original sound back in yourself. A delay time under
/// one frame is the exception: it passes some or all of the input straight through.
///
/// A [`DelayLayout`] holds what is chosen once, and [`DelayControls`] what you change while it
/// plays. For one channel without smoothing, see [`CombFilter`](crate::CombFilter).
///
/// # Examples
///
/// A stereo ping-pong. A click on the left is echoed on the left, then on the right, then on the
/// left again:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelaySignals, DelayTime};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Feedback, SampleRate, Samples, Seconds};
///
/// // Up to 1 s of delay at 1 kHz, so that 1 frame is 1 ms.
/// let rate = SampleRate::new(1_000.0).unwrap();
/// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
/// let layout = DelayLayout::new(ChannelCount::STEREO, longest).unwrap();
/// let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
/// let controls = DelayControls {
///     time: Seconds::new(0.02),
///     cross_feedback: Feedback::new(0.5).unwrap(),
///     ..DelayControls::DEFAULT
/// };
/// delay.retarget(&controls, None);
/// delay.jump_to_target();
///
/// // Planar blocks of 64 frames: the left channel, then the right.
/// let mut input = [0.0f32; 128];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 128];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// let zeros = [0.0f32; 64];
/// let none = Modulation { law: Offset::Linear, frames: &zeros };
/// delay.process(DelaySignals { time: none, feedback: none }, &mut block).unwrap();
///
/// let (left, right) = output.split_at(64);
/// assert_eq!((left[20], right[40], left[60]), (1.0, 0.5, 0.25));
/// ```
///
/// # Changing settings while playing
///
/// [`retarget`](Self::retarget) sets new targets, and the delay glides to them so that nothing
/// clicks. The output does not depend on how you split the stream into blocks.
///
/// - Feedback and cross-feedback arrive after the `steps` frames given to [`new`](Self::new).
/// - The delay time moves at most [`DELAY_SLEW`] frames of delay per frame. Moving it bends the
///   pitch of the echoes, so its speed is limited, not how long the move takes.
/// - [`jump_to_target`](Self::jump_to_target) skips the glide, as after the first `retarget`.
///
/// # Delay times per channel
///
/// While the delay is [`Free`](DelaySync::Free), the first channel uses [`DelayControls::time`].
/// The others follow it, or keep their own [`ChannelTimes`].
///
/// While it is [`Synced`](DelaySync::Synced), each channel lasts its own note at the tempo. A tempo
/// change moves the time with the same glide.
///
/// # Stability
///
/// No feedback setting and no movement of the delay time makes the echoes grow without limit.
/// Feedback and cross-feedback are [scaled](stable_pair) to sum to at most 0.99.
///
/// Each line also limits what it feeds back, as [`FeedbackLine`] describes. That never changes the
/// sound with linear or nearest reads, and with cubic only above a feedback of 0.75.
///
/// # Bad input
///
/// A NaN or an infinity in the input would circulate for ever. So a channel whose line received one
/// is reset after that block.
///
/// The block is passed on as it came out, the echoes waiting in that line are lost, and the next
/// block starts from silence.
///
/// # Algorithm
///
/// For a channel that no other feeds, one frame is [`FeedbackLine::tick`]. The loop repeats every
/// `d` frames, so for a whole `d` a click comes out as `feedback^k` at `(k + 1) * d`.
///
/// With routing, every channel's value to feed back is read before any line is written. The routed
/// values are scaled by the cross-feedback and added to each line's input.
///
/// See Julius O. Smith, *Physical Audio Signal Processing*, "Delay Lines" and "Feedback Comb
/// Filters".
///
/// # Memory and real-time use
///
/// Only [`new`](Self::new) and cloning allocate. Processing and changing settings never do.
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
    /// Creates a silent delay built to `layout`, running at `rate` frames per second.
    ///
    /// The delay starts with a time of 0 and no feedback. So call [`retarget`](Self::retarget) and
    /// [`jump_to_target`](Self::jump_to_target) before the first block.
    ///
    /// `steps` is how many frames a new feedback value takes to arrive. Each channel gets a buffer
    /// for the longest delay, so call this while setting up, not in an audio callback.
    ///
    /// See [`Delay`](Self#examples) for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.lines.len())
    }

    /// Returns the sample rate the delay was built for.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Returns `true` if every line holds only zeros.
    ///
    /// Silent input then gives exactly silent output, even while settings are still gliding. So you
    /// can skip processing: see [`advance`](Self::advance).
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.lines.iter().all(FeedbackLine::is_at_rest)
    }

    /// Silences the echoes.
    ///
    /// Settings stay, and their glides end at their targets. [`tail`](Self::tail) no longer counts
    /// earlier feedback settings and signals.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Delay, DelayLayout, DelayTime};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::DEFAULT).unwrap();
    /// let mut delay = Delay::<f32>::new(&layout, SampleRate::HZ_48000, Samples::new(16));
    /// delay.reset();
    /// assert!(delay.is_at_rest());
    /// ```
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
        self.taps.fill(F::ZERO);
        self.driving = false;
        self.fed = Fed::default();
        self.jump_to_target();
    }

    /// Moves on over `frames` frames of silent input without processing them, and silences the
    /// echoes.
    ///
    /// Use it when you skip silent input after the echoes have died away. The gliding settings end
    /// up where processing that much silence would have left them. Nothing from before sounds
    /// again, also with a longer time set afterwards. The lines are not written, so it takes the
    /// same short time for a line of any length.
    ///
    /// Do not use it while echoes are still sounding: they are lost.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Delay, DelayLayout, DelayTime};
    /// use tutti_units::{SampleRate, Samples, Seconds};
    ///
    /// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, longest).unwrap();
    /// let mut delay = Delay::<f32>::new(&layout, SampleRate::HZ_48000, Samples::new(16));
    /// assert!(delay.is_at_rest());
    /// delay.advance(Samples::new(100_000));
    /// assert!(delay.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        for time in &mut self.time {
            time.advance(frames);
        }
        self.feedback.advance(frames);
        self.cross.advance(frames);
        // What is older than the tail is still in the lines, and a longer time would read it.
        for line in &mut self.lines {
            line.forget();
        }
        self.taps.fill(F::ZERO);
        self.driving = false;
        self.fed = Fed::default();
    }

    /// Moves every setting to its target at once, with no glide.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so that the delay starts at its
    /// settings.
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

    /// Changes the settings. The delay glides to them as audio is processed.
    ///
    /// `tempo` is the current tempo, or `None` if it is not known yet. It is used only when
    /// `controls.sync` is [`Synced`](DelaySync::Synced).
    ///
    /// - While [`Free`](DelaySync::Free), times are in seconds. A time past the longest delay
    ///   counts as the longest, and a NaN or infinite one as 0.
    /// - While [`Synced`](DelaySync::Synced), each channel takes its note at `tempo`, up to the
    ///   longest delay. With no tempo the times keep their targets.
    ///
    /// The time glides at no more than [`DELAY_SLEW`], so switching between seconds and notes bends
    /// the pitch briefly and does not click. Setting the same target again does not restart a
    /// glide.
    ///
    /// Cross-feedback is ignored if the routing feeds no channel into another.
    ///
    /// # Examples
    ///
    /// A quarter note at 120 beats per minute is 500 ms, which is 500 frames at 1 kHz:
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
    /// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, longest).unwrap();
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
        let targets: [_; MAX_CHANNELS] = core::array::from_fn(|c| self.time[c].target());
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
        // A new move starts from here: passes may take this long until it ends.
        for (time, was) in self.time[..width].iter().zip(targets) {
            if time.target() != was {
                self.fed.since_longest = self.fed.since_longest.max(time.now().get());
            }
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

    /// Returns zero: the delay adds no processing latency.
    ///
    /// The echo is the effect, not a lag to compensate.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the delay keeps sounding after its input stops.
    ///
    /// This is its *tail*. `floor` is the level it must fall to, in decibels below the input's
    /// peak; -60 dB is usual. The answer may be longer than the real tail, never shorter.
    ///
    /// It holds for any input, and is always [`Tail::Finite`], at most [`DelayLayout::tail`]. To
    /// ask about settings before applying them, use [`tail_at`](Self::tail_at).
    ///
    /// # What it takes into account
    ///
    /// The figure uses the settings last given to [`retarget`](Self::retarget), taking the larger
    /// of where a gliding value is and where it is going.
    ///
    /// It also remembers the past. Until the delay is [at rest](Self::is_at_rest) or reset, a
    /// higher feedback used earlier still counts, and a delay time that has moved is still treated
    /// as moving.
    ///
    /// Where the delay has been longer than it is now, by an earlier setting or a signal, the
    /// figure is the smaller of two: every pass at the longest delay since the lines were silent;
    /// or the silent frames up to the last block that had sound, a signal or a moving delay, and
    /// then every pass at the delay as it is now. For a delay gliding in silence, those frames run
    /// to the end of the glide and the passes are at its target, so the answer holds still through
    /// the glide. It can fall once the lines come to rest in the middle of one. It has silent
    /// frames in it, counted from the last sound.
    ///
    /// Some settings make the figure much longer:
    ///
    /// - [`Synced`](DelaySync::Synced): counted as the longest delay, moving, because the tempo can
    ///   change it at any time.
    /// - Cubic or higher Lagrange reads with a combined feedback above `3 / (4w - 1)` (0.75 for
    ///   cubic; `w` is the [weight sum](crate::LagrangeOrder::weight_sum)): the line's limiter can
    ///   act. See [`echo_train_to_input_limited`].
    /// - Below that feedback, a moving delay time still counts for longer than a fixed one.
    /// - A [modulating signal](DelaySignals) that was not all zeros in the last block: the worst
    ///   case, with the longest delay and [`Feedback::MAX_STABLE`]. After the signals return to
    ///   zero, the highest feedback they reached counts as past feedback does.
    ///
    /// # Algorithm
    ///
    /// One pass keeps `g = feedback + cross_feedback` of the level, because a routing's rows sum to
    /// at most 1. It takes at most the longest channel's delay, plus a few frames for the read.
    ///
    /// The figure is the first echo and as many passes as it takes for all later echoes to add up
    /// to less than `floor`: see [`echo_train_to_input`](crate::echo_train_to_input).
    ///
    /// When the limiter can act, a pass keeps at most `p = min(w * g, (3 + g) / 4)`, and the echoes
    /// past `n` passes add to at most `w p^n / (1 - p)` of the input's peak.
    ///
    /// # Panics
    ///
    /// Can panic if the delay has more than 64 channels, as [`retarget`](Self::retarget) does.
    ///
    /// # Examples
    ///
    /// A 100-frame delay at feedback 0.5. The echoes after the 11th add up to less than -60 dB, so
    /// the tail is 12 passes of 100 frames and 2 for the read:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelayTime};
    /// use tutti_units::{Db, Feedback, SampleRate, Samples, Seconds, Tail};
    ///
    /// let rate = SampleRate::new(1_000.0).unwrap();
    /// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, longest).unwrap();
    /// let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
    /// let controls = DelayControls {
    ///     time: Seconds::new(0.1),
    ///     feedback: Feedback::new(0.5).unwrap(),
    ///     ..DelayControls::DEFAULT
    /// };
    /// delay.retarget(&controls, None);
    /// delay.jump_to_target();
    /// assert_eq!(delay.tail(Db::new(-60.0)), Tail::Finite(Samples::new(12 * 102)));
    /// ```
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

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the delay.
    ///
    /// The tempo is not needed: a [`Synced`](DelaySync::Synced) delay is counted as the longest
    /// one.
    ///
    /// # Panics
    ///
    /// Can panic if the delay has more than 64 channels, as [`retarget`](Self::retarget) does.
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
    /// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, longest).unwrap();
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
        // Silent lines carry nothing of what fed them.
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        let in_force = if sync == DelaySync::Synced {
            self.end
        } else {
            (0..self.lines.len())
                .flat_map(|c| [self.time[c].now().get(), time_to(c)])
                .max()
                .unwrap_or(ReadPosition::ZERO)
        };
        let gain = Feedback::clamped(feedback.get() + cross.get()).get();
        let gain = f64::max(gain, fed.gain);
        let moving = sync == DelaySync::Synced
            || fed.moved
            || (0..self.lines.len()).any(|c| self.time[c].now().get() != time_to(c));
        let taps = self.interpolation.taps();
        let train = |longest: ReadPosition| {
            let whole = longest.frames();
            let frames = if ReadPosition::from_samples(whole) < longest {
                whole.get() + 1
            } else {
                whole.get()
            };
            let trip = (frames + self.interpolation.spread()) as f64;
            echo_train_to_input_limited(trip, 2, taps, gain, moving, floor)
        };
        // Two figures that are long enough, and the shorter is taken: every pass as long as the
        // longest since the lines were silent, or the frames up to the last that could have had a
        // longer pass, and every pass from there on as the delay is now.
        let whole = train(in_force.max(fed.longest));
        // Where each delay goes, and where it is too for settings not yet given to the ramps,
        // whose move would start there.
        let coming = (0..self.lines.len())
            .flat_map(|c| {
                let (to, time) = (time_to(c), &self.time[c]);
                let from = (to != time.target().get()).then(|| time.now().get());
                [Some(to), from]
            })
            .flatten()
            .fold(fed.since_longest, ReadPosition::max);
        match (whole, train(coming)) {
            // Silent lines carry nothing, and a delay still on its way bears on what comes next.
            (Tail::Finite(whole), Tail::Finite(rest))
                if sync != DelaySync::Synced && !self.is_at_rest() =>
            {
                let after = Samples::new(fed.since.saturating_add(rest.get()));
                Tail::Finite(whole.min(after))
            }
            _ => whole,
        }
    }

    /// Processes one block: writes the echoes of the block's input to its output.
    ///
    /// Input channel `c` feeds output channel `c`, plus whatever the routing sends elsewhere. The
    /// output is overwritten, not mixed into.
    ///
    /// `signals` modulates the time and feedback frame by frame, and a value that is not finite
    /// counts as 0. See [`DelaySignals`] and the [ping-pong example](Delay#examples).
    ///
    /// # Errors
    ///
    /// Returns a [`BlockMismatch`] if the block's input or output does not have the delay's number
    /// of channels, or [`BlockMismatch::Frames`] if a signal is shorter than the block. Nothing is
    /// processed then.
    ///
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
        let from_longest = self.time[..w]
            .iter()
            .map(|time| time.now().get())
            .max()
            .unwrap_or(ReadPosition::ZERO);
        // The frames until the delays have arrived, from the start of the block.
        let glide = self.time[..w]
            .iter()
            .map(|time| time.frames_left().get())
            .max()
            .unwrap_or(0);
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
            // The ramps are straight lines here too. A signal or the tempo can take the delay
            // anywhere up to the longest the lines hold.
            let reached = if free && at_zero {
                self.time[..w]
                    .iter()
                    .map(|time| time.now().get())
                    .fold(from_longest, ReadPosition::max)
            } else {
                self.end
            };
            self.fed.longest = self.fed.longest.max(reached);
            // The frames after the last sound, on any channel: none of a block a signal drives.
            let heard = xs[..w]
                .iter()
                .filter_map(|x| x.iter().rposition(|&x| x != F::ZERO))
                .max();
            self.fed.silent = match heard {
                _ if !at_zero => 0,
                Some(last) => n - 1 - last,
                None => self.fed.silent.saturating_add(n),
            };
            let to = self.time[..w]
                .iter()
                .map(|time| time.target().get())
                .max()
                .unwrap_or(ReadPosition::ZERO);
            if heard.is_some() || !at_zero || !free || glide > 0 {
                // Where the silent count stands as the delays arrive: the same at every block of
                // a move made in silence, so the figure is too.
                self.fed.since = self.fed.silent.saturating_add(glide).saturating_sub(n);
                self.fed.since_longest = to;
            } else {
                self.fed.since_longest = self.fed.since_longest.max(to);
            }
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
    ///
    /// The lines' marks are looked at only while one still holds something from before a skip,
    /// which is chosen here, once for the block.
    #[inline(always)]
    fn run(
        &mut self,
        xs: &[&[F]],
        ys: &mut [&mut [F]],
        coupled: bool,
        gain: impl FnMut(usize) -> (F, F),
        delay_at: impl FnMut(usize, usize) -> ReadPosition,
    ) {
        // The plain loop only if every line is whole, and then every line has been asked:
        // `settle` puts the mark of a whole one where that loop leaves it.
        if self.lines.iter_mut().all(FeedbackLine::settle) {
            self.run_in::<false>(xs, ys, coupled, gain, delay_at);
        } else {
            self.run_in::<true>(xs, ys, coupled, gain, delay_at);
        }
    }

    /// [`run`](Self::run), with the lines' marks looked at and kept up only if `MARKED`.
    #[inline(always)]
    fn run_in<const MARKED: bool>(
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
                    *y = line.tick_in::<MARKED>(x, delay_at(c, i), fb);
                }
            }
            return;
        }
        // Cross-fed: every channel's feedback tap is read before any line is written, so the loop
        // is frame-outer.
        for i in 0..ys[0].len() {
            let (fb, cf) = gain(i);
            for (c, line) in self.lines.iter().enumerate() {
                self.taps[c] = line.loop_tap_in::<MARKED>(delay_at(c, i), fb + cf);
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
                line.push_in::<MARKED>(sum);
            }
            for (c, line) in self.lines.iter().enumerate() {
                ys[c][i] = line.read_in::<MARKED>(delay_at(c, i));
            }
        }
    }
}

impl<F: Float> StatefulProcessor for Delay<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.time.iter().any(Ramp::is_moving) || self.feedback.is_moving() || self.cross.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
