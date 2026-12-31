use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_delay_line::{
    DELAY_SLEW, FeedbackLine, InterpolationMode, echo_train_to_input_limited,
};
use tutti_dsp_interpolation::{Modulation, Position, Ramp, Steps};
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Db, Feedback, Hz, Latency, ReadPosition, Real, SampleRate, Samples, Tail};

use crate::{ModulatedDelayLayout, Sweep};

/// The frames an echo spreads over beyond its delay: the two taps of a linear read and the fourth
/// of a cubic one, taken for every mode so that a tail is never shorter than the true ring-out.
const SPREAD: usize = 3;

/// The frames the per-frame path computes at a time: the controls of a chunk are computed once, in
/// frame order, and each channel then takes them. A channel depends on no other, so the order over
/// channels and chunks changes no bit.
const CHUNK: usize = 64;

/// The shortest glide of a [`locate`](ModulatedDelay::locate), in seconds.
const GLIDE: f64 = 0.01;

/// The controls of one frame of the per-frame path.
#[derive(Clone, Copy)]
pub(crate) struct FrameControls<F> {
    pub(crate) centre: ReadPosition,
    /// In frames.
    pub(crate) depth: f64,
    pub(crate) feedback: F,
    /// The rate the LFOs take from this frame on, when it differs from the frame before.
    pub(crate) rate: Option<Hz>,
}

/// Per-frame changes to a [`ModulatedDelay`]'s settings while it processes a block.
///
/// Use them to move the delay from your own envelope or LFO. All four are required: a setting you
/// do not move takes frames of zeros, which change nothing.
///
/// Each value is applied on top of the setting after its glide, by the signal's *law*
/// ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds it), and is not smoothed itself. A
/// signal must be at least as long as the block. A value that is not finite counts as 0.
///
/// See [`ModulatedDelay`](ModulatedDelay#examples) for an example.
#[derive(Clone, Copy, Debug)]
pub struct ModulatedDelaySignals<'a, F> {
    /// Added to the [centre](Sweep::centre), in seconds; the result is kept inside the line.
    pub centre: Modulation<'a, F>,
    /// Added to the [depth](Sweep::depth), in seconds; a result under zero is zero.
    pub depth: Modulation<'a, F>,
    /// Added to the [rate](Sweep::rate), in hertz; an octave offset of 1 doubles it.
    ///
    /// The LFO stays under half a cycle a frame, either way.
    pub rate: Modulation<'a, F>,
    /// Added to the [feedback](Sweep::feedback); the result is kept from 0 to 0.99.
    pub feedback: Modulation<'a, F>,
}

/// What the frames run since the lines were last silent did: what the lines carry comes of it.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    /// The greatest feedback one ran.
    gain: f64,
    /// Whether the delay of one moved, or could have.
    moved: bool,
    /// The furthest back one could have read, in frames: a pass of the echoes took up to this
    /// long, also where the delay has since been made shorter.
    reach: f64,
    /// The silent input frames since the last that was not.
    silent: usize,
    /// The silent input frames from which every pass of the echoes takes up to `since_reach`
    /// frames, set by the last block that had sound or a signal, or moved the delay: where
    /// `silent` stands when that move ends, which may be still to come.
    since: usize,
    since_reach: f64,
}

// **A moving delay is a pitch change.** The delay the LFO sweeps is the effect, but a
// [`centre`](Sweep::centre) or a [`depth`](Sweep::depth) that [`retarget`](Self::retarget) moves is
// not, so it moves at no more than [`DELAY_SLEW`] frames of delay per frame, which bounds the
// pitch it bends by. The [`rate`](Sweep::rate) keeps its phase and is not ramped, and the
// [`feedback`](Sweep::feedback) is ramped over the `steps` the effect was built with. The LFO is
// the closed form of a sine at each frame, so any cut of the stream into blocks renders the same
// bits.
//
// **[`ModulatedDelaySignals`]** move the four controls at every frame: each offset is added to the
// control's ramped value, and the LFOs' phase at a frame is the sum of the steps of the frames
// before it.
//
// **The loop cannot grow,** whatever the sweep and the [signals](ModulatedDelaySignals) do, at
// every feedback the effect takes: each line is a [`FeedbackLine`], which limits what it feeds
// back to the window's peak times `min(w, (3 + g) / (4 g))`, `g` the feedback and `w` the read's
// weight sum. A [`Linear`](InterpolationMode::Linear) or [`Nearest`](InterpolationMode::Nearest)
// read is never limited, nor a cubic read at a feedback of 0.75 or less; above it a loud high tone
// or noise is trimmed a little where a sweep brings a crest up over every stored sample near it.
//
// **The loop** is [`FeedbackLine::tick`]: the feedback tap is read one frame nearer than the delay
// before the push and the output at the delay after it, so the loop's period is the delay. A delay
// of less than a frame reads between the newest frame and the one before; a delay past the line
// (the longest the effect was built with) reads the line's length.
/// A delay line per channel whose delay swings with an LFO: the machine behind chorus and flanger.
///
/// Which effect it is depends on the [`Sweep`] you give it. The output is the delayed (wet) signal
/// only; add the original yourself. Channel `c` of the input feeds channel `c` of the output.
///
/// # Examples
///
/// A vibrato of 50 cents at 5 Hz around a 2 ms delay. Fed a ramp `x[n] = n`, the output shows the
/// delay itself:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_time_varying_delay::{
///     ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
/// };
/// use tutti_units::{Cents, Hz, SampleRate, Samples, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let sweep = Sweep::vibrato(Seconds::new(0.002), Cents::new(50.0), Hz::new(5.0)).unwrap();
/// let layout = ModulatedDelayLayout::new(
///     ChannelCount::MONO,
///     rate,
///     DelayTime::new(Seconds::new(0.02)).unwrap(),
///     Samples::new(240),
/// );
/// let mut vibrato = ModulatedDelay::<f64>::new(&layout, &sweep);
/// // One period of the 5 Hz sweep.
/// let input: Vec<f64> = (0..9_600).map(|n| n as f64).collect();
/// let mut output = vec![0.0f64; 9_600];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// let zeros = vec![0.0f64; 9_600];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = ModulatedDelaySignals { centre: still, depth: still, rate: still, feedback: still };
/// vibrato.process(signals, &mut block).unwrap();
/// // Past the first 200 frames the line is full.
/// let delays: Vec<f64> = (200..9_600).map(|n| n as f64 - output[n]).collect();
/// let (least, most) = delays
///     .iter()
///     .fold((f64::MAX, f64::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
/// // 96 frames (2 ms), swinging by the depth either way, about 44.7 frames.
/// let depth = (2f64.powf(50.0 / 1200.0) - 1.0) / (core::f64::consts::TAU * 5.0) * 48_000.0;
/// assert!((least - (96.0 - depth)).abs() < 0.1 && (most - (96.0 + depth)).abs() < 0.1);
/// ```
///
/// # Changing settings while it plays
///
/// The LFO's own swing is the effect. A new centre or depth from [`retarget`](Self::retarget) is
/// not, so it moves slowly, at most [`DELAY_SLEW`] frames per frame, to limit the pitch bend.
///
/// The rate keeps the LFO's position and takes effect at once. Feedback glides over the layout's
/// `steps`.
///
/// The output does not depend on how you split the stream into blocks.
///
/// # Channels
///
/// Each channel's LFO is the layout's `spread` of a cycle ahead of the one before.
///
/// # Stability
///
/// The echoes cannot grow without limit, whatever the sweep and the signals do, at any feedback the
/// effect takes. Each line limits what it feeds back, as [`FeedbackLine`] describes.
///
/// That never changes the sound with linear or nearest reads, or with cubic reads at a feedback of
/// 0.75 or less.
///
/// # Details
///
/// A delay of less than a frame reads between the newest frame and the one before. A delay past the
/// line reads the line's end. The effect has no latency: do not compensate for its delay.
///
/// A NaN or an infinity resets its channel's line after the block that has it; the LFO runs on.
/// Only [`new`](Self::new) allocates.
#[derive(Clone, Debug)]
pub struct ModulatedDelay<F> {
    sample_rate: SampleRate,
    mode: InterpolationMode,
    lines: Box<[FeedbackLine<F>]>,
    lfos: Box<[Lfo]>,
    /// What is added to each channel's wave after a `locate`: it falls in a line to 0.
    glides: Box<[Ramp<f64>]>,
    /// The shortest glide, in frames.
    glide_frames: Samples,
    /// The depth of the last frame run, in frames.
    last_depth: f64,
    /// The cycles each channel's LFO is ahead of the one before it.
    spread: f64,
    /// The rate of the controls, which the LFOs run at between the frames that move it by an
    /// offset.
    rate: Hz,
    /// Whether the last call that ran a frame had an offset that was not zero.
    driving: bool,
    fed: Fed,
    /// The delay the LFO sweeps around.
    centre: Ramp<Position>,
    /// How far the delay moves either side of the centre, in frames.
    depth: Ramp<f64>,
    feedback: Ramp<F>,
    /// The longest delay a line holds.
    capacity: ReadPosition,
}

impl<F: Float> ModulatedDelay<F> {
    /// Creates a silent effect built to `layout`, starting on `sweep` with no glide.
    ///
    /// It allocates, so call it while setting up.
    ///
    /// See [`ModulatedDelay`](Self#examples) for an example.
    #[must_use]
    pub fn new(layout: &ModulatedDelayLayout, sweep: &Sweep) -> Self {
        let sample_rate = layout.sample_rate();
        let width = layout.width();
        let line = FeedbackLine::new(layout.longest().frames(sample_rate), layout.interpolation());
        let capacity = ReadPosition::from_samples(line.capacity());
        let rate = in_domain(
            Hz::finite(sweep.rate.get()).unwrap_or(Hz::ZERO),
            sample_rate,
        );
        let lfo = Lfo::new(LfoWave::Sine, rate, sample_rate);
        let mut this = Self {
            sample_rate,
            mode: layout.interpolation(),
            lfos: (0..width.count()).map(|_| lfo).collect(),
            glides: (0..width.count()).map(|_| Ramp::new(0.0)).collect(),
            glide_frames: Samples::new(
                layout
                    .steps()
                    .get()
                    .max(<f64 as Real>::round(GLIDE * sample_rate.get()) as usize),
            ),
            last_depth: 0.0,
            spread: layout.spread().get(),
            lines: (0..width.count()).map(|_| line.clone()).collect(),
            rate,
            driving: false,
            fed: Fed::default(),
            centre: Ramp::new(Position::new(ReadPosition::ZERO)),
            depth: Ramp::new(0.0),
            feedback: Ramp::new(F::ZERO).with_steps(layout.steps()),
            capacity,
        };
        this.locate(0.0);
        this.retarget(sweep);
        this.jump_to_target();
        this
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.lines.len())
    }

    /// Returns the longest delay a line holds, in frames.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.capacity.frames()
    }

    // The centre and the depth are clamped into the line and move at no more than [`DELAY_SLEW`]
    // frames of delay per frame from where they are (a value that is not finite is not taken); the
    // rate keeps the LFOs' phases; the feedback is ramped over the effect's `steps`. Setting a target
    // that is already set leaves the ramp as it is, so a sweep sent every block does not stretch it.
    /// Sets new settings, which the effect glides to.
    ///
    /// A centre or depth that is not finite is ignored, and they move at most [`DELAY_SLEW`] frames
    /// per frame. Sending the same settings again changes nothing.
    ///
    /// # Examples
    ///
    /// Switching from a chorus to a flanger:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_delay_line::DelayTime;
    /// # use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// # use tutti_units::{SampleRate, Samples, Seconds};
    /// # let layout = ModulatedDelayLayout::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     DelayTime::new(Seconds::new(0.05)).unwrap(),
    /// #     Samples::new(240),
    /// # );
    /// let mut delay = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);
    /// delay.retarget(&Sweep::FLANGER);
    /// delay.jump_to_target(); // or let it glide there
    /// ```
    pub fn retarget(&mut self, sweep: &Sweep) {
        let was = (self.centre.target(), self.depth.target());
        if let Some(to) = self.centre_to(sweep) {
            self.centre
                .retarget_by(Position::new(to), Steps::Rate(DELAY_SLEW));
        }
        if let Some(frames) = self.depth_to(sweep) {
            self.depth.retarget_by(frames, Steps::Rate(DELAY_SLEW));
        }
        // A new move starts from here: passes may take this long until it ends.
        if (self.centre.target(), self.depth.target()) != was {
            let now = self.centre.now().get().span().get() + self.depth.now();
            self.fed.since_reach = self.fed.since_reach.max(now);
        }
        if sweep.rate.get().is_finite() {
            self.rate = in_domain(sweep.rate, self.sample_rate);
            for lfo in &mut self.lfos {
                lfo.retarget(sweep.rate, self.sample_rate);
            }
        }
        self.feedback.retarget(F::from_unit(sweep.feedback));
    }

    /// The centre `sweep` aims at, clamped into the line, or `None` for one that is not finite.
    fn centre_to(&self, sweep: &Sweep) -> Option<ReadPosition> {
        sweep
            .centre
            .get()
            .is_finite()
            .then(|| ReadPosition::from_seconds(sweep.centre, self.sample_rate).min(self.capacity))
    }

    /// The depth `sweep` aims at, in frames clamped into the line, or `None` for one that is not
    /// finite.
    fn depth_to(&self, sweep: &Sweep) -> Option<f64> {
        sweep.depth.get().is_finite().then(|| {
            (sweep.depth.get() * self.sample_rate.get()).clamp(0.0, self.capacity.span().get())
        })
    }

    /// Makes the settings take effect at once, and ends a [`locate`](Self::locate) glide.
    pub fn jump_to_target(&mut self) {
        self.centre.jump_to_target();
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
        for glide in &mut self.glides {
            glide.jump_to_target();
        }
        self.last_depth = self.depth.target();
    }

    /// Returns `true` if silent input would give exactly silent output from now on.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.lines.iter().all(FeedbackLine::is_at_rest)
    }

    /// Silences the lines. Settings are kept and their glides end. The LFO's position is kept.
    pub fn reset(&mut self) {
        self.silence();
        self.jump_to_target();
    }

    /// Empties what was heard, and leaves the settings on their way.
    fn silence(&mut self) {
        for line in &mut self.lines {
            line.forget();
        }
        self.driving = false;
        self.fed = Fed::default();
    }

    // **The delay does not jump.** The wave that sweeps it glides to the new position, kept as
    // an offset `o` from the new wave that falls in a line to 0 over `n` frames. `n` is the
    // longest of the layout's `steps`, 10 ms, and `|o| D / DELAY_SLEW`, with `|o| <= 2` and `D`
    // the depth in frames (the greatest of the ramp's, its target and the last frame's). After
    // `n` frames the delay is that of the new position, exactly.
    // [`jump_to_target`](Self::jump_to_target) goes there at once.
    //
    // **The bound on a frame's step**, to rounding: from one frame to the next the delay moves at
    // most `s + DELAY_SLEW` frames, `s` the step of its own motion (the centre's step, the depth
    // in frames times the wave's, and the depth's step). Proof: the delay is the centre plus the
    // depth times `u + o` clamped to `-1..=1`; a clamp moves no two values apart, and `o` falls
    // by `|o| / n <= DELAY_SLEW / D` a frame, the frame of the locate included. So with a linear
    // read and no feedback the read passes over the line as a moving centre does, a pitch bend,
    // and a sample steps at most `1 + s + DELAY_SLEW` times the input's largest step: the line
    // read linearly is a broken line no steeper than that step, and the read moves along it by at
    // most `1 + s + DELAY_SLEW` frames. A depth deepened after the locate, past `D`, by a
    // [retarget](Self::retarget) or by [offsets](ModulatedDelaySignals), raises `DELAY_SLEW` in
    // this bound in proportion.
    /// Moves the LFO to `cycles` cycles since the start, to line the sweep up with a place in a
    /// song.
    ///
    /// The delay does not jump: the sweep glides to the new place. Call it when the song jumps. A
    /// `cycles` that is not finite is ignored.
    ///
    /// The glide takes the longest of the layout's `steps`, 10 ms, and the time the delay needs at
    /// [`DELAY_SLEW`]. [`jump_to_target`](Self::jump_to_target) goes there at once.
    ///
    /// While gliding, the delay moves at most [`DELAY_SLEW`] frames a frame faster than it would by
    /// itself. A depth made deeper meanwhile raises that in proportion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_delay_line::DelayTime;
    /// # use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// # use tutti_units::{SampleRate, Samples, Seconds};
    /// # let layout = ModulatedDelayLayout::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     DelayTime::new(Seconds::new(0.05)).unwrap(),
    /// #     Samples::new(240),
    /// # );
    /// let mut delay = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);
    /// // The song is at beat 8, with one LFO cycle every 4 beats.
    /// delay.locate(2.0);
    /// ```
    pub fn locate(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        let depth = self
            .depth
            .now()
            .max(self.depth.target())
            .max(self.last_depth);
        for (c, (lfo, glide)) in self.lfos.iter_mut().zip(&mut self.glides).enumerate() {
            let was = glided(lfo.value().get(), glide.now());
            lfo.locate(cycles + c as f64 * self.spread);
            let offset = was - lfo.value().get();
            let frames = <f64 as Real>::ceil(offset.abs() * depth / DELAY_SLEW) as usize;
            *glide = Ramp::new(offset);
            glide.retarget_in(0.0, Samples::new(frames.max(self.glide_frames.get())));
        }
    }

    /// Sets the LFO to `cycles` cycles since the start, with no glide of its own.
    ///
    /// Call it every frame or block to keep the sweep on a song's position. After a jump of the
    /// song, call [`locate`](Self::locate) once first. A position that does not match the LFO's
    /// makes a step.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_delay_line::DelayTime;
    /// # use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// # use tutti_units::{SampleRate, Samples, Seconds};
    /// # let layout = ModulatedDelayLayout::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     DelayTime::new(Seconds::new(0.05)).unwrap(),
    /// #     Samples::new(240),
    /// # );
    /// let mut delay = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);
    /// delay.follow(0.5); // half way through the first cycle
    /// ```
    pub fn follow(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        for (c, lfo) in self.lfos.iter_mut().enumerate() {
            lfo.locate(cycles + c as f64 * self.spread);
        }
    }

    /// Moves the effect on by `frames` frames of silence without processing audio, in constant
    /// time.
    ///
    /// It silences the lines. Use it to skip silent input when the effect has nothing ringing; then
    /// the result is exactly that of processing the silence.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_delay_line::DelayTime;
    /// # use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// # use tutti_units::{SampleRate, Samples, Seconds};
    /// # let layout = ModulatedDelayLayout::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     DelayTime::new(Seconds::new(0.05)).unwrap(),
    /// #     Samples::new(240),
    /// # );
    /// let mut delay = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);
    /// delay.advance(Samples::new(48_000));
    /// assert!(delay.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        for lfo in &mut self.lfos {
            lfo.advance(frames);
        }
        self.centre.advance(frames);
        self.depth.advance(frames);
        self.feedback.advance(frames);
        for glide in &mut self.glides {
            glide.advance(frames);
        }
        self.last_depth = self.depth.now();
        self.silence();
    }

    /// Returns zero: the delay is the effect, not processing delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    // Returns how long the effect rings after its input stops, until it is `floor` below the peak of
    // its input, whatever the input (`tutti-dsp-lti`'s `TAIL_FLOOR`, -60 dB, is the usual figure; -120 dB
    // the nodes' idle floor), for the sweep it is aimed at. The result may be longer than the true
    // ring-out but never shorter.
    //
    // The figure is the first echo and the trips of the feedback to the floor, each as long as the
    // longest delay the sweep reaches (the larger end of the centre and of the depth over the ramps
    // where they are and where they go, clamped to the line) and the frames a read spreads an echo
    // over. An input of one sign adds every echo, so a trip does not keep `feedback` of the level but
    // the echoes past it sum to `feedback^n / (1 - feedback)`, which is what the trips count
    // ([`echo_train_to_input_limited`]).
    //
    // An output frame `n` reads the input at `n - delay(n)` and no later, so a moving delay never
    // stretches an echo past the longest delay, whatever its slope. A read with negative weights
    // (cubic, or Lagrange of order 2 or more) may answer more than the frames it reads, up to the
    // sum `w` of its weights' magnitudes (5/4 for a cubic read), so past a feedback `g` of `3 / (4
    // w - 1)` (0.75 for a cubic read) the figure is [`echo_train_to_input_limited`]'s: a trip keeps
    // at most `(3 + g) / 4` and reads as far back as the limit's window, 1288 frames past the
    // delay. Up to it, a sweep that stays on its centre (no depth, no centre moving) is a delay at
    // rest, whose reads are bounded through their response, and one that moves is bounded through
    // the sum of its weights.
    //
    // **With [offsets](ModulatedDelaySignals).** While the last call that ran a frame had an offset
    // that was not zero, what the next frames are moved by is not known, and the figure is the worst
    // any offsets reach, [`tail_ceiling`](Self::tail_ceiling) at [`Feedback::MAX_STABLE`]. It holds
    // because a trip keeps at most `p = min(w g, (3 + g) / 4)` of the peak it reads, whatever the
    // delay does; every delay is clamped to the line, so a trip takes at most the line and the
    // window of the limit; and every feedback is clamped to `g = 0.99`, so the echoes of more than
    // `n` trips sum to at most `w p^n / (1 - p)` of the input's peak. It is long: at -120 dB, about
    // 1800 times the line for a linear read, and about 8000 times the line and the window for a
    // cubic one.
    //
    // **What the lines already carry** was fed round by the frames that ran. Until they are silent
    // ([`reset`](Self::reset), [`advance`](Self::advance) or [at rest](Self::is_at_rest)), the
    // trips are counted at the greatest feedback a frame has run, offsets included, if it is the
    // larger, so a lower feedback shortens the figure only then; and once a sweep has moved, as for
    // a delay that moves. So once a call's offsets are all zero the figure is for the sweep again,
    // counted from the first frame of zero offsets and no input: the echoes still to come make `n`
    // trips or more, each no longer than the sweep's longest delay, so the bound of the moving read
    // holds at that feedback. The same argument holds from any later frame: the longest delay
    // since that frame bounds every trip after it, and the frames up to it are added. The frame
    // taken is the end of the last block that had sound or an offset, or, where the delay is moving,
    // the frame at which it arrives.
    /// Returns how long the effect rings after its input stops, until it is `floor` below the
    /// input's peak.
    ///
    /// It holds for any input, and may be longer than the truth, never shorter. It counts the
    /// longest delay the sweep reaches and the echoes the feedback makes.
    ///
    /// While the last call that ran a frame had a [signal](ModulatedDelaySignals) other than zero,
    /// the worst case is given, [`tail_ceiling`](Self::tail_ceiling) at full feedback. It is long,
    /// thousands of times the line.
    ///
    /// Until the lines are silent, an earlier higher feedback counts too. Where the delay has been
    /// longer than it is now, the figure is the smaller of two: every echo at the longest delay
    /// since the lines were silent; or the silent frames up to the last block that had sound, a
    /// signal or a moving delay, and then every echo at the delay as it is now. For a delay gliding
    /// in silence, those frames run to the end of the glide and the echoes are at its target, so
    /// the answer mostly holds still through the glide. Where the centre and the depth move in
    /// opposite directions it can rise in the first silent block and fall later, and it can fall
    /// once the lines come to rest in the middle of a glide. It has silent frames in it, counted
    /// from the last sound.
    ///
    /// # Examples
    ///
    /// With no feedback, a 5 ms line (240 frames) rings for the line and three frames at most:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::DelayTime;
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// use tutti_units::{Feedback, Hz, SampleRate, Samples, Seconds};
    ///
    /// let layout = ModulatedDelayLayout::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     DelayTime::new(Seconds::new(0.005)).unwrap(),
    ///     Samples::new(240),
    /// );
    /// let sweep = Sweep {
    ///     centre: Seconds::new(0.002),
    ///     depth: Seconds::new(0.0019),
    ///     rate: Hz::new(0.4),
    ///     feedback: Feedback::NEUTRAL,
    /// };
    /// let delay = ModulatedDelay::<f32>::new(&layout, &sweep);
    /// assert!(delay.tail(TAIL_FLOOR).samples().unwrap() <= Samples::new(243));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.driving {
            return self.tail_ceiling(Feedback::MAX_STABLE, floor);
        }
        self.ring(
            self.centre.target().get(),
            self.depth.target(),
            self.feedback.target().into(),
            floor,
        )
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `sweep`.
    ///
    /// It changes nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::DelayTime;
    /// use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{SampleRate, Samples, Seconds};
    ///
    /// let layout = ModulatedDelayLayout::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     DelayTime::new(Seconds::new(0.05)).unwrap(),
    ///     Samples::new(240),
    /// );
    /// let mut delay = ModulatedDelay::<f32>::new(&layout, &Sweep::DEFAULT);
    /// let asked = delay.tail_at(&Sweep::CHORUS, TAIL_FLOOR);
    /// delay.retarget(&Sweep::CHORUS);
    /// assert_eq!(delay.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, sweep: &Sweep, floor: Db) -> Tail {
        if self.driving {
            return self.tail_ceiling(Feedback::MAX_STABLE, floor);
        }
        self.ring(
            self.centre_to(sweep).unwrap_or(self.centre.target().get()),
            self.depth_to(sweep).unwrap_or(self.depth.target()),
            F::from_unit(sweep.feedback).into(),
            floor,
        )
    }

    /// The tail with the centre, the depth (in frames) and the feedback going to the given values:
    /// the larger of where each ramp is and where it goes. The delay is at rest when it has no
    /// depth and its centre is where it is going.
    fn ring(&self, centre_to: ReadPosition, depth_to: f64, feedback_to: f64, floor: Db) -> Tail {
        let larger = |a: f64, b: f64| a.max(b);
        let centre = larger(self.centre.now().get().span().get(), centre_to.span().get());
        let depth = larger(self.depth.now(), depth_to);
        let gain = larger(self.feedback.now().into(), feedback_to);
        // Silent lines carry nothing of what fed them.
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        let gain = larger(gain, fed.gain);
        let longest = self.capacity.span().get();
        // What a moving delay fed into the lines was not fed by a delay at rest.
        let moving = fed.moved || depth > 0.0 || self.centre.now().get() != centre_to;
        let train = |reach: f64| {
            let reach = reach.min(longest);
            echo_train_to_input_limited(reach, SPREAD, self.mode.taps(), gain, moving, floor)
        };
        // Two figures that are long enough, and the shorter is taken: every pass as long as the
        // longest since the lines were silent, or the frames up to the last that could have had a
        // longer pass, and every pass from there on as the delay is now.
        let whole = train(larger(centre + depth, fed.reach));
        // Where the delay goes, and where it is too for settings not yet given to the ramps,
        // whose move would start there.
        let mut coming = larger(centre_to.span().get() + depth_to, fed.since_reach);
        if centre_to != self.centre.target().get() || depth_to != self.depth.target() {
            coming = larger(
                coming,
                self.centre.now().get().span().get() + self.depth.now(),
            );
        }
        match (whole, train(coming)) {
            // Silent lines carry nothing, and a delay still on its way bears on what comes next.
            (Tail::Finite(whole), Tail::Finite(rest)) if !self.is_at_rest() => {
                let after = Samples::new(fed.since.saturating_add(rest.get()));
                Tail::Finite(whole.min(after))
            }
            _ => whole,
        }
    }

    // The centre and the depth are at the line (no sweep reaches further, the delay is clamped to it)
    // and the feedback is `feedback_max`, so the figure is `(1 + trips)(capacity + 3)`, `trips` the feedback's
    // to `floor` as [`tail`](Self::tail) counts them: with no feedback, the line and three frames. The
    // sweep is taken to move, and a read with negative weights past the feedback where its limit can
    // act counts 1288 frames more a trip. A caller narrows it per block with [`tail`](Self::tail) as
    // the controls move.
    /// Returns the longest [`tail`](Self::tail) any sweep can have, with feedback at most
    /// `feedback_max`.
    ///
    /// Use it to report a worst case before the settings are known.
    ///
    /// # Examples
    ///
    /// With no feedback, the longest is the line (240 frames) and three more:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::DelayTime;
    /// use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Feedback, SampleRate, Samples, Seconds, Tail};
    ///
    /// let layout = ModulatedDelayLayout::new(
    ///     ChannelCount::STEREO,
    ///     SampleRate::HZ_48000,
    ///     DelayTime::new(Seconds::new(0.005)).unwrap(),
    ///     Samples::new(240),
    /// );
    /// let delay = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);
    /// assert_eq!(delay.tail_ceiling(Feedback::NEUTRAL, TAIL_FLOOR), Tail::Finite(Samples::new(243)));
    /// ```
    #[must_use]
    pub fn tail_ceiling(&self, feedback_max: Feedback, floor: Db) -> Tail {
        echo_train_to_input_limited(
            self.capacity.span().get(),
            SPREAD,
            self.mode.taps(),
            feedback_max.into(),
            true,
            floor,
        )
    }

    /// Processes a block: channel `c` of the input into channel `c` of the output, delayed.
    ///
    /// `signals` move the settings frame by frame; zeros leave them alone. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not the effect's width, or
    /// [`BlockMismatch::Frames`] if a signal is shorter than the block. Nothing is processed then.
    ///
    /// See [`ModulatedDelay`](Self#examples) for an example.
    pub fn process(
        &mut self,
        signals: ModulatedDelaySignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        signals.centre.check(frames)?;
        signals.depth.check(frames)?;
        signals.rate.check(frames)?;
        signals.feedback.check(frames)?;
        // Offsets of zero move nothing by any law, so the loop that reads no signal gives the same
        // bits, and where the stream is cut changes nothing.
        let driving = !(signals.centre.is_zero(frames)
            && signals.depth.is_zero(frames)
            && signals.rate.is_zero(frames)
            && signals.feedback.is_zero(frames));
        self.run_block(
            block,
            driving.then_some(
                |this: &mut Self, input: &Planes<'_, F>, output: &mut PlanesMut<'_, F>| {
                    this.run_driven(&signals, frames, input, output);
                },
            ),
        );
        Ok(())
    }

    /// The block at the controls alone.
    fn run_controls(
        &mut self,
        frames: Samples,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
    ) {
        let centre = self.centre.block(frames);
        let depth = self.depth.block(frames);
        let feedback = self.feedback.block(frames);
        let channels = self.lines.iter_mut().zip(&mut self.lfos);
        for (c, ((line, lfo), glide)) in channels.zip(&mut self.glides).enumerate() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let glide = glide.block(frames);
            for (i, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                let excursion = depth.value_at(i) * glided(lfo.value().get(), glide.value_at(i));
                lfo.advance(Samples::new(1));
                let delay = centre.value_at(i).get().saturating_add_frames(excursion);
                *y = line.tick(x, delay, feedback.value_at(i));
            }
        }
        if let Some(last) = frames.get().checked_sub(1) {
            self.last_depth = depth.value_at(last);
        }
    }

    /// The block with each frame's controls moved by its offsets.
    fn run_driven(
        &mut self,
        signals: &ModulatedDelaySignals<'_, F>,
        frames: Samples,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
    ) {
        let sample_rate = self.sample_rate;
        let hz = sample_rate.get();
        let capacity = self.capacity;
        let longest = capacity.span().get();
        let base = self.rate.get();
        // The LFOs step at the control's rate on entry: the offset 0.
        let mut last_rate = 0.0f64.to_bits();
        self.run_frames(frames, input, output, |i, at, depth, feedback| {
            let seconds = depth / hz;
            let moved = signals.depth.apply(seconds, i);
            let depth = (depth + (moved - seconds) * hz).clamp(0.0, longest);
            let gain = Feedback::clamped(signals.feedback.apply(feedback.into(), i));
            let offset = signals.rate.offset(i).to_bits();
            let rate = (offset != last_rate).then(|| {
                // The LFO keeps the step under half a cycle a frame, which is the clamp.
                Hz::new(signals.rate.apply(base, i))
            });
            last_rate = offset;
            FrameControls {
                centre: moved_centre(&signals.centre, at, i, sample_rate, capacity),
                depth,
                feedback: F::from_unit(gain),
                rate,
            }
        });
    }

    /// The block at the controls `controls(i, centre, depth, feedback)` answers for frame `i` from
    /// the ramped values of that frame: the depth in frames, both delays inside the line.
    /// `controls` is called once for each frame, in frame order.
    pub(crate) fn run_frames(
        &mut self,
        frames: Samples,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
        mut controls: impl FnMut(usize, ReadPosition, f64, F) -> FrameControls<F>,
    ) {
        let n = frames.get();
        let centre = self.centre.block(frames);
        let depth = self.depth.block(frames);
        let feedback = self.feedback.block(frames);
        let sample_rate = self.sample_rate;
        let mut greatest = self.fed.gain;
        let mut chunk = [FrameControls {
            centre: ReadPosition::ZERO,
            depth: 0.0,
            feedback: F::ZERO,
            rate: None,
        }; CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let chunk = &mut chunk[..CHUNK.min(n - start)];
            for (i, frame) in (start..).zip(chunk.iter_mut()) {
                *frame = controls(
                    i,
                    centre.value_at(i).get(),
                    depth.value_at(i),
                    feedback.value_at(i),
                );
                greatest = greatest.max(Feedback::clamped(frame.feedback.into()).get());
            }
            let channels = self.lines.iter_mut().zip(&mut self.lfos);
            for (c, ((line, lfo), glide)) in channels.zip(&self.glides).enumerate() {
                // The glide moves on once the block is run: read it ahead on a copy.
                let glide = glide.clone().block(frames);
                let x = &input.plane(c)[start..start + chunk.len()];
                let y = &mut output.plane_mut(c)[start..start + chunk.len()];
                for (i, ((y, &x), frame)) in y.iter_mut().zip(x).zip(chunk.iter()).enumerate() {
                    if let Some(rate) = frame.rate {
                        lfo.retarget(rate, sample_rate);
                    }
                    let glide = glide.value_at(start + i);
                    let excursion = frame.depth * glided(lfo.value().get(), glide);
                    lfo.advance(Samples::new(1));
                    let delay = frame.centre.saturating_add_frames(excursion);
                    *y = line.tick(x, delay, frame.feedback);
                }
            }
        }
        // Back to the control's step: `advance` and the loop with no signal run at it.
        for lfo in &mut self.lfos {
            lfo.retarget(self.rate, sample_rate);
        }
        for glide in &mut self.glides {
            glide.advance(frames);
        }
        if let Some(last) = n.checked_sub(1) {
            self.last_depth = chunk[last % CHUNK].depth;
        }
        self.fed.gain = greatest;
    }

    /// Runs a block of the effect's width and of `frames` frames, at least one: `driven` for a call
    /// whose offsets are not all zero, the loop at the controls alone for one with none.
    pub(crate) fn run_block(
        &mut self,
        block: &mut Block<'_, F>,
        driven: Option<impl FnOnce(&mut Self, &Planes<'_, F>, &mut PlanesMut<'_, F>)>,
    ) {
        let frames = block.frames();
        if frames == Samples::ZERO {
            return;
        }
        // Lines at rest carry nothing of an earlier call.
        if self.is_at_rest() {
            self.fed = Fed::default();
        }
        let feedback: f64 = self.feedback.now().into();
        let (centre, depth) = (self.centre.now().get(), self.depth.now());
        // The frames until the delay has arrived, from the start of the block.
        let glide = self
            .centre
            .frames_left()
            .get()
            .max(self.depth.frames_left().get());
        let (input, mut output) = block.split();
        self.driving = driven.is_some();
        // The frames to the last sound of the block, on any channel.
        let heard = (0..self.lines.len())
            .filter_map(|c| input.plane(c).iter().rposition(|&x| x != F::ZERO))
            .max();
        match driven {
            Some(driven) => driven(self, &input, &mut output),
            None => self.run_controls(frames, &input, &mut output),
        }
        // The ramps are straight lines, so no frame's control is past both ends.
        self.fed.gain = self.fed.gain.max(feedback).max(self.feedback.now().into());
        self.fed.moved |= self.driving
            || depth > 0.0
            || self.depth.now() > 0.0
            || centre != self.centre.now().get();
        // A signal can take the delay anywhere in the lines.
        let reached = if self.driving {
            self.capacity.span().get()
        } else {
            let now = self.centre.now().get();
            centre.max(now).span().get() + depth.max(self.depth.now())
        };
        self.fed.reach = self.fed.reach.max(reached);
        let n = frames.get();
        // None of a block a signal drives is silent.
        self.fed.silent = match heard {
            _ if self.driving => 0,
            Some(last) => n - 1 - last,
            None => self.fed.silent.saturating_add(n),
        };
        let to_reach = self.centre.target().get().span().get() + self.depth.target();
        if heard.is_some() || self.driving || glide > 0 {
            // Where the silent count stands as the delay arrives: the same at every block of a
            // move made in silence, so the figure is too.
            self.fed.since = self.fed.silent.saturating_add(glide).saturating_sub(n);
            self.fed.since_reach = to_reach;
        } else {
            self.fed.since_reach = self.fed.since_reach.max(to_reach);
        }
        for line in &mut self.lines {
            if !line.is_finite() {
                line.reset();
            }
        }
    }

    /// Whether the last call that ran a frame had an offset that was not zero.
    pub(crate) fn is_driving(&self) -> bool {
        self.driving
    }

    /// The depth the ramp goes to, in frames.
    pub(crate) fn depth_target(&self) -> f64 {
        self.depth.target()
    }

    /// The sample rate the effect was built for.
    pub(crate) fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }
}

/// The ramped centre `at` moved by the offset of frame `i` and clamped into a line of `capacity`.
/// The law runs in seconds and the move is added in frames, so an offset of 0 is `at` itself, not
/// rounded through seconds.
#[inline]
pub(crate) fn moved_centre<F: Float>(
    signal: &Modulation<'_, F>,
    at: ReadPosition,
    i: usize,
    sample_rate: SampleRate,
    capacity: ReadPosition,
) -> ReadPosition {
    let hz = sample_rate.get();
    let seconds = at.span().get() / hz;
    let moved = signal.apply(seconds, i);
    at.saturating_add_frames((moved - seconds) * hz)
        .min(capacity)
}

/// The wave `u` moved by the `glide` of the frame, in `-1..=1`.
#[inline]
pub(crate) fn glided(u: f64, glide: f64) -> f64 {
    (u + glide).clamp(-1.0, 1.0)
}

/// `rate` in the LFO's domain: at most half the sample rate either way.
fn in_domain(rate: Hz, sample_rate: SampleRate) -> Hz {
    let most = sample_rate.get() / 2.0;
    Hz::new(rate.get().clamp(-most, most))
}

impl<F: Float> StatefulProcessor for ModulatedDelay<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.centre.is_moving()
            || self.depth.is_moving()
            || self.feedback.is_moving()
            || self.glides.iter().any(Ramp::is_moving)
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
