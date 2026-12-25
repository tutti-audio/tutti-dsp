use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_delay_line::{
    DELAY_SLEW, FeedbackLine, InterpolationMode, echo_train_to_input_limited,
};
use tutti_dsp_interpolation::{Modulation, Position, Ramp, Steps};
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Db, Feedback, Hz, Latency, ReadPosition, Real, SampleRate, Samples, Tail};

use crate::{ModulatedDelayLayout, Sweep};

/// The frames an echo spreads over beyond its delay: the two taps of a linear read and the fourth of
/// a cubic one, taken for every mode so that a tail is never shorter than the true ring-out.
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

/// The per-frame offsets a [`ModulatedDelay`] adds to its controls, in the audio's float. All are
/// required: a control that nothing drives takes a signal of zeros, which leaves the control's value
/// as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](ModulatedDelay::process) refuses a shorter one and renders nothing. A frame that is
/// not finite, or one whose result is not finite, is an offset of 0.
///
/// Each offset is added by its law to the control's own ramped value, so a jump of the control
/// still ramps and the offset is never smoothed; the sum is clamped as the control is.
#[derive(Clone, Copy, Debug)]
pub struct ModulatedDelaySignals<'a, F> {
    /// The offset of the [`centre`](Sweep::centre), added by its law to the ramped centre in
    /// seconds. The sum is clamped into the line.
    pub centre: Modulation<'a, F>,
    /// The offset of the [`depth`](Sweep::depth), added by its law to the ramped depth in seconds.
    /// The sum is clamped into the line: under none is none.
    pub depth: Modulation<'a, F>,
    /// The offset of the [`rate`](Sweep::rate), added by its law to the rate in hertz, frame by
    /// frame (an [`Octaves`](tutti_dsp_interpolation::Offset::Octaves) offset of 1 doubles it). The
    /// LFOs keep their step under half a cycle a frame, either way.
    pub rate: Modulation<'a, F>,
    /// The offset of the [`feedback`](Sweep::feedback), added by its law to the ramped feedback.
    /// The sum is clamped into `0..=`[`Feedback::MAX_STABLE`].
    pub feedback: Modulation<'a, F>,
}

/// What the frames run since the lines were last silent did: what the lines carry comes of it.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    /// The greatest feedback one ran.
    gain: f64,
    /// Whether the delay of one moved, or could have.
    moved: bool,
}

/// A delay line per channel, each read at `delay(t) = centre + depth * sin(2 pi (rate t + offset))`
/// with the recirculation of a feedback comb: the structure behind flanging, chorus and vibrato
/// (after Julius O. Smith, *Physical Audio Signal Processing*, on time-varying delay). Which of the three it is, is the [`Sweep`] it is told.
///
/// Channel `c` of the input feeds channel `c` of the output, and its LFO is `c * spread` cycles
/// ahead of channel 0's, the `spread` of the [`ModulatedDelayLayout`]: a quarter cycle apart makes a
/// chorus wide, a half cycle a flanger, none is what a vibrato wants (a pitch swing that moved
/// between channels would be a chorus).
///
/// **The output is the delayed signal, the wet signal.** The direct signal added to it, which
/// flanging and chorus are, is the caller's mix.
///
/// **A moving delay is a pitch change.** The delay the LFO sweeps is the effect, but a
/// [`centre`](Sweep::centre) or a [`depth`](Sweep::depth) that [`retarget`](Self::retarget) moves is
/// not, so it moves at no more than [`DELAY_SLEW`] frames of delay per frame, which bounds the
/// pitch it bends by. The [`rate`](Sweep::rate) keeps its phase and is not ramped, and the
/// [`feedback`](Sweep::feedback) is ramped over the `steps` the effect was built with. The LFO is
/// the closed form of a sine at each frame, so any cut of the stream into blocks renders the same
/// bits.
///
/// **[`ModulatedDelaySignals`]** move the four controls at every frame: each offset is added to the
/// control's ramped value, and the LFOs' phase at a frame is the sum of the steps of the frames
/// before it.
///
/// **The loop cannot grow,** whatever the sweep and the [signals](ModulatedDelaySignals) do, at
/// every feedback the effect takes: each line is a [`FeedbackLine`], which limits what it feeds
/// back to the window's peak times `min(w, (3 + g) / (4 g))`, `g` the feedback and `w` the read's
/// weight sum. A [`Linear`](InterpolationMode::Linear) or [`Nearest`](InterpolationMode::Nearest)
/// read is never limited, nor a cubic read at a feedback of 0.75 or less; above it a loud high tone
/// or noise is trimmed a little where a sweep brings a crest up over every stored sample near it.
///
/// **The loop** is [`FeedbackLine::tick`]: the feedback tap is read one frame nearer than the delay
/// before the push and the output at the delay after it, so the loop's period is the delay. A delay
/// of less than a frame reads between the newest frame and the one before; a delay past the line
/// (the longest the effect was built with) reads the line's length.
///
/// The delay has **no latency**: the sweep is the effect, not processing delay, and delay
/// compensation must not delay the rest of the mix to line it up.
///
/// A channel whose line was pushed a NaN or an infinity is reset after the block that wrote it,
/// whether it recirculates now or not (the feedback may be raised while the value sits in the line):
/// the block that wrote it is passed on and the next starts from silence. The LFO keeps running.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// # Examples
///
/// A vibrato of 50 cents at 5 Hz around a 2 ms delay, fed a ramp `x[n] = n` so that the output `y[n]`
/// shows the delay itself, `n - y[n]`: it swings by `depth = (2^(50/1200) - 1) / (2 pi 5)` seconds,
/// 44.7 frames at 48 kHz, either side of 96 frames.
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
/// // Past the first 200 frames the line is full: the delay is the read of the ramp.
/// let delays: Vec<f64> = (200..9_600).map(|n| n as f64 - output[n]).collect();
/// let (least, most) = delays
///     .iter()
///     .fold((f64::MAX, f64::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
/// let depth = (2f64.powf(50.0 / 1200.0) - 1.0) / (core::f64::consts::TAU * 5.0) * 48_000.0;
/// assert!((least - (96.0 - depth)).abs() < 0.1 && (most - (96.0 + depth)).abs() < 0.1);
/// ```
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
    /// Creates a silent delay built to `layout`, every control at what `sweep` says, with no ramp on
    /// the first frame. A new feedback set by [`retarget`](Self::retarget) takes the layout's `steps`
    /// frames to arrive. Allocates, so call it when setting up and not from a real-time audio
    /// callback.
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

    /// Returns the longest delay a line holds, in frames: no read reaches past it.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.capacity.frames()
    }

    /// Sets the targets of the effect's ramps from `sweep`.
    ///
    /// The centre and the depth are clamped into the line and move at no more than [`DELAY_SLEW`]
    /// frames of delay per frame from where they are (a value that is not finite is not taken); the
    /// rate keeps the LFOs' phases; the feedback is ramped over the effect's `steps`. Setting a target
    /// that is already set leaves the ramp as it is, so a sweep sent every block does not stretch it.
    pub fn retarget(&mut self, sweep: &Sweep) {
        if let Some(to) = self.centre_to(sweep) {
            self.centre
                .retarget_by(Position::new(to), Steps::Rate(DELAY_SLEW));
        }
        if let Some(frames) = self.depth_to(sweep) {
            self.depth.retarget_by(frames, Steps::Rate(DELAY_SLEW));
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

    /// Moves the centre, the depth and the feedback to their targets immediately, skipping the
    /// transition, and ends the glide of a [`locate`](Self::locate). Call it after the first `retarget` so the effect starts at its settings.
    pub fn jump_to_target(&mut self) {
        self.centre.jump_to_target();
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
        for glide in &mut self.glides {
            glide.jump_to_target();
        }
        self.last_depth = self.depth.target();
    }

    /// Whether every line is [at rest](FeedbackLine::is_at_rest): silent input gives exactly 0 out for ever,
    /// whatever the sweep and the feedback do (the LFOs' phases are not state: they move by
    /// [`advance`](Self::advance)). One comparison a channel.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.lines.iter().all(FeedbackLine::is_at_rest)
    }

    /// Silences every line. The controls keep their targets and the LFOs their phases, and
    /// [`tail`](Self::tail) no longer counts what earlier offsets fed the lines.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
        self.driving = false;
        self.fed = Fed::default();
    }

    /// Sets the LFOs to `cycles` cycles since the start, channel `c` its spread of `c` times the
    /// layout's ahead, as [`Lfo::locate`](tutti_dsp_oscillator::Lfo::locate) does, to lock the
    /// effect to a position in a song. The lines and the ramps are left as they are, which
    /// [`advance`](Self::advance) does not do. A `cycles` that is not finite is ignored.
    /// Allocates nothing.
    ///
    /// **The delay does not jump.** The wave that sweeps it glides to the new position, kept as
    /// an offset `o` from the new wave that falls in a line to 0 over `n` frames. `n` is the
    /// longest of the layout's `steps`, 10 ms, and `|o| D / DELAY_SLEW`, with `|o| <= 2` and `D`
    /// the depth in frames (the greatest of the ramp's, its target and the last frame's). After
    /// `n` frames the delay is that of the new position, exactly.
    /// [`jump_to_target`](Self::jump_to_target) goes there at once.
    ///
    /// **The bound on a frame's step**, to rounding: from one frame to the next the delay moves at
    /// most `s + DELAY_SLEW` frames, `s` the step of its own motion (the centre's step, the depth
    /// in frames times the wave's, and the depth's step). Proof: the delay is the centre plus the
    /// depth times `u + o` clamped to `-1..=1`; a clamp moves no two values apart, and `o` falls
    /// by `|o| / n <= DELAY_SLEW / D` a frame, the frame of the locate included. So with a linear
    /// read and no feedback the read passes over the line as a moving centre does, a pitch bend,
    /// and a sample steps at most `1 + s + DELAY_SLEW` times the input's largest step: the line
    /// read linearly is a broken line no steeper than that step, and the read moves along it by at
    /// most `1 + s + DELAY_SLEW` frames. A depth deepened after the locate, past `D`, by a
    /// [retarget](Self::retarget) or by [offsets](ModulatedDelaySignals), raises `DELAY_SLEW` in
    /// this bound in proportion.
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

    /// Sets the LFOs to `cycles` cycles since the start, each channel's spread with it, as
    /// [`locate`](Self::locate) does, with no glide of its own: the lines, the control ramps and
    /// the glide of an earlier `locate` run on. A `cycles` that is not finite is ignored.
    /// Allocates nothing.
    ///
    /// For an effect that follows a song: called with the song's position at every frame, the sweep
    /// is exactly there, or, after a `locate` across a jump of the song, glides onto it. Where the
    /// position is not the one the LFOs have, the sweep steps.
    pub fn follow(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        for (c, lfo) in self.lfos.iter_mut().enumerate() {
            lfo.locate(cycles + c as f64 * self.spread);
        }
    }

    /// Moves the effect on by `frames` frames of silence without running them, in constant time:
    /// each LFO and each control ramp is where `frames` frames of [`process`](Self::process) with
    /// offsets of 0 would leave it, and every line is silenced.
    ///
    /// For an effect whose lines are silent (new or [`reset`](Self::reset)), `advance(n)` then
    /// `process` gives the same output, bit for bit, as `process` of `n` frames of silence then
    /// `process`: the LFO phases are integer arithmetic and identical, and a silent line stays
    /// silent through silent input. For one that is ringing, the output is as if the ring-out had
    /// finished. A node that skips its blocks while it is idle calls this with the frames it skipped.
    /// No frames change nothing.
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
        self.reset();
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the effect rings after its input stops, until it is `floor` below the peak of
    /// its input, whatever the input (`tutti-dsp-lti`'s `TAIL_FLOOR`, -60 dB, is the usual figure; -120 dB
    /// the nodes' idle floor), for the sweep it is aimed at. The result may be longer than the true
    /// ring-out but never shorter.
    ///
    /// The figure is the first echo and the trips of the feedback to the floor, each as long as the
    /// longest delay the sweep reaches (the larger end of the centre and of the depth over the ramps
    /// where they are and where they go, clamped to the line) and the frames a read spreads an echo
    /// over. An input of one sign adds every echo, so a trip does not keep `feedback` of the level but
    /// the echoes past it sum to `feedback^n / (1 - feedback)`, which is what the trips count
    /// ([`echo_train_to_input_limited`]).
    ///
    /// An output frame `n` reads the input at `n - delay(n)` and no later, so a moving delay never
    /// stretches an echo past the longest delay, whatever its slope. A read with negative weights
    /// (cubic, or Lagrange of order 2 or more) may answer more than the frames it reads, up to the
    /// sum `w` of its weights' magnitudes (5/4 for a cubic read), so past a feedback `g` of `3 / (4
    /// w - 1)` (0.75 for a cubic read) the figure is [`echo_train_to_input_limited`]'s: a trip keeps
    /// at most `(3 + g) / 4` and reads as far back as the limit's window, 1288 frames past the
    /// delay. Up to it, a sweep that stays on its centre (no depth, no centre moving) is a delay at
    /// rest, whose reads are bounded through their response, and one that moves is bounded through
    /// the sum of its weights.
    ///
    /// **With [offsets](ModulatedDelaySignals).** While the last call that ran a frame had an offset
    /// that was not zero, what the next frames are moved by is not known, and the figure is the worst
    /// any offsets reach, [`tail_ceiling`](Self::tail_ceiling) at [`Feedback::MAX_STABLE`]. It holds
    /// because a trip keeps at most `p = min(w g, (3 + g) / 4)` of the peak it reads, whatever the
    /// delay does; every delay is clamped to the line, so a trip takes at most the line and the
    /// window of the limit; and every feedback is clamped to `g = 0.99`, so the echoes of more than
    /// `n` trips sum to at most `w p^n / (1 - p)` of the input's peak. It is long: at -120 dB, about
    /// 1800 times the line for a linear read, and about 8000 times the line and the window for a
    /// cubic one.
    ///
    /// **What the lines already carry** was fed round by the frames that ran. Until they are silent
    /// ([`reset`](Self::reset), [`advance`](Self::advance) or [at rest](Self::is_at_rest)), the
    /// trips are counted at the greatest feedback a frame has run, offsets included, if it is the
    /// larger, so a lower feedback shortens the figure only then; and once a sweep has moved, as for
    /// a delay that moves. So once a call's offsets are all zero the figure is for the sweep again,
    /// counted from the first frame of zero offsets and no input: the echoes still to come make `n`
    /// trips or more, each no longer than the sweep's longest delay, so the bound of the moving read
    /// holds at that feedback.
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

    /// Returns what [`tail`](Self::tail) at `floor` would return after [`retarget`](Self::retarget) with
    /// `sweep`, without changing the effect.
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
    /// the larger of where each ramp is and where it goes. The delay is at rest when it has no depth
    /// and its centre is where it is going.
    fn ring(&self, centre_to: ReadPosition, depth_to: f64, feedback_to: f64, floor: Db) -> Tail {
        let larger = |a: f64, b: f64| a.max(b);
        let centre = larger(self.centre.now().get().span().get(), centre_to.span().get());
        let depth = larger(self.depth.now(), depth_to);
        let reach = (centre + depth).min(self.capacity.span().get());
        let gain = larger(self.feedback.now().into(), feedback_to);
        // Silent lines carry nothing of what fed them.
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        let gain = larger(gain, fed.gain);
        // What a moving delay fed into the lines was not fed by a delay at rest.
        let moving = fed.moved || depth > 0.0 || self.centre.now().get() != centre_to;
        echo_train_to_input_limited(reach, SPREAD, self.mode.taps(), gain, moving, floor)
    }

    /// Returns the longest [`tail`](Self::tail) at `floor` any sweep of this effect can have with feedback at
    /// most `feedback_max`: use it to report a worst case before the controls are known.
    ///
    /// The centre and the depth are at the line (no sweep reaches further, the delay is clamped to it)
    /// and the feedback is `feedback_max`, so the figure is `(1 + trips)(capacity + 3)`, `trips` the feedback's
    /// to `floor` as [`tail`](Self::tail) counts them: with no feedback, the line and three frames. The
    /// sweep is taken to move, and a read with negative weights past the feedback where its limit can
    /// act counts 1288 frames more a trip. A caller narrows it per block with [`tail`](Self::tail) as
    /// the controls move.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::DelayTime;
    /// use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Feedback, Hz, Phase, SampleRate, Samples, Seconds, Tail};
    ///
    /// let sweep = Sweep {
    ///     centre: Seconds::new(0.002),
    ///     depth: Seconds::new(0.0019),
    ///     rate: Hz::new(0.4),
    ///     feedback: Feedback::NEUTRAL,
    /// };
    /// let layout = ModulatedDelayLayout::new(
    ///     ChannelCount::STEREO,
    ///     SampleRate::HZ_48000,
    ///     DelayTime::new(Seconds::new(0.005)).unwrap(),
    ///     Samples::new(240),
    /// )
    /// .with_spread(Phase::new(0.25).unwrap());
    /// let chorus = ModulatedDelay::<f32>::new(&layout, &sweep);
    /// // The line is 240 frames: with no feedback the ceiling is the line and three frames.
    /// assert_eq!(chorus.tail_ceiling(Feedback::NEUTRAL, TAIL_FLOOR), Tail::Finite(Samples::new(243)));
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

    /// Runs channel `c` of the block's input through its line into channel `c` of its output, frame
    /// `i` at the delay `centre + depth * lfo` of that frame and the feedback of that frame, each
    /// control moved by its offset of the frame.
    ///
    /// The offset is added to the control's ramped value and the sum clamped: the centre and the
    /// depth into the line, the feedback into `0..=`[`Feedback::MAX_STABLE`], and the rate under
    /// half a cycle a frame. Signals of zeros are the controls alone, bit for bit, and a call whose
    /// signals are all zero takes the loop that reads no signal. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the effect's width, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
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
        let (input, mut output) = block.split();
        self.driving = driven.is_some();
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

#[cfg(test)]
mod tests;
