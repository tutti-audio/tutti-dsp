use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{
    DELAY_SLEW, DelayLine, InterpolationMode, echo_train_to_input, echo_train_to_input_moving,
};
use tutti_dsp_interpolation::{Position, Ramp, Steps};
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Db, Feedback, Hz, Latency, ReadPosition, SampleRate, Samples, Tail};

use crate::{ModulatedDelayLayout, Sweep};

/// The frames an echo spreads over beyond its delay: the two taps of a linear read and the fourth of
/// a cubic one, taken for every mode so that a tail is never shorter than the true ring-out.
const SPREAD: usize = 3;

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
/// **The loop** is [`DelayLine::tick`]: the feedback tap is read one frame nearer than the delay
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
/// use tutti_dsp_time_varying_delay::{ModulatedDelay, ModulatedDelayLayout, Sweep};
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
/// vibrato.process(&mut block).unwrap();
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
    lines: Box<[DelayLine<F>]>,
    lfos: Box<[Lfo]>,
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
        let line = DelayLine::new(layout.longest().frames(sample_rate));
        let capacity = ReadPosition::from_samples(line.capacity());
        let lfo = Lfo::new(
            LfoWave::Sine,
            Hz::finite(sweep.rate.get()).unwrap_or(Hz::ZERO),
            sample_rate,
        );
        let mut this = Self {
            sample_rate,
            mode: layout.interpolation(),
            lfos: (0..width.count())
                .map(|c| {
                    let mut lfo = lfo;
                    lfo.locate(c as f64 * layout.spread().get());
                    lfo
                })
                .collect(),
            lines: (0..width.count()).map(|_| line.clone()).collect(),
            centre: Ramp::new(Position::new(ReadPosition::ZERO)),
            depth: Ramp::new(0.0),
            feedback: Ramp::new(F::ZERO).steps(layout.steps()),
            capacity,
        };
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
    /// transition. Call it after the first `retarget` so the effect starts at its settings.
    pub fn jump_to_target(&mut self) {
        self.centre.jump_to_target();
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
    }

    /// Whether every line is [at rest](DelayLine::is_at_rest): silent input gives exactly 0 out for ever,
    /// whatever the sweep and the feedback do (the LFOs' phases are not state: they move by
    /// [`advance`](Self::advance)). One comparison a channel.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.lines.iter().all(DelayLine::is_at_rest)
    }

    /// Silences every line. The controls keep their targets and the LFOs their phases.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
    }

    /// Moves the effect on by `frames` frames of silence without running them, in constant time:
    /// each LFO and each control ramp is where `frames` frames of [`process`](Self::process) would
    /// leave it, and every line is silenced.
    ///
    /// For an effect whose lines are silent (new or [`reset`](Self::reset)), `advance(n)` then
    /// `process` gives the same output, bit for bit, as `process` of `n` frames of silence then
    /// `process`: the LFO phases are integer arithmetic and identical, and a silent line stays
    /// silent through silent input. For one that is ringing, the output is as if the ring-out had
    /// finished. A node that skips its blocks while it is idle calls this with the frames it skipped.
    pub fn advance(&mut self, frames: Samples) {
        for lfo in &mut self.lfos {
            lfo.advance(frames);
        }
        self.centre.advance(frames);
        self.depth.advance(frames);
        self.feedback.advance(frames);
        self.reset();
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the effect rings after its input stops, until it is `floor` below the peak of
    /// its input, whatever the input ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), -60 dB, is the usual figure; -120 dB
    /// the nodes' idle floor), for the sweep it is aimed at. The result may be longer than the true
    /// ring-out but never shorter.
    ///
    /// The figure is the first echo and the trips of the feedback to the floor, each as long as the
    /// longest delay the sweep reaches (the larger end of the centre and of the depth over the ramps
    /// where they are and where they go, clamped to the line) and the frames a read spreads an echo
    /// over. An input of one sign adds every echo, so a trip does not keep `feedback` of the level but
    /// the echoes past it sum to `feedback^n / (1 - feedback)`, which is what the trips count
    /// ([`echo_train_to_input_moving`]).
    ///
    /// An output frame `n` reads the input at `n - delay(n)` and no later, so a moving delay never
    /// stretches an echo past the longest delay, whatever its slope. A delay that moves squeezes and
    /// stretches the signal, so a read with negative weights (cubic, or Lagrange of order 2 or more) may keep
    /// more of the peak in a pass than the feedback, up to the sum of its weights' absolute values
    /// (5/4 for a cubic read). Where that sum times the feedback is 1 or more (a cubic read at 0.8 and
    /// over) no length for the ring-out is proven (it fades, as the feedback is under 1), and the tail is
    /// [`Tail::Unknown`]; [`is_at_rest`](Self::is_at_rest) says when it is over. A sweep that stays on its
    /// centre (no depth, no centre moving) is a delay at rest, whose reads are bounded through their
    /// response at every feedback.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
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
        if depth > 0.0 || self.centre.now().get() != centre_to {
            echo_train_to_input_moving(reach, SPREAD, self.mode.taps(), gain, floor)
        } else {
            Tail::Finite(echo_train_to_input(
                reach,
                SPREAD,
                self.mode.taps(),
                gain,
                floor,
            ))
        }
    }

    /// Returns the longest [`tail`](Self::tail) at `floor` any sweep of this effect can have with feedback at
    /// most `feedback_max`: use it to report a worst case before the controls are known.
    ///
    /// The centre and the depth are at the line (no sweep reaches further, the delay is clamped to it)
    /// and the feedback is `feedback_max`, so the figure is `(1 + trips)(capacity + 3)`, `trips` the feedback's
    /// to `floor` as [`tail`](Self::tail) counts them: with no feedback, the line and three frames. The
    /// sweep is taken to move, so a read with negative weights at a feedback that its weights' absolute
    /// sum times is 1 or more (a cubic read from 0.8) is [`Tail::Unknown`]. A caller narrows it per
    /// block with [`tail`](Self::tail) as the controls move.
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
        echo_train_to_input_moving(
            self.capacity.span().get(),
            SPREAD,
            self.mode.taps(),
            feedback_max.into(),
            floor,
        )
    }

    /// Runs channel `c` of the block's input through its line into channel `c` of its output, frame
    /// `i` at the delay `centre + depth * lfo` of that frame and the feedback of that frame.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the effect's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let centre = self.centre.block(frames);
        let depth = self.depth.block(frames);
        let feedback = self.feedback.block(frames);
        let mode = self.mode;
        for (c, (line, lfo)) in self.lines.iter_mut().zip(&mut self.lfos).enumerate() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                let excursion = depth.at(i) * lfo.value().get();
                lfo.advance(Samples::new(1));
                let delay = centre.at(i).get().saturating_add_frames(excursion);
                *y = line.tick(x, delay, feedback.at(i), mode);
            }
            if !line.is_finite() {
                line.reset();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
