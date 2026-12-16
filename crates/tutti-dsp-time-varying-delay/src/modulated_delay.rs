//! [`ModulatedDelay`]: a delay line of any width read at a delay an LFO sweeps.

use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{
    DELAY_SLEW, DelayLine, DelayTime, InterpolationMode, echo_train_spread,
};
use tutti_dsp_interpolation::{Lerp, Ramp, Steps};
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Feedback, Hz, Latency, Phase, ReadPosition, SampleRate, Samples, Tail};

use crate::Sweep;

/// The frames an echo spreads over beyond its delay: the two taps of a linear read and the fourth of
/// a cubic one, taken for every mode so that a tail errs long.
const SPREAD: usize = 3;

/// A delay line per channel, each read at `delay(t) = centre + depth * sin(2 pi (rate t + offset))`
/// with the recirculation of a feedback comb: the structure behind flanging, chorus and vibrato
/// (Julius O. Smith, *Physical Audio Signal Processing*, chapter 5, "Time-Varying Delay
/// Effects"). Which of the three it is, is the [`Sweep`] it is told.
///
/// Channel `c` of the input feeds channel `c` of the output, and its LFO is `c * spread` cycles
/// ahead of channel 0's: a quarter cycle apart makes a chorus wide, a half cycle a flanger, none is
/// what a vibrato wants (a pitch swing that moved between channels would be a chorus).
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
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # Examples
///
/// A vibrato of 50 cents at 5 Hz on a mono signal:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_dsp_time_varying_delay::{ModulatedDelay, Sweep};
/// use tutti_units::{Cents, Hz, Phase, SampleRate, Samples, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let sweep = Sweep::vibrato(Seconds::new(0.002), Cents::new(50.0), Hz::new(5.0)).unwrap();
/// let mut vibrato = ModulatedDelay::<f32>::new(
///     ChannelCount::MONO,
///     rate,
///     DelayTime::new(Seconds::new(0.02)).unwrap(),
///     Phase::START,
///     &sweep,
///     Samples::new(240),
/// );
/// let input = [0.5f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// vibrato.process(&mut block).unwrap();
/// // The line starts silent: the first frames are the delay, not the signal.
/// assert_eq!(output[0], 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct ModulatedDelay<F> {
    sample_rate: SampleRate,
    mode: InterpolationMode,
    lines: Box<[DelayLine<F>]>,
    lfos: Box<[Lfo]>,
    /// The delay the LFO sweeps around.
    centre: Ramp<ReadPosition>,
    /// How far the delay moves either side of the centre, in frames.
    depth: Ramp<f64>,
    feedback: Ramp<F>,
    /// The longest delay a line holds.
    capacity: ReadPosition,
}

impl<F: Float + Lerp> ModulatedDelay<F> {
    /// A silent delay of `width` channels at `sample_rate`: a line of `longest` per channel, the
    /// channels' LFOs `spread` of a cycle apart, and every control at what `sweep` says, sounding
    /// whole from the first frame. A new feedback reached by [`retarget`](Self::retarget) takes
    /// `steps` frames to arrive. Reads are linear: [`with_interpolation`](Self::with_interpolation)
    /// changes that. Allocates: build it on the control side.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        longest: DelayTime,
        spread: Phase,
        sweep: &Sweep,
        steps: Samples,
    ) -> Self {
        let line = DelayLine::new(Samples::new(longest.frames(sample_rate).get()));
        let capacity = ReadPosition::from_samples(line.capacity());
        let lfo = Lfo::new(LfoWave::Sine, sweep.rate.finite_or(Hz::ZERO), sample_rate);
        let mut this = Self {
            sample_rate,
            mode: InterpolationMode::Linear,
            lfos: (0..width.count())
                .map(|c| {
                    let mut lfo = lfo;
                    lfo.locate(c as f64 * spread.get());
                    lfo
                })
                .collect(),
            lines: (0..width.count()).map(|_| line.clone()).collect(),
            centre: Ramp::new(ReadPosition::ZERO),
            depth: Ramp::new(0.0),
            feedback: Ramp::new(F::ZERO).steps(steps),
            capacity,
        };
        this.retarget(sweep);
        this.jump_to_target();
        this
    }

    /// Reads with `mode`: [`Linear`](InterpolationMode::Linear) is the default, the cubic read keeps
    /// the highs a linear one loses (it is bounded under fast modulation, with peaks of a loop at
    /// most 1.5 times the linear read's), and [`Nearest`](InterpolationMode::Nearest) steps by a whole
    /// frame at a time, which a swept delay hears as zipper noise.
    #[must_use]
    pub fn with_interpolation(mut self, mode: InterpolationMode) -> Self {
        self.mode = mode;
        self
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.lines.len())
    }

    /// The longest delay a line holds, in frames: no read reaches past it.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.capacity.frames()
    }

    /// Aims the effect at `sweep`.
    ///
    /// The centre and the depth are clamped into the line and move at no more than [`DELAY_SLEW`]
    /// frames of delay per frame from where they are (a value that is not finite is not taken); the
    /// rate keeps the LFOs' phases; the feedback is ramped over the effect's `steps`. Aiming again at
    /// a target that is already set leaves the ramp as it is, so a sweep sent every block does not
    /// stretch it. No allocation.
    pub fn retarget(&mut self, sweep: &Sweep) {
        let rate = self.sample_rate;
        if sweep.centre.get().is_finite() {
            let to = ReadPosition::from_seconds(sweep.centre, rate).min(self.capacity);
            self.centre.retarget_position(to, Steps::Rate(DELAY_SLEW));
        }
        if sweep.depth.get().is_finite() {
            let frames = (sweep.depth.get() * rate.get()).clamp(0.0, self.capacity.span().get());
            self.depth.retarget_by(frames, Steps::Rate(DELAY_SLEW));
        }
        if sweep.rate.get().is_finite() {
            for lfo in &mut self.lfos {
                lfo.retarget(sweep.rate, rate);
            }
        }
        let to = F::from_unit(sweep.feedback);
        if to != self.feedback.target() {
            self.feedback.retarget(to);
        }
    }

    /// Rests the centre, the depth and the feedback on their targets now, so a first design sounds
    /// whole.
    pub fn jump_to_target(&mut self) {
        self.centre.jump_to_target();
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
    }

    /// Silences every line. The controls keep their targets and the LFOs their phases.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the effect rings after its input stops, until it is
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) down, for the sweep it is aimed at, erring long: the first echo and the trips
    /// of the feedback to the floor, each as long as the longest delay the sweep reaches (the larger
    /// end of the centre and of the depth over the ramps where they are and where they go, held to the
    /// line) and the frames a read spreads an echo over.
    ///
    /// An output frame `n` reads the input at `n - delay(n)` and no later, so a moving delay never
    /// stretches an echo past the longest delay, whatever its slope.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let larger = |a: f64, b: f64| a.max(b);
        let centre = larger(
            self.centre.now().span().get(),
            self.centre.target().span().get(),
        );
        let depth = larger(self.depth.now(), self.depth.target());
        let reach = (centre + depth).min(self.capacity.span().get());
        let gain = larger(self.feedback.now().into(), self.feedback.target().into());
        Tail::Finite(echo_train_spread(reach, SPREAD, gain))
    }

    /// The most [`tail`](Self::tail) reports for any sweep of this effect with a feedback of at most
    /// `feedback_max`: the value for a node's `Shape::tail`, taken before any control moves.
    ///
    /// The centre and the depth are at the line (no sweep reaches further, the delay is held to it)
    /// and the feedback is `feedback_max`, so the figure is `(1 + trips)(capacity + 3)`: with no
    /// feedback, the line and three frames. A node narrows it per block with
    /// [`tail`](Self::tail) as the controls move.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::DelayTime;
    /// use tutti_dsp_time_varying_delay::{ModulatedDelay, Sweep};
    /// use tutti_units::{Feedback, Hz, Phase, SampleRate, Samples, Seconds, Tail};
    ///
    /// let sweep = Sweep {
    ///     centre: Seconds::new(0.002),
    ///     depth: Seconds::new(0.0019),
    ///     rate: Hz::new(0.4),
    ///     feedback: Feedback::NEUTRAL,
    /// };
    /// let chorus = ModulatedDelay::<f32>::new(
    ///     ChannelCount::STEREO,
    ///     SampleRate::HZ_48000,
    ///     DelayTime::new(Seconds::new(0.005)).unwrap(),
    ///     Phase::new(0.25).unwrap(),
    ///     &sweep,
    ///     Samples::new(240),
    /// );
    /// // The line is 240 frames: with no feedback the ceiling is the line and three frames.
    /// assert_eq!(chorus.tail_ceiling(Feedback::NEUTRAL), Tail::Finite(Samples::new(243)));
    /// ```
    #[must_use]
    pub fn tail_ceiling(&self, feedback_max: Feedback) -> Tail {
        Tail::Finite(echo_train_spread(
            self.capacity.span().get(),
            SPREAD,
            feedback_max.into(),
        ))
    }

    /// Runs channel `c` of the block's input through its line into channel `c` of its output, frame
    /// `i` at the delay `centre + depth * lfo` of that frame and the feedback of that frame. No
    /// allocation.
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
                let delay = centre.at(i).saturating_add_frames(excursion);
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
