use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Cents, Db, Feedback, Hz, Latency, Samples, Seconds, Tail};

use crate::modulated_delay::{FrameControls, moved_centre};
use crate::{ModulatedDelay, ModulatedDelayLayout, Sweep};

/// Per-frame changes to a [`Vibrato`]'s settings while it processes a block.
///
/// All three are required: a setting you do not move takes frames of zeros. Each value is applied
/// by the signal's *law* and is not smoothed, and one that is not finite counts as 0.
///
/// See [`Vibrato`](Vibrato#examples) for an example.
#[derive(Clone, Copy, Debug)]
pub struct VibratoSignals<'a, F> {
    /// Added to the centre delay, in seconds; the result is kept inside the line.
    pub centre: Modulation<'a, F>,
    /// Added to the pitch swing, in cents. The result is read as [`Sweep::vibrato_clamped`] reads
    /// it.
    pub swing: Modulation<'a, F>,
    /// Added to the rate, in hertz; a result under zero is zero.
    pub rate: Modulation<'a, F>,
}

// At its controls it is the [`ModulatedDelay`] of
// [`Sweep::vibrato_clamped`]`(centre, swing, rate)`, bit for bit, which also says what a swing or
// a rate out of range reads as. The output is the delayed signal alone. The channels' LFOs are the
// layout's `spread` apart; a vibrato wants none.
//
// With [`VibratoSignals`] the depth of each frame is the one
// [`Sweep::vibrato_clamped`] gives the swing and the rate of that frame, clamped into the line,
// so the pitch keeps the swing it is told while the rate moves. The LFO's phase at a frame is the
// sum of the steps of the frames before it.
//
// The pitch ratio is one less the slope of the delay. The stated peak `2^(swing / 1200)` is that
// of the sine's own slope: an offset that moves also moves the depth and the centre, and their
// slopes bend the pitch further, by the offsets' own speed.
//
// A control that [`retarget`](Self::retarget) moves ramps the depth at
// [`DELAY_SLEW`](tutti_dsp_delay_line::DELAY_SLEW) frames a frame, and the depth of a driven frame
// is its own figure plus what the ramp still has to go, `e` frames (the ramped depth less its
// target; the sum is clamped into the line). So until the ramp lands the peak of the sine's slope
// is off the stated one by at most `2 pi rate e / sample_rate`, where `e` starts at the move of
// the depth and falls to nothing in a line over that move divided by `DELAY_SLEW` frames (rounded
// up to a whole frame); after that it is the stated one.
//
// With no feedback an output frame reads the input no further back than the line, so while the
// offsets drive the vibrato [`tail`](Self::tail) is the line and the frames a read spreads over,
// for every read and floor.
/// A vibrato set by its pitch swing in cents, which you can move while it plays.
///
/// It is a [`ModulatedDelay`] with no feedback. Use it when the swing changes while playing; for a
/// fixed one, [`Sweep::vibrato`] on a [`ModulatedDelay`] does the same.
///
/// The output is the delayed signal only. Give the layout no `spread`.
///
/// # Examples
///
/// A swing signal of +50 cents on top of 50 makes 100. Fed a ramp `x[n] = n`, the output climbs
/// by at most the pitch ratio each frame:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_time_varying_delay::{ModulatedDelayLayout, Vibrato, VibratoSignals};
/// use tutti_units::{Cents, Hz, SampleRate, Samples, Seconds};
///
/// let layout = ModulatedDelayLayout::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     DelayTime::new(Seconds::new(0.02)).unwrap(),
///     Samples::new(240),
/// );
/// let mut vibrato =
///     Vibrato::<f64>::new(&layout, Seconds::new(0.005), Cents::new(50.0), Hz::new(5.0));
/// let input: Vec<f64> = (0..9_600).map(|n| n as f64).collect();
/// let mut output = vec![0.0f64; 9_600];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// let (zeros, more) = (vec![0.0f64; 9_600], vec![50.0f64; 9_600]);
/// let none = Modulation { law: Offset::Linear, frames: &zeros };
/// let swing = Modulation { law: Offset::Linear, frames: &more };
/// vibrato
///     .process(VibratoSignals { centre: none, swing, rate: none }, &mut block)
///     .unwrap();
/// let peak = output[1_000..]
///     .windows(2)
///     .fold(0.0, |peak: f64, y| peak.max(y[1] - y[0]));
/// assert!((peak - 2f64.powf(100.0 / 1200.0)).abs() < 1e-6);
/// ```
///
/// # Pitch while things move
///
/// With signals, the depth follows the swing and rate of each frame, so the pitch keeps the swing
/// you ask for while the rate moves. A moving signal adds its own pitch bend on top.
///
/// After [`retarget`](Self::retarget) the depth glides, and the peak pitch is off until it lands.
///
/// # Tail
///
/// With no feedback the echo never outlasts the line, so while signals move it, the tail is the
/// line and a few frames.
#[derive(Clone, Debug)]
pub struct Vibrato<F> {
    delay: ModulatedDelay<F>,
    /// The swing and the rate of the controls, as [`Sweep::vibrato_clamped`] reads them.
    swing: Cents,
    rate: Hz,
}

impl<F: Float> Vibrato<F> {
    /// Creates a silent vibrato around the delay `centre`, swinging by `swing` at `rate`.
    ///
    /// Values out of range are read as [`Sweep::vibrato_clamped`] reads them. It allocates.
    ///
    /// See [`Vibrato`](Self#examples) for an example.
    #[must_use]
    pub fn new(layout: &ModulatedDelayLayout, centre: Seconds, swing: Cents, rate: Hz) -> Self {
        let sweep = Sweep::vibrato_clamped(centre, swing, rate);
        let (swing, rate) = Sweep::vibrato_domain(swing, rate);
        Self {
            delay: ModulatedDelay::new(layout, &sweep),
            swing,
            rate,
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.delay.width()
    }

    /// Returns the longest delay a line holds, in frames.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.delay.capacity()
    }

    /// Sets a new centre, swing and rate.
    ///
    /// The centre and depth glide, and the LFO keeps its position. A centre that is not finite is
    /// ignored.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_delay_line::DelayTime;
    /// # use tutti_dsp_time_varying_delay::{ModulatedDelayLayout, Vibrato};
    /// # use tutti_units::{Cents, Hz, SampleRate, Samples, Seconds};
    /// # let layout = ModulatedDelayLayout::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     DelayTime::new(Seconds::new(0.02)).unwrap(),
    /// #     Samples::new(240),
    /// # );
    /// let mut vibrato =
    ///     Vibrato::<f32>::new(&layout, Seconds::new(0.005), Cents::new(20.0), Hz::new(5.0));
    /// vibrato.retarget(Seconds::new(0.005), Cents::new(80.0), Hz::new(6.0));
    /// vibrato.jump_to_target();
    /// # use tutti_dsp_lti::TAIL_FLOOR;
    /// // The longest it rings, whatever you set: the line and the read's few frames.
    /// assert!(vibrato.tail(TAIL_FLOOR).samples() <= vibrato.tail_ceiling(TAIL_FLOOR).samples());
    /// // What a setting would give, without setting it.
    /// let asked = vibrato.tail_at(Seconds::new(0.005), Cents::new(40.0), Hz::new(6.0), TAIL_FLOOR);
    /// assert!(asked.samples() <= vibrato.tail_ceiling(TAIL_FLOOR).samples());
    /// // Skipping a second of silence.
    /// vibrato.advance(Samples::new(48_000));
    /// assert!(vibrato.is_at_rest());
    /// ```
    pub fn retarget(&mut self, centre: Seconds, swing: Cents, rate: Hz) {
        self.delay
            .retarget(&Sweep::vibrato_clamped(centre, swing, rate));
        (self.swing, self.rate) = Sweep::vibrato_domain(swing, rate);
    }

    /// Makes the centre and depth take effect at once.
    pub fn jump_to_target(&mut self) {
        self.delay.jump_to_target();
    }

    /// Returns `true` if silent input would give exactly silent output from now on.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.delay.is_at_rest()
    }

    /// Silences the lines. Settings are kept and their glides end. The LFO's position is kept.
    pub fn reset(&mut self) {
        self.delay.reset();
    }

    /// Moves the vibrato on by `frames` frames of silence, as [`ModulatedDelay::advance`] does.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    pub fn advance(&mut self, frames: Samples) {
        self.delay.advance(frames);
    }

    /// Returns zero: the delay is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.delay.latency()
    }

    /// Returns how long the vibrato rings after its input stops, until it is `floor` down.
    ///
    /// It is [`ModulatedDelay::tail`] of its sweep. While the last call that ran a frame had a
    /// signal other than zero, it is [`tail_ceiling`](Self::tail_ceiling).
    ///
    /// See [`retarget`](Self::retarget) for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.delay.is_driving() {
            return self.tail_ceiling(floor);
        }
        self.delay.tail(floor)
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// these.
    ///
    /// It changes nothing.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    #[must_use]
    pub fn tail_at(&self, centre: Seconds, swing: Cents, rate: Hz, floor: Db) -> Tail {
        if self.delay.is_driving() {
            return self.tail_ceiling(floor);
        }
        self.delay
            .tail_at(&Sweep::vibrato_clamped(centre, swing, rate), floor)
    }

    /// Returns the longest [`tail`](Self::tail) any settings and signals can give: the line and a
    /// few frames.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    #[must_use]
    pub fn tail_ceiling(&self, floor: Db) -> Tail {
        self.delay.tail_ceiling(Feedback::NEUTRAL, floor)
    }

    /// Processes a block: channel `c` of the input into channel `c` of the output, delayed.
    ///
    /// `signals` move the settings frame by frame; zeros leave them alone. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not the vibrato's width, or
    /// [`BlockMismatch::Frames`] if a signal is shorter than the block. Nothing is processed then.
    ///
    /// See [`Vibrato`](Self#examples) for an example.
    pub fn process(
        &mut self,
        signals: VibratoSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        signals.centre.check(frames)?;
        signals.swing.check(frames)?;
        signals.rate.check(frames)?;
        let driving = !(signals.centre.is_zero(frames)
            && signals.swing.is_zero(frames)
            && signals.rate.is_zero(frames));
        let (swing, rate) = (self.swing, self.rate);
        self.delay.run_block(
            block,
            driving.then_some(
                |delay: &mut ModulatedDelay<F>,
                 input: &Planes<'_, F>,
                 output: &mut PlanesMut<'_, F>| {
                    drive(delay, swing, rate, &signals, frames, input, output);
                },
            ),
        );
        Ok(())
    }
}

/// The block with each frame's centre, swing and rate moved by their offsets.
fn drive<F: Float>(
    delay: &mut ModulatedDelay<F>,
    swing: Cents,
    rate: Hz,
    signals: &VibratoSignals<'_, F>,
    frames: Samples,
    input: &Planes<'_, F>,
    output: &mut PlanesMut<'_, F>,
) {
    let sample_rate = delay.sample_rate();
    let hz = sample_rate.get();
    let capacity = tutti_units::ReadPosition::from_samples(delay.capacity());
    let longest = capacity.span().get();
    let target = delay.depth_target();
    // The LFOs step at the control's rate on entry: the offsets 0, at which the depth is the
    // target.
    let mut last = [0.0f64.to_bits(); 2];
    let mut figure = target;
    delay.run_frames(frames, input, output, |i, at, ramped, feedback| {
        let offsets = [signals.swing.offset(i), signals.rate.offset(i)].map(f64::to_bits);
        let mut step = None;
        // The depth is a pure function of the two offsets, so a frame that repeats them costs a
        // compare and no formula.
        if offsets != last {
            let sweep = Sweep::vibrato_clamped(
                Seconds::ZERO,
                Cents::new(signals.swing.apply(swing.get(), i)),
                Hz::new(signals.rate.apply(rate.get(), i)),
            );
            figure = (sweep.depth.get() * hz).clamp(0.0, longest);
            if offsets[1] != last[1] {
                step = Some(sweep.rate);
            }
            last = offsets;
        }
        // The frame's own figure and what the ramp still has to go. A frame at the target's figure
        // is the ramped depth itself, not rounded through the difference.
        let depth = if figure == target {
            ramped
        } else {
            (figure + (ramped - target)).clamp(0.0, longest)
        };
        FrameControls {
            centre: moved_centre(&signals.centre, at, i, sample_rate, capacity),
            depth,
            feedback,
            rate: step,
        }
    });
}

impl<F: Float> StatefulProcessor for Vibrato<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.delay.is_ramping()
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
