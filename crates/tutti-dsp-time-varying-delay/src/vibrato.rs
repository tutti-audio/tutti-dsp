use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Modulation;
use tutti_units::{Cents, Db, Feedback, Hz, Latency, Samples, Seconds, Tail};

use crate::modulated_delay::{FrameControls, moved_centre};
use crate::{ModulatedDelay, ModulatedDelayLayout, Sweep};

/// The per-frame offsets a [`Vibrato`] adds to its controls, in the audio's float. All are required:
/// a control that nothing drives takes a signal of zeros, which leaves the control's value as it is,
/// bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](Vibrato::process) refuses a shorter one and renders nothing. A frame that is not
/// finite, or one whose result is not finite, is an offset of 0, and no offset is smoothed.
#[derive(Clone, Copy, Debug)]
pub struct VibratoSignals<'a, F> {
    /// The offset of the centre, added by its law to the ramped centre in seconds. The sum is
    /// clamped into the line.
    pub centre: Modulation<'a, F>,
    /// The offset of the pitch swing, added by its law to the swing in cents (a
    /// [`Linear`](tutti_dsp_interpolation::Offset::Linear) offset is cents). The sum is read as
    /// [`Sweep::vibrato_clamped`] reads a swing.
    pub swing: Modulation<'a, F>,
    /// The offset of the rate, added by its law to the rate in hertz (an
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves) offset of 1 doubles it). The sum is
    /// read as [`Sweep::vibrato_clamped`] reads a rate: under zero is zero.
    pub rate: Modulation<'a, F>,
}

/// A vibrato of any width: a [`ModulatedDelay`] with no feedback, told a pitch swing in cents and
/// not a depth in seconds, so that the swing can be moved frame by frame.
///
/// At its controls it is the [`ModulatedDelay`] of
/// [`Sweep::vibrato_clamped`]`(centre, swing, rate)`, bit for bit, which also says what a swing or
/// a rate out of range reads as. The output is the delayed signal alone. The channels' LFOs are the
/// layout's `spread` apart; a vibrato wants none.
///
/// # Offsets
///
/// With [`VibratoSignals`] the depth of each frame is the one
/// [`Sweep::vibrato_clamped`] gives the swing and the rate of that frame, clamped into the line,
/// so the pitch keeps the swing it is told while the rate moves. The LFO's phase at a frame is the
/// sum of the steps of the frames before it.
///
/// The pitch ratio is one less the slope of the delay. The stated peak `2^(swing / 1200)` is that
/// of the sine's own slope: an offset that moves also moves the depth and the centre, and their
/// slopes bend the pitch further, by the offsets' own speed.
///
/// A control that [`retarget`](Self::retarget) moves ramps the depth at
/// [`DELAY_SLEW`](tutti_dsp_delay_line::DELAY_SLEW) frames a frame, and the depth of a driven frame
/// is its own figure plus what the ramp still has to go, `e` frames (the ramped depth less its
/// target; the sum is clamped into the line). So until the ramp lands the peak of the sine's slope
/// is off the stated one by at most `2 pi rate e / sample_rate`, where `e` starts at the move of
/// the depth and falls to nothing in a line over that move divided by `DELAY_SLEW` frames (rounded
/// up to a whole frame); after that it is the stated one.
///
/// # Tail
///
/// With no feedback an output frame reads the input no further back than the line, so while the
/// offsets drive the vibrato [`tail`](Self::tail) is the line and the frames a read spreads over,
/// for every read and floor.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// # Examples
///
/// A swing signal of +50 cents on 50 cents makes 100: fed a ramp `x[n] = n`, the output climbs by
/// the pitch ratio a frame, at most `2^(100 / 1200)`.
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
#[derive(Clone, Debug)]
pub struct Vibrato<F> {
    delay: ModulatedDelay<F>,
    /// The swing and the rate of the controls, as [`Sweep::vibrato_clamped`] reads them.
    swing: Cents,
    rate: Hz,
}

impl<F: Float> Vibrato<F> {
    /// Creates a silent vibrato built to `layout` around `centre`, of the pitch swing `swing` at
    /// `rate`, with no ramp on the first frame. Allocates.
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

    /// Returns the longest delay a line holds, in frames: no read reaches past it.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.delay.capacity()
    }

    /// Sets the targets from `centre`, `swing` and `rate`, as
    /// [`ModulatedDelay::retarget`] with [`Sweep::vibrato_clamped`] of them: the centre and the
    /// depth ramp, the rate keeps the LFOs' phases. A centre that is not finite is not taken.
    pub fn retarget(&mut self, centre: Seconds, swing: Cents, rate: Hz) {
        self.delay
            .retarget(&Sweep::vibrato_clamped(centre, swing, rate));
        (self.swing, self.rate) = Sweep::vibrato_domain(swing, rate);
    }

    /// Moves the centre and the depth to their targets at once.
    pub fn jump_to_target(&mut self) {
        self.delay.jump_to_target();
    }

    /// Whether every line is at rest ([`ModulatedDelay::is_at_rest`]).
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.delay.is_at_rest()
    }

    /// Silences every line. The controls keep their targets and the LFOs their phases.
    pub fn reset(&mut self) {
        self.delay.reset();
    }

    /// Moves the vibrato on by `frames` frames of silence at offsets of 0, as
    /// [`ModulatedDelay::advance`] does.
    pub fn advance(&mut self, frames: Samples) {
        self.delay.advance(frames);
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.delay.latency()
    }

    /// How long the vibrato sounds after its input stops: [`ModulatedDelay::tail`] of its sweep,
    /// and while the last call that ran a frame had an offset that was not zero, the line and the
    /// frames a read spreads over ([`tail_ceiling`](Self::tail_ceiling)).
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.delay.is_driving() {
            return self.tail_ceiling(floor);
        }
        self.delay.tail(floor)
    }

    /// Returns what [`tail`](Self::tail) at `floor` would return after
    /// [`retarget`](Self::retarget) with these, without changing the vibrato.
    #[must_use]
    pub fn tail_at(&self, centre: Seconds, swing: Cents, rate: Hz, floor: Db) -> Tail {
        if self.delay.is_driving() {
            return self.tail_ceiling(floor);
        }
        self.delay
            .tail_at(&Sweep::vibrato_clamped(centre, swing, rate), floor)
    }

    /// Returns the longest [`tail`](Self::tail) at `floor` any controls and offsets of this vibrato
    /// have: the line and the frames a read spreads over.
    #[must_use]
    pub fn tail_ceiling(&self, floor: Db) -> Tail {
        self.delay.tail_ceiling(Feedback::NEUTRAL, floor)
    }

    /// Runs channel `c` of the block's input through its line into channel `c` of its output, the
    /// delay of each frame swept by the centre, swing and rate of that frame. Signals of zeros are
    /// the controls alone, bit for bit, and a call whose signals are all zero takes the loop that
    /// reads no signal. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the vibrato's width, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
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

#[cfg(test)]
mod tests;
