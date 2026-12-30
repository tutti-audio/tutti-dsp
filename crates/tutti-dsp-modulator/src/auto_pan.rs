use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::LfoWave;
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_spatial::{PanLaw, pan_gains};
use tutti_units::{Bipolar, Db, Hz, Latency, Pan, SampleRate, Samples, Tail};

use crate::lfo_depth::LfoDepth;

/// Changes to an [`AutoPan`]'s rate and depth, one value per frame.
///
/// Both are required. A signal of zeros leaves the control exactly as it is. A signal must be at
/// least as long as the block. A value that is not finite counts as 0.
#[derive(Clone, Copy, Debug)]
pub struct AutoPanSignals<'a, F> {
    /// Added to [`AutoPanControls::rate`], in hertz or in octaves
    /// ([`Octaves`](tutti_dsp_interpolation::Offset::Octaves): 1 doubles it). The LFO's rate is
    /// kept under half the sample rate either way.
    pub rate: Modulation<'a, F>,
    /// Added to the depth. The sum is clamped to `-1..=1`, and this value is not ramped.
    pub depth: Modulation<'a, F>,
}

/// The settings of an [`AutoPan`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AutoPanControls {
    /// How fast the sound travels, read like
    /// [`TremoloControls::rate`](crate::TremoloControls::rate).
    pub rate: Hz,
    /// How far it travels either side of the centre: 0 not at all, 1 from hard left to hard right.
    ///
    /// A negative depth travels the opposite way.
    pub depth: Bipolar,
}

impl AutoPanControls {
    /// 1 Hz from side to side.
    pub const DEFAULT: Self = Self {
        rate: Hz::new(1.0),
        depth: Bipolar::new(1.0).unwrap(),
    };
}

impl Default for AutoPanControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Moves a stereo sound between left and right with a slow wave.
///
/// Channel 0 is the left and channel 1 the right, and a block has two of each. A sound in both
/// keeps the same total power wherever it is.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_modulator::{AutoPan, AutoPanControls, AutoPanSignals};
/// use tutti_dsp_oscillator::LfoWave;
/// use tutti_units::{Bipolar, Hz, SampleRate, Samples};
///
/// let controls = AutoPanControls { rate: Hz::new(100.0), depth: Bipolar::new(1.0).unwrap() };
/// let mut pan = AutoPan::new(SampleRate::HZ_48000, LfoWave::Sine, &controls, Samples::new(32));
/// // A source in both channels.
/// let input = [1.0f32; 2 * 480];
/// let mut output = [0.0f32; 2 * 480];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// let zeros = [0.0f32; 480];
/// let rate = Modulation { law: Offset::Octaves, frames: &zeros };
/// let depth = Modulation { law: Offset::Linear, frames: &zeros };
/// pan.process(AutoPanSignals { rate, depth }, &mut block).unwrap();
/// let (left, right) = output.split_at(480);
/// // The two gains keep the power.
/// assert!((left[7] * left[7] + right[7] * right[7] - 1.0).abs() < 1e-6);
/// // A quarter of a cycle in, the sound is hard right.
/// assert!(left[120].abs() < 1e-6 && (right[120] - 1.0).abs() < 1e-6);
/// ```
///
/// # The gains
///
/// At the position `p = depth * u`, for the wave's value `u`, the left gain is `cos(theta)` and the
/// right `sin(theta)`, with `theta = pi/4 (1 + p)`. This is `pan_gains` with `PanLaw::Sine` of
/// `tutti-dsp-spatial`, the MIDI Default Pan Formula (RP-036). The squares of the gains sum to 1.
/// At the centre each side is `sqrt(1/2)`, -3 dB; -1 is hard left and 1 hard right.
///
/// The wave is any [`LfoWave`]; the jumps of the square and saws are smoothed
/// ([`Lfo::value`](tutti_dsp_oscillator::Lfo::value)). The sine and triangle start at the centre.
///
/// # Behaviour
///
/// A new depth is ramped over the `steps` given to [`new`](Self::new). The output does not depend
/// on how the stream is cut into blocks. There is no memory, so no latency and no tail.
#[derive(Clone, Debug)]
pub struct AutoPan {
    swing: LfoDepth,
}

impl AutoPan {
    /// Creates an auto-pan reading `wave` at the rate and depth of `controls`.
    ///
    /// It starts at that depth with no ramp. A depth set later by [`retarget`](Self::retarget)
    /// takes `steps` frames to arrive.
    ///
    /// See [`AutoPan`] for an example.
    #[must_use]
    pub fn new(
        sample_rate: SampleRate,
        wave: LfoWave,
        controls: &AutoPanControls,
        steps: Samples,
    ) -> Self {
        Self {
            swing: LfoDepth::new(sample_rate, wave, controls.rate, controls.depth, steps),
        }
    }

    /// Takes new settings: the wave runs at the new rate from where it is, and the depth moves to
    /// the new one over the `steps`.
    ///
    /// A depth equal to the current target, or a rate that is not finite, changes nothing. This
    /// never allocates.
    ///
    /// See [`Tremolo::retarget`](crate::Tremolo::retarget) for an example of the same call.
    pub fn retarget(&mut self, controls: &AutoPanControls) {
        self.swing.retarget(controls.rate, controls.depth);
    }

    /// Moves the depth to its target at once, and ends the glide of a [`locate`](Self::locate).
    pub fn jump_to_target(&mut self) {
        self.swing.jump_to_target();
    }

    /// Jumps the wave to `cycles` cycles from its start, to line it up with a position in a song.
    ///
    /// It does not click: the wave glides there, over `n` frames, where `n` is the larger of the
    /// `steps` and 10 ms. The rate and depth are kept. A value that is not finite is ignored.
    ///
    /// See [`Tremolo::locate`](crate::Tremolo::locate) for an example of the same call.
    ///
    /// # The glide
    ///
    /// The old value of the wave is kept as an offset from the new wave, which falls in a straight
    /// line to 0. Each frame a gain then moves at most `pi |d| / (2 n)` more than the wave itself
    /// moves it (`d` the depth). After `n` frames the output is exactly that of the new position.
    /// [`jump_to_target`](Self::jump_to_target) goes there at once.
    pub fn locate(&mut self, cycles: f64) {
        self.swing.locate(cycles);
    }

    /// Puts the wave at `cycles` cycles from its start, without a new glide.
    ///
    /// For a pan that follows a song: call it with the song's position every frame. The wave is
    /// then exactly there, or, after a [`locate`](Self::locate) across a jump of the song, glides
    /// onto it. Where the position is not where the wave was, the gains step. A value that is not
    /// finite is ignored.
    ///
    /// See [`Tremolo::follow`](crate::Tremolo::follow) for an example of the same call.
    pub fn follow(&mut self, cycles: f64) {
        self.swing.follow(cycles);
    }

    /// Puts the wave back at its start, the centre. The depth keeps its target.
    pub fn restart(&mut self) {
        self.swing.restart();
    }

    /// Moves on by `frames` frames without processing them, in constant time.
    ///
    /// The wave and depth end where [`process`](Self::process) with signals of zeros would leave
    /// them, bit for bit, whatever the input. Call it for blocks you skip.
    ///
    /// See [`Tremolo::advance`](crate::Tremolo::advance) for an example of the same call.
    pub fn advance(&mut self, frames: Samples) {
        self.swing.advance(frames);
    }

    /// Returns the processing delay: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long it sounds after its input stops: not at all, whatever `floor` is.
    ///
    /// See [`Tremolo::tail`](crate::Tremolo::tail) for an example of the same call.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Multiplies the block's left and right input by their gains, into its output.
    ///
    /// The rate and depth are moved by `signals` frame by frame. Signals of zeros are the controls
    /// alone, bit for bit. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not stereo, or
    /// [`BlockMismatch::Frames`] if a signal is shorter than the block. Nothing is processed then.
    ///
    /// See [`AutoPan`] for an example.
    pub fn process<F: Float>(
        &mut self,
        signals: AutoPanSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::STEREO, ChannelCount::STEREO)?;
        let frames = block.frames();
        signals.rate.check(frames)?;
        signals.depth.check(frames)?;
        let (input, mut output) = block.split();
        self.swing.run(
            &signals.rate,
            &signals.depth,
            frames,
            gains_of,
            |start, gains| {
                for c in 0..2 {
                    let y = &mut output.plane_mut(c)[start..start + gains.len()];
                    let x = &input.plane(c)[start..start + gains.len()];
                    for ((y, &x), &(left, right)) in y.iter_mut().zip(x).zip(gains) {
                        *y = x * F::from_design(if c == 0 { left } else { right });
                    }
                }
            },
        );
        Ok(())
    }
}

/// The left and right gains at the depth `d` and the wave `u`.
#[inline]
fn gains_of(d: f64, u: f64) -> (f64, f64) {
    pan_gains::<f64>(Pan::clamped(d * u), PanLaw::Sine)
}

impl StatefulProcessor for AutoPan {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.swing.is_ramping()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        true
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::jump_to_target(self);
    }
}

#[cfg(test)]
mod tests;
