use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_oscillator::LfoWave;
use tutti_dsp_spatial::{PanLaw, pan_gains};
use tutti_units::{Bipolar, Db, Hz, Latency, Pan, SampleRate, Samples, Tail};

use crate::lfo_depth::LfoDepth;

/// The controls of an [`AutoPan`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AutoPanControls {
    /// How fast the position sweeps. Read as [`TremoloControls::rate`](crate::TremoloControls::rate)
    /// is.
    pub rate: Hz,
    /// How far the position travels either side of the centre: 0 none, 1 from hard left to hard
    /// right. A negative depth sweeps the opposite way.
    pub depth: Bipolar,
}

impl AutoPanControls {
    /// 1 Hz across the whole field.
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

/// An auto-pan: a stereo pair placed between left and right by an LFO. The left channel scaled by
/// `cos(theta)` and the right by `sin(theta)`, for `theta = pi/4 (1 + p)` at the position
/// `p = depth u` of the LFO's wave `u` in `-1..=1` at each frame.
///
/// The gains are [`pan_gains`] under [`PanLaw::Sine`], the equal-power law of `tutti-dsp-spatial`:
/// the MIDI Default Pan Formula (RP-036), `cos` and `sin` of a quarter turn. The two gains' squares sum to 1
/// at every position, so a source that is in both channels keeps its power across the sweep, and each
/// side is `sqrt(1/2)`, -3 dB, at the centre. Position -1 is hard left, `(1, 0)`, and 1 is hard right,
/// `(0, 1)`. The wave is any [`LfoWave`] (the square and the saws have their jumps band-limited by
/// [`Lfo::value`](tutti_dsp_oscillator::Lfo::value)); the sine and the triangle are at the centre at the start.
///
/// Channel 0 is the left and channel 1 the right; the block has two of each. The depth is ramped over
/// the `steps` the effect was built with when [`retarget`](Self::retarget) moves it, and any cut of
/// the stream into blocks renders the same bits. The auto-pan has no memory, so it has no latency
/// and no tail.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_modulator::{AutoPan, AutoPanControls};
/// use tutti_dsp_oscillator::LfoWave;
/// use tutti_units::{Bipolar, Hz, SampleRate, Samples};
///
/// let controls = AutoPanControls { rate: Hz::new(100.0), depth: Bipolar::new(1.0).unwrap() };
/// let mut pan = AutoPan::new(SampleRate::HZ_48000, LfoWave::Sine, &controls, Samples::new(32));
/// // A source in both channels: each frame's two gains keep its power.
/// let input = [1.0f32; 2 * 480];
/// let mut output = [0.0f32; 2 * 480];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// pan.process(&mut block).unwrap();
/// let (left, right) = output.split_at(480);
/// assert!((left[7] * left[7] + right[7] * right[7] - 1.0).abs() < 1e-6);
/// // A quarter of a cycle in, the position is hard right.
/// assert!(left[120].abs() < 1e-6 && (right[120] - 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct AutoPan {
    swing: LfoDepth,
}

impl AutoPan {
    /// An auto-pan at `sample_rate`, reading `wave` at the rate and depth of `controls`, with no
    /// ramp at the start. A depth set later by [`retarget`](Self::retarget) takes `steps` frames to
    /// arrive.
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

    /// Sets the target to `controls`: the LFO keeps its phase and runs at the new rate from here,
    /// and the depth moves in a line to the new one over the effect's `steps`. A depth equal to the
    /// target, and a rate that is not finite, leave the ramp and the rate as they are. No
    /// allocation.
    pub fn retarget(&mut self, controls: &AutoPanControls) {
        self.swing.retarget(controls.rate, controls.depth);
    }

    /// Moves the depth to its target at once, skipping the ramp.
    pub fn jump_to_target(&mut self) {
        self.swing.jump_to_target();
    }

    /// Puts the LFO back at the start of its wave, the centre. The depth keeps its target.
    pub fn reset(&mut self) {
        self.swing.reset();
    }

    /// Moves the auto-pan on by `frames` frames without running them, in constant time: the LFO and
    /// the depth ramp are where `frames` frames of [`process`](Self::process) would leave them,
    /// bit for bit, whatever the input. A node that skips its blocks while it is idle calls this
    /// with the frames it skipped.
    pub fn advance(&mut self, frames: Samples) {
        self.swing.advance(frames);
    }

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the auto-pan sounds after its input stops: not at all, it has no memory, so no `floor` changes the answer.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Scales the left channel of the block's input into the left of its output by the left gain of
    /// each frame, and the right likewise. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not stereo. Nothing is processed then.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::STEREO, ChannelCount::STEREO)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let depth = self.swing.depth.block(frames);
        for c in 0..2 {
            // Each channel walks the same frames from the same phase.
            let mut lfo = self.swing.lfo;
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(input.plane(c)).enumerate() {
                let position = Pan::clamped(depth.at(i) * lfo.value().get());
                let (left, right) = pan_gains::<f64>(position, PanLaw::Sine);
                lfo.advance(Samples::new(1));
                *y = x * F::from_design(if c == 0 { left } else { right });
            }
        }
        self.swing.lfo.advance(frames);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
