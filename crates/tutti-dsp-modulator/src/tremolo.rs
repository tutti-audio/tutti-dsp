use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{Bipolar, Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::lfo_depth::LfoDepth;

/// The controls of a [`Tremolo`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TremoloControls {
    /// How fast the gain swings. A negative rate runs the LFO backwards and a rate that is not
    /// finite is not taken ([`Lfo::retarget`](tutti_dsp_oscillator::Lfo::retarget) holds the step under half a cycle a frame).
    pub rate: Hz,
    /// How far the gain falls below unity: 0 none, 1 down to silence at the wave's trough. A
    /// negative depth swings the other way, down to silence at the wave's peak.
    pub depth: Bipolar,
}

impl TremoloControls {
    /// 5 Hz at half depth.
    pub const DEFAULT: Self = Self {
        rate: Hz::new(5.0),
        depth: Bipolar::new(0.5).unwrap(),
    };
}

impl Default for TremoloControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A tremolo of any width: every channel scaled by one gain `g = 1 - (|d| - d u) / 2` for the depth
/// `d` and the LFO's wave `u` in `-1..=1` at that frame. This is amplitude modulation by a
/// low-frequency oscillator (Udo Zölzer (ed.), *DAFX*, chapter "Modulators and demodulators"). The
/// gain is `1 - |d| / 2` times `1 + a u` for a depth-dependent `a`, so it never passes unity.
///
/// For a positive depth the gain swings between unity, where the wave is at its peak, and `1 - d`,
/// where it is at its trough, so depth 0 passes the input unchanged and depth 1 swings down to
/// silence: `g = 1 - d (1 - u) / 2`. A negative depth swings the other way, `g = 1 - |d| (1 + u) / 2`,
/// unity at the trough. The wave is any [`LfoWave`] (the square and the saws have their jumps
/// band-limited by [`Lfo::value`](tutti_dsp_oscillator::Lfo::value)); the sine and the triangle start at zero, so the first frame has the
/// gain `1 - |d| / 2`. The depth is ramped over the `steps` the tremolo was built with when
/// [`retarget`](Self::retarget) moves it; the LFO is the closed form of its wave at each frame, so
/// any cut of the stream into blocks renders the same bits.
///
/// The tremolo has no memory, so it has no latency and no tail, and a NaN or an infinity in the input
/// is passed on as the frame it is and clears with it. Nothing allocates, in [`new`](Self::new) or in
/// [`process`](Self::process).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_modulator::{Tremolo, TremoloControls};
/// use tutti_dsp_oscillator::LfoWave;
/// use tutti_units::{Bipolar, Hz, SampleRate, Samples};
///
/// let controls = TremoloControls { rate: Hz::new(100.0), depth: Bipolar::new(1.0).unwrap() };
/// let mut tremolo =
///     Tremolo::new(ChannelCount::MONO, SampleRate::HZ_48000, LfoWave::Sine, &controls, Samples::new(32));
/// let input = [1.0f32; 480];
/// let mut output = [0.0f32; 480];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// tremolo.process(&mut block).unwrap();
/// // Full depth: the gain is 1/2 at the start of the wave, 0 at its trough (frame 360) and 1 at
/// // its peak (frame 120).
/// assert!((output[0] - 0.5).abs() < 1e-6);
/// assert!((output[120] - 1.0).abs() < 1e-6);
/// assert!(output[360].abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct Tremolo {
    width: ChannelCount,
    swing: LfoDepth,
}

impl Tremolo {
    /// A tremolo of `width` channels at `sample_rate`, reading `wave` at the rate and depth of
    /// `controls`, with no ramp at the start. A depth set later by [`retarget`](Self::retarget)
    /// takes `steps` frames to arrive.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        wave: LfoWave,
        controls: &TremoloControls,
        steps: Samples,
    ) -> Self {
        Self {
            width,
            swing: LfoDepth::new(sample_rate, wave, controls.rate, controls.depth, steps),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Sets the target to `controls`: the LFO keeps its phase and runs at the new rate from here,
    /// and the depth moves in a line to the new one over the tremolo's `steps`. A depth equal to the
    /// target, and a rate that is not finite, leave the ramp and the rate as they are. No
    /// allocation.
    pub fn retarget(&mut self, controls: &TremoloControls) {
        self.swing.retarget(controls.rate, controls.depth);
    }

    /// Moves the depth to its target at once, skipping the ramp.
    pub fn jump_to_target(&mut self) {
        self.swing.jump_to_target();
    }

    /// Puts the LFO back at the start of its wave. The depth keeps its target.
    pub fn reset(&mut self) {
        self.swing.reset();
    }

    /// Moves the tremolo on by `frames` frames without running them, in constant time: the LFO and
    /// the depth ramp are where `frames` frames of [`process`](Self::process) would leave them,
    /// bit for bit, whatever the input. A node that skips its blocks while it is idle calls this
    /// with the frames it skipped.
    pub fn advance(&mut self, frames: Samples) {
        self.swing.advance(frames);
    }

    /// The processing latency: none, the gain applies to the frame it is computed for.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the tremolo sounds after its input stops: not at all, it has no memory, so no `floor` changes the answer.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Scales channel `c` of the block's input into channel `c` of its output by the gain of each
    /// frame. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the tremolo's width. Nothing is
    /// processed then.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let depth = self.swing.depth.block(frames);
        for c in 0..self.width.count() {
            // Every channel walks the same frames from the same phase.
            let mut lfo = self.swing.lfo;
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(input.plane(c)).enumerate() {
                let d = depth.at(i);
                let gain = 1.0 - (d.abs() - d * lfo.value().get()) * 0.5;
                lfo.advance(Samples::new(1));
                *y = x * F::from_design(gain);
            }
        }
        self.swing.lfo.advance(frames);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
