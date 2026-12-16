//! [`AutoPan`]: a stereo pair placed between left and right by an LFO.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Hz, Latency, Normalized, Real, SampleRate, Samples, Tail};

/// The controls of an [`AutoPan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoPanControls {
    /// How fast the position sweeps. Read as [`TremoloControls::rate`](crate::TremoloControls::rate)
    /// is.
    pub rate: Hz,
    /// How far the position travels either side of the centre: 0 none, 1 from hard left to hard
    /// right.
    pub depth: Normalized,
}

impl AutoPanControls {
    /// 1 Hz across the whole field.
    pub const DEFAULT: Self = Self {
        rate: Hz::new(1.0),
        depth: Normalized::new(1.0).unwrap(),
    };
}

impl Default for AutoPanControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The `(left, right)` gains of the position `p` in `-1..=1` under the equal-power law:
/// `left = cos(theta)`, `right = sin(theta)` for `theta = pi/4 (1 + p)`, so `left^2 + right^2 = 1`
/// at every position and each side is `sqrt(1/2)`, -3 dB, at the centre.
fn equal_power(p: f64) -> (f64, f64) {
    let theta = core::f64::consts::FRAC_PI_4 * (1.0 + p);
    (<f64 as Real>::cos(theta), <f64 as Real>::sin(theta))
}

/// An auto-pan of a left/right pair: the left channel scaled by `cos(theta)` and the right by
/// `sin(theta)`, for `theta = pi/4 (1 + p)` at the position `p = depth u` of the LFO's wave `u` in
/// `-1..=1` at each frame.
///
/// The two gains' squares sum to 1 at every position (the equal-power law), so a source that is in
/// both channels keeps its power across the sweep, and each side is `sqrt(1/2)`, -3 dB, at the
/// centre. Position -1 is hard left, `(1, 0)`, and 1 is hard right, `(0, 1)`. The wave is
/// [`LfoWave::Sine`] or [`LfoWave::Triangle`], at the centre at the start.
///
/// The law is this crate's own, three lines: `tutti-dsp-spatial` is not a dependency of
/// `tutti-dsp-modulator`.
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
/// use tutti_units::{Hz, Normalized, SampleRate, Samples};
///
/// let controls = AutoPanControls { rate: Hz::new(100.0), depth: Normalized::new(1.0).unwrap() };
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
#[derive(Clone, Copy, Debug)]
pub struct AutoPan {
    sample_rate: SampleRate,
    lfo: Lfo,
    depth: Ramp<f64>,
}

impl AutoPan {
    /// An auto-pan at `sample_rate`, reading `wave` at the rate and depth of `controls`, sounding
    /// whole from the first frame. A depth reached later by [`retarget`](Self::retarget) takes
    /// `steps` frames to arrive.
    #[must_use]
    pub fn new(
        sample_rate: SampleRate,
        wave: LfoWave,
        controls: &AutoPanControls,
        steps: Samples,
    ) -> Self {
        let mut this = Self {
            sample_rate,
            lfo: Lfo::new(wave, controls.rate.finite_or(Hz::ZERO), sample_rate),
            depth: Ramp::new(controls.depth.get()).steps(steps),
        };
        this.retarget(controls);
        this.jump_to_target();
        this
    }

    /// Aims the auto-pan at `controls`: the LFO keeps its phase and runs at the new rate from here,
    /// and the depth moves in a line over the effect's `steps`. Aiming again at a depth that is
    /// already the target leaves the ramp as it is. No allocation.
    pub fn retarget(&mut self, controls: &AutoPanControls) {
        if controls.rate.get().is_finite() {
            self.lfo.retarget(controls.rate, self.sample_rate);
        }
        let to = controls.depth.get();
        if to != self.depth.target() {
            self.depth.retarget(to);
        }
    }

    /// Rests the depth on its target now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.depth.jump_to_target();
    }

    /// Puts the LFO back at the start of its wave, the centre. The depth keeps its target.
    pub fn reset(&mut self) {
        self.lfo.reset();
    }

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the auto-pan sounds after its input stops: not at all, it has no memory.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::None
    }

    /// Scales the left channel of the block's input into the left of its output by the left gain of
    /// each frame, and the right likewise. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not stereo. Nothing is processed then.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::STEREO, ChannelCount::STEREO)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let depth = self.depth.block(frames);
        for c in 0..2 {
            // Each channel walks the same frames from the same phase.
            let mut lfo = self.lfo;
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(input.plane(c)).enumerate() {
                let (left, right) = equal_power(depth.at(i) * lfo.value().get());
                lfo.advance(Samples::new(1));
                *y = x * F::from_design(if c == 0 { left } else { right });
            }
        }
        self.lfo.advance(frames);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
