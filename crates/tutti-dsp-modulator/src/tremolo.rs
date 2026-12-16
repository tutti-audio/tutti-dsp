//! [`Tremolo`]: the input scaled by a gain an LFO moves.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Bipolar, Hz, Latency, SampleRate, Samples, Tail};

/// The controls of a [`Tremolo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TremoloControls {
    /// How fast the gain swings. A negative rate runs the LFO backwards and a rate that is not
    /// finite is not taken ([`Lfo::retarget`] holds the step under half a cycle a frame).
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
/// `d` and the LFO's wave `u` in `-1..=1` at that frame. This is amplitude modulation by an LFO
/// (Udo Zolzer (ed.), *DAFX*, chapter "Modulators and demodulators", which names the tremolo as an
/// amplitude modulation); the gain form is the old tremolo's own, which the chapter's text was not
/// read to confirm. It is `(1 - |d| / 2)` times `1 + a u` for a depth-dependent `a`, so the gain
/// never passes unity.
///
/// For a positive depth the gain swings between unity, where the wave is at its peak, and `1 - d`,
/// where it is at its trough, so depth 0 passes the input unchanged and depth 1 swings down to
/// silence: `g = 1 - d (1 - u) / 2`. A negative depth swings the other way, `g = 1 - |d| (1 + u) / 2`,
/// unity at the trough. The wave is any [`LfoWave`] (the square and the saws have their jumps
/// band-limited by [`Lfo::value`]); the sine and the triangle start at zero, so the first frame has the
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
#[derive(Clone, Copy, Debug)]
pub struct Tremolo {
    width: ChannelCount,
    sample_rate: SampleRate,
    lfo: Lfo,
    depth: Ramp<f64>,
}

impl Tremolo {
    /// A tremolo of `width` channels at `sample_rate`, reading `wave` at the rate and depth of
    /// `controls`, sounding whole from the first frame. A depth reached later by
    /// [`retarget`](Self::retarget) takes `steps` frames to arrive.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        wave: LfoWave,
        controls: &TremoloControls,
        steps: Samples,
    ) -> Self {
        let mut this = Self {
            width,
            sample_rate,
            lfo: Lfo::new(wave, controls.rate.finite_or(Hz::ZERO), sample_rate),
            depth: Ramp::new(controls.depth.get()).steps(steps),
        };
        this.retarget(controls);
        this.jump_to_target();
        this
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Aims the tremolo at `controls`: the LFO keeps its phase and runs at the new rate from here,
    /// and the depth moves in a line over the tremolo's `steps`. Aiming again at a depth that is
    /// already the target leaves the ramp as it is. No allocation.
    pub fn retarget(&mut self, controls: &TremoloControls) {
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

    /// Puts the LFO back at the start of its wave. The depth keeps its target.
    pub fn reset(&mut self) {
        self.lfo.reset();
    }

    /// The processing latency: none, the gain applies to the frame it is computed for.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the tremolo sounds after its input stops: not at all, it has no memory.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::None
    }

    /// Scales channel `c` of the block's input into channel `c` of its output by the gain of each
    /// frame. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the tremolo's width. Nothing is
    /// processed then.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let depth = self.depth.block(frames);
        for c in 0..self.width.count() {
            // Every channel walks the same frames from the same phase.
            let mut lfo = self.lfo;
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(input.plane(c)).enumerate() {
                let d = depth.at(i);
                let gain = 1.0 - (d.abs() - d * lfo.value().get()) * 0.5;
                lfo.advance(Samples::new(1));
                *y = x * F::from_design(gain);
            }
        }
        self.lfo.advance(frames);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
