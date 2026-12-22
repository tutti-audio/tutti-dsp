use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::per_frame::{CHUNK, LastOffset};

/// The per-frame offsets a [`RingModulator`] adds to its controls, in the audio's float. A control
/// that nothing drives takes a signal of zeros, which leaves the control's value as it is, bit for
/// bit. A signal is at least as long as the frames a call renders:
/// [`process`](RingModulator::process) refuses a shorter one and renders nothing.
#[derive(Clone, Copy, Debug)]
pub struct RingModulatorSignals<'a, F> {
    /// The offset of the carrier's frequency, added by its law to the frequency of the controls,
    /// frame by frame (an [`Octaves`](tutti_dsp_interpolation::Offset::Octaves) offset of 1 doubles
    /// it). The sum is clamped into `0..=` half the sample rate. A frame that is not finite is 0.
    pub frequency: Modulation<'a, F>,
}

/// `frequency` as the carrier takes it: in `0..=` half the sample rate, and 0 when it is not finite.
fn domain(frequency: Hz, sample_rate: SampleRate) -> Hz {
    let finite = Hz::finite(frequency.get()).unwrap_or(Hz::ZERO);
    Hz::new(finite.get().clamp(0.0, sample_rate.get() / 2.0))
}

/// The controls of a [`RingModulator`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RingModulatorControls {
    /// The carrier's frequency. Below 0 Hz, or not finite, the carrier's phase holds; above half the
    /// sample rate it runs at half the sample rate ([`OscillatorStep::new`]).
    pub frequency: Hz,
}

impl RingModulatorControls {
    /// A 440 Hz carrier.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
    };
}

impl Default for RingModulatorControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A ring modulator of any width: every channel multiplied by one sine carrier `sin(2 pi fc n / fs)`
/// (DAFX, "Modulators and demodulators").
///
/// For a sine in at `f` the output is `sin(2 pi f n / fs) sin(2 pi fc n / fs)`, which is
/// `1/2 cos(2 pi (f - fc) n / fs) - 1/2 cos(2 pi (f + fc) n / fs)`: the sum and the difference
/// frequencies, each at half the input's amplitude, with neither the carrier nor the input in the
/// output. A dry/wet mix is the caller's.
///
/// The carrier's phase is an exact integer count that starts at 0 and is shared by the channels, so
/// they stay in phase and any cut of the stream into blocks renders the same bits. A change of the
/// frequency bends the phase's slope and never jumps it, so it needs no ramp. The modulator has no
/// memory, so it has no latency and no tail.
///
/// A [`RingModulatorSignals`] moves the frequency at every frame; the carrier's phase at a frame is
/// the sum of the steps of the frames before it.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_modulator::{RingModulator, RingModulatorControls, RingModulatorSignals};
/// use tutti_units::{Hz, SampleRate};
///
/// let controls = RingModulatorControls { frequency: Hz::new(12_000.0) };
/// let mut ring = RingModulator::new(ChannelCount::MONO, SampleRate::HZ_48000, &controls);
/// let input = [1.0f32; 4];
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// let zeros = [0.0f32; 4];
/// let frequency = Modulation { law: Offset::Octaves, frames: &zeros };
/// ring.process(RingModulatorSignals { frequency }, &mut block).unwrap();
/// // The carrier of a quarter cycle a frame: 0, 1, 0, -1.
/// assert!((output[1] - 1.0).abs() < 1e-6 && (output[3] + 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct RingModulator {
    width: ChannelCount,
    sample_rate: SampleRate,
    carrier: Oscillator,
    frequency: Hz,
}

impl RingModulator {
    /// A modulator of `width` channels at `sample_rate`, with the frequency of `controls`, the
    /// carrier at phase 0.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        controls: &RingModulatorControls,
    ) -> Self {
        Self {
            width,
            sample_rate,
            carrier: Oscillator::new(OscillatorWave::Sine),
            frequency: domain(controls.frequency, sample_rate),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes `controls`; the carrier's phase is kept. Allocates nothing.
    pub fn retarget(&mut self, controls: &RingModulatorControls) {
        self.frequency = domain(controls.frequency, self.sample_rate);
    }

    /// Puts the carrier back at phase 0. The frequency keeps its target.
    pub fn restart(&mut self) {
        self.carrier.restart();
    }

    /// Moves the carrier on by `frames` frames without running them, in constant time: its phase is
    /// where `frames` frames of [`process`](Self::process) at the current frequency and offsets of 0
    /// would leave it, bit for bit, whatever the input. A node that skips its blocks while it is idle calls this with
    /// the frames it skipped.
    pub fn advance(&mut self, frames: Samples) {
        let step = OscillatorStep::<f64>::new(self.frequency, self.sample_rate);
        self.carrier.advance(step, frames);
    }

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the modulator sounds after its input stops: not at all, it has no memory, so no `floor` changes the answer.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Multiplies channel `c` of the block's input by the carrier into channel `c` of its output,
    /// every channel on the one carrier, its frequency at each frame moved by the offset of
    /// `signals`. A signal of zeros is the controls alone, bit for bit. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the modulator's width, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
    pub fn process<F: Float>(
        &mut self,
        signals: RingModulatorSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        signals.frequency.check(frames)?;
        // Offsets of zero move nothing by any law, so the loop that reads no signal gives the same
        // bits, and where the stream is cut changes nothing.
        if !signals.frequency.is_zero(frames) {
            self.run_offsets(signals.frequency, block);
            return Ok(());
        }
        let (input, mut output) = block.split();
        let step = OscillatorStep::<F>::new(self.frequency, self.sample_rate);
        let start = self.carrier;
        let mut end = start;
        for c in 0..self.width.count() {
            let mut carrier = start;
            let y = output.plane_mut(c);
            for (y, &x) in y.iter_mut().zip(input.plane(c)) {
                *y = x * carrier.tick(step);
            }
            end = carrier;
        }
        // Every channel walked the same frames from the same phase; with no channel the carrier
        // still advances by the block.
        if self.width.count() == 0 {
            for _ in 0..frames.get() {
                let _ = end.tick(step);
            }
        }
        self.carrier = end;
        Ok(())
    }

    /// The block with a step of its own at each frame.
    fn run_offsets<F: Float>(&mut self, frequency: Modulation<'_, F>, block: &mut Block<'_, F>) {
        let n = block.frames().get();
        let (input, mut output) = block.split();
        let rate = self.sample_rate;
        let base = self.frequency;
        let mut step = OscillatorStep::<F>::new(base, rate);
        let mut last = LastOffset::new();
        let mut carrier = self.carrier;
        let mut wave = [F::ZERO; CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let end = n.min(start + CHUNK);
            let wave = &mut wave[..end - start];
            for (i, y) in (start..).zip(wave.iter_mut()) {
                if last.moved_to(frequency.offset(i)) {
                    // Below 0 the step stops and above half the sample rate it is half of it.
                    step = OscillatorStep::new(Hz::new(frequency.apply(base.get(), i)), rate);
                }
                *y = carrier.tick(step);
            }
            for c in 0..self.width.count() {
                let y = &mut output.plane_mut(c)[start..end];
                for ((y, &x), &s) in y.iter_mut().zip(&input.plane(c)[start..end]).zip(&*wave) {
                    *y = x * s;
                }
            }
        }
        self.carrier = carrier;
    }
}

#[cfg(test)]
mod tests;
