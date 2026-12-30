use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::per_frame::{CHUNK, LastOffset};

/// Changes to a [`RingModulator`]'s frequency, one value per frame.
///
/// It is required. A signal of zeros leaves the control exactly as it is. It must be at least as
/// long as the block.
#[derive(Clone, Copy, Debug)]
pub struct RingModulatorSignals<'a, F> {
    /// Added to [`RingModulatorControls::frequency`], in hertz or in octaves
    /// ([`Octaves`](tutti_dsp_interpolation::Offset::Octaves): 1 doubles it). The sum is clamped to
    /// 0 to half the sample rate. A value that is not finite counts as 0.
    pub frequency: Modulation<'a, F>,
}

/// `frequency` as the carrier takes it: in `0..=` half the sample rate, and 0 when it is not
/// finite.
fn domain(frequency: Hz, sample_rate: SampleRate) -> Hz {
    let finite = Hz::finite(frequency.get()).unwrap_or(Hz::ZERO);
    Hz::new(finite.get().clamp(0.0, sample_rate.get() / 2.0))
}

/// The settings of a [`RingModulator`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RingModulatorControls {
    /// The frequency of the tone the input is multiplied by, the *carrier*.
    ///
    /// Below 0 Hz, or not finite, the carrier stands still. Above half the sample rate it runs at
    /// half of it ([`OscillatorStep::new`]).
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

/// Multiplies a sound by a sine tone, for metallic and robot-like sounds.
///
/// All channels use one carrier. For a sine in at `f` and a carrier at `fc`, what comes out is two
/// tones, at `f - fc` and `f + fc`, each at half the loudness. Neither `f` nor `fc` remains. Mixing
/// in the original is up to you.
///
/// # Examples
///
/// A constant 1 comes out as the carrier itself:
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
/// // A carrier of a quarter cycle a frame: 0, 1, 0, -1.
/// assert!((output[1] - 1.0).abs() < 1e-6 && (output[3] + 1.0).abs() < 1e-6);
/// ```
///
/// # Behaviour
///
/// `sin(2 pi f t) sin(2 pi fc t)` is `1/2 cos(2 pi (f - fc) t) - 1/2 cos(2 pi (f + fc) t)` (DAFX,
/// "Modulators and demodulators").
///
/// The carrier's phase starts at 0 and is an exact count, so channels stay in phase and the output
/// does not depend on how the stream is cut into blocks. A new frequency needs no ramp, since the
/// phase carries on. There is no memory, so no latency and no tail.
#[derive(Clone, Debug)]
pub struct RingModulator {
    width: ChannelCount,
    sample_rate: SampleRate,
    carrier: Oscillator,
    frequency: Hz,
}

impl RingModulator {
    /// Creates a ring modulator of `width` channels with the frequency of `controls`, the carrier
    /// at phase 0.
    ///
    /// See [`RingModulator`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes a new frequency, keeping the carrier's phase. This never allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{RingModulator, RingModulatorControls};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let mut ring = RingModulator::new(ChannelCount::MONO, SampleRate::HZ_48000,
    ///     &RingModulatorControls::DEFAULT);
    /// ring.retarget(&RingModulatorControls { frequency: Hz::new(100.0) });
    /// ```
    pub fn retarget(&mut self, controls: &RingModulatorControls) {
        self.frequency = domain(controls.frequency, self.sample_rate);
    }

    /// Puts the carrier back at phase 0. The frequency keeps its target.
    pub fn restart(&mut self) {
        self.carrier.restart();
    }

    /// Moves the carrier on by `frames` frames without processing them, in constant time.
    ///
    /// The phase ends where [`process`](Self::process) with a signal of zeros would leave it, bit
    /// for bit, whatever the input. Call it for blocks you skip.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{RingModulator, RingModulatorControls};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut ring = RingModulator::new(ChannelCount::MONO, SampleRate::HZ_48000,
    ///     &RingModulatorControls::DEFAULT);
    /// ring.advance(Samples::new(48_000));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let step = OscillatorStep::<f64>::new(self.frequency, self.sample_rate);
        self.carrier.advance(step, frames);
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

    /// Multiplies each channel of the block's input by the carrier, into its output.
    ///
    /// The frequency is moved by `signals` frame by frame. A signal of zeros is the controls alone,
    /// bit for bit. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output does not have the modulator's
    /// number of channels, or [`BlockMismatch::Frames`] if the signal is shorter than the block.
    /// Nothing is processed then.
    ///
    /// See [`RingModulator`] for an example.
    pub fn process<F: Float>(
        &mut self,
        signals: RingModulatorSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        signals.frequency.check(block.frames())?;
        let n = block.frames().get();
        let (input, mut output) = block.split();
        let rate = self.sample_rate;
        let base = self.frequency;
        let mut step = OscillatorStep::<F>::new(base, rate);
        let mut last = LastOffset::new();
        let mut carrier = self.carrier;
        // Every channel takes the same carrier, computed once a chunk. An offset of 0 moves
        // nothing by any law: the step is the control's, bit for bit.
        let mut wave = [F::ZERO; CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let end = n.min(start + CHUNK);
            let wave = &mut wave[..end - start];
            for (i, y) in (start..).zip(wave.iter_mut()) {
                if last.moved_to(signals.frequency.offset(i)) {
                    // Below 0 the step stops and above half the sample rate it is half of it.
                    step =
                        OscillatorStep::new(Hz::new(signals.frequency.apply(base.get(), i)), rate);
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
        Ok(())
    }
}

impl StatefulProcessor for RingModulator {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        true
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests;
