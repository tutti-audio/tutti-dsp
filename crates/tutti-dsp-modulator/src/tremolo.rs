use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{Bipolar, Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::lfo_depth::{LfoDepth, glided};

/// The per-frame offsets a [`Tremolo`] adds to its controls, in the audio's float. A control that
/// nothing drives takes a signal of zeros, which leaves the control's value as it is, bit for bit.
/// A signal is at least as long as the frames a call renders: [`process`](Tremolo::process) refuses a
/// shorter one and renders nothing. A frame that is not finite is 0.
#[derive(Clone, Copy, Debug)]
pub struct TremoloSignals<'a, F> {
    /// The offset of the rate, added by its law to the rate of the controls, frame by frame (an
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves) offset of 1 doubles it). The LFO keeps
    /// its step under half a cycle a frame, either way.
    pub rate: Modulation<'a, F>,
    /// The offset of the depth, added by its law to the ramped depth: the gain's fall below unity. The sum is
    /// clamped into `-1..=1`, and the offset is not ramped.
    pub depth: Modulation<'a, F>,
}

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
/// is passed on as the frame it is and clears with it. A [`TremoloSignals`] moves the rate and the
/// depth at every frame; the LFO's phase at a frame is the sum of the steps of the frames before it. Nothing allocates, in [`new`](Self::new) or in
/// [`process`](Self::process).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_modulator::{Tremolo, TremoloControls, TremoloSignals};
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
/// let zeros = [0.0f32; 480];
/// let rate = Modulation { law: Offset::Octaves, frames: &zeros };
/// let depth = Modulation { law: Offset::Linear, frames: &zeros };
/// tremolo.process(TremoloSignals { rate, depth }, &mut block).unwrap();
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

    /// Moves the depth to its target at once, skipping the ramp, and ends the glide of a
    /// [`locate`](Self::locate).
    pub fn jump_to_target(&mut self) {
        self.swing.jump_to_target();
    }

    /// Sets the LFO to `cycles` cycles since the start of its wave, as
    /// [`Lfo::locate`](tutti_dsp_oscillator::Lfo::locate) does, to lock the tremolo to a position
    /// in a song. The rate and the depth, with its ramp, are left as they are. A `cycles` that is
    /// not finite is ignored.
    ///
    /// **It does not click.** The wave `u` that sets the gain glides to the new position: what it
    /// was is kept as an offset from the new wave, which falls in a line to 0 over `n` frames, the
    /// larger of the tremolo's `steps` and 10 ms. From one frame to the next the gain then moves at
    /// most `|d| / n` (`d` the depth) more than the wave itself moves it, so a sample steps at most
    /// that times the input's peak further. After `n` frames the output is that of the new
    /// position, exactly. [`jump_to_target`](Self::jump_to_target) goes there at once.
    pub fn locate(&mut self, cycles: f64) {
        self.swing.locate(cycles);
    }

    /// Sets the LFO to `cycles` cycles since the start of its wave, as [`locate`](Self::locate)
    /// does, with no glide of its own: the depth's ramp and the glide of an earlier `locate` run
    /// on. A `cycles` that is not finite is ignored.
    ///
    /// For a tremolo that follows a song: called with the song's position at every frame, the wave
    /// is exactly there, or, after a `locate` across a jump of the song, glides onto it. Where the
    /// position is not the one the LFO has, the gain steps.
    pub fn follow(&mut self, cycles: f64) {
        self.swing.follow(cycles);
    }

    /// Puts the LFO back at the start of its wave. The depth keeps its target.
    pub fn restart(&mut self) {
        self.swing.restart();
    }

    /// Moves the tremolo on by `frames` frames without running them, in constant time: the LFO and
    /// the depth ramp are where `frames` frames of [`process`](Self::process) with offsets of 0
    /// would leave them, bit for bit, whatever the input. A node that skips its blocks while it is idle calls this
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
    /// frame, its rate and depth moved by the offsets of `signals`. Signals of zeros are the
    /// controls alone, bit for bit. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the tremolo's width, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
    pub fn process<F: Float>(
        &mut self,
        signals: TremoloSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        signals.rate.check(frames)?;
        signals.depth.check(frames)?;
        let (input, mut output) = block.split();
        // Offsets of zero move nothing by any law, so the loop that reads no signal gives the same
        // bits, and where the stream is cut changes nothing.
        if !(signals.rate.is_zero(frames) && signals.depth.is_zero(frames)) {
            let width = self.width.count();
            self.swing.driven(
                &signals.rate,
                &signals.depth,
                frames,
                gain_of,
                |start, gains| {
                    for c in 0..width {
                        let y = &mut output.plane_mut(c)[start..start + gains.len()];
                        let x = &input.plane(c)[start..start + gains.len()];
                        for ((y, &x), &gain) in y.iter_mut().zip(x).zip(gains) {
                            *y = x * F::from_design(gain);
                        }
                    }
                },
            );
            return Ok(());
        }
        let depth = self.swing.depth.block(frames);
        let glide = self.swing.glide.block(frames);
        for c in 0..self.width.count() {
            // Every channel walks the same frames from the same phase.
            let mut lfo = self.swing.lfo;
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(input.plane(c)).enumerate() {
                let d = depth.value_at(i);
                let gain = gain_of(d, glided(lfo.value().get(), glide.value_at(i)));
                lfo.advance(Samples::new(1));
                *y = x * F::from_design(gain);
            }
        }
        self.swing.lfo.advance(frames);
        Ok(())
    }
}

/// The gain at the depth `d` and the wave `u`.
#[inline]
fn gain_of(d: f64, u: f64) -> f64 {
    1.0 - (d.abs() - d * u) * 0.5
}

#[cfg(test)]
mod tests;
