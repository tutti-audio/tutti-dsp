use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::LfoWave;
use tutti_dsp_spatial::{PanLaw, pan_gains};
use tutti_units::{Bipolar, Db, Hz, Latency, Pan, SampleRate, Samples, Tail};

use crate::lfo_depth::{LfoDepth, glided};

/// The per-frame offsets an [`AutoPan`] adds to its controls, in the audio's float. A control that
/// nothing drives takes a signal of zeros, which leaves the control's value as it is, bit for bit.
/// A signal is at least as long as the frames a call renders: [`process`](AutoPan::process) refuses a
/// shorter one and renders nothing. A frame that is not finite is 0.
#[derive(Clone, Copy, Debug)]
pub struct AutoPanSignals<'a, F> {
    /// The offset of the rate, added by its law to the rate of the controls, frame by frame (an
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves) offset of 1 doubles it). The LFO keeps
    /// its step under half a cycle a frame, either way.
    pub rate: Modulation<'a, F>,
    /// The offset of the depth, added by its law to the ramped depth: the position's travel either side of the centre. The sum is
    /// clamped into `-1..=1`, and the offset is not ramped.
    pub depth: Modulation<'a, F>,
}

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
/// the stream into blocks renders the same bits. An [`AutoPanSignals`] moves the rate and the depth at
/// every frame; the LFO's phase at a frame is the sum of the steps of the frames before it. The auto-pan has no memory, so it has no latency
/// and no tail.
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
/// // A source in both channels: each frame's two gains keep its power.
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

    /// Moves the depth to its target at once, skipping the ramp, and ends the glide of a
    /// [`locate`](Self::locate).
    pub fn jump_to_target(&mut self) {
        self.swing.jump_to_target();
    }

    /// Sets the LFO to `cycles` cycles since the start of its wave, as
    /// [`Lfo::locate`](tutti_dsp_oscillator::Lfo::locate) does, to lock the auto-pan to a position
    /// in a song. The rate and the depth, with its ramp, are left as they are. A `cycles` that is
    /// not finite is ignored.
    ///
    /// **It does not click.** The wave `u` that sets the position glides to the new one: what it
    /// was is kept as an offset from the new wave, which falls in a line to 0 over `n` frames, the
    /// larger of the effect's `steps` and 10 ms. From one frame to the next a gain then moves at
    /// most `pi |d| / (2 n)` (`d` the depth) more than the wave itself moves it, so a sample steps
    /// at most that times the input's peak further. After `n` frames the output is that of the new
    /// position, exactly. [`jump_to_target`](Self::jump_to_target) goes there at once.
    pub fn locate(&mut self, cycles: f64) {
        self.swing.locate(cycles);
    }

    /// Sets the LFO to `cycles` cycles since the start of its wave, as [`locate`](Self::locate)
    /// does, with no glide of its own: the depth's ramp and the glide of an earlier `locate` run
    /// on. A `cycles` that is not finite is ignored.
    ///
    /// For a pan that follows a song: called with the song's position at every frame, the wave
    /// is exactly there, or, after a `locate` across a jump of the song, glides onto it. Where the
    /// position is not the one the LFO has, the gain steps.
    pub fn follow(&mut self, cycles: f64) {
        self.swing.follow(cycles);
    }

    /// Puts the LFO back at the start of its wave, the centre. The depth keeps its target.
    pub fn restart(&mut self) {
        self.swing.restart();
    }

    /// Moves the auto-pan on by `frames` frames without running them, in constant time: the LFO and
    /// the depth ramp are where `frames` frames of [`process`](Self::process) with offsets of 0
    /// would leave them, bit for bit, whatever the input. A node that skips its blocks while it is idle calls this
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
    /// each frame, and the right likewise, the rate and depth of the frame moved by the offsets of
    /// `signals`. Signals of zeros are the controls alone, bit for bit. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not stereo, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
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
        // Offsets of zero move nothing by any law, so the loop that reads no signal gives the same
        // bits, and where the stream is cut changes nothing.
        if !(signals.rate.is_zero(frames) && signals.depth.is_zero(frames)) {
            self.swing.driven(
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
            return Ok(());
        }
        let depth = self.swing.depth.block(frames);
        let glide = self.swing.glide.block(frames);
        for c in 0..2 {
            // Each channel walks the same frames from the same phase.
            let mut lfo = self.swing.lfo;
            let y = output.plane_mut(c);
            for (i, (y, &x)) in y.iter_mut().zip(input.plane(c)).enumerate() {
                let (left, right) = gains_of(
                    depth.value_at(i),
                    glided(lfo.value().get(), glide.value_at(i)),
                );
                lfo.advance(Samples::new(1));
                *y = x * F::from_design(if c == 0 { left } else { right });
            }
        }
        self.swing.lfo.advance(frames);
        Ok(())
    }
}

/// The left and right gains at the depth `d` and the wave `u`.
#[inline]
fn gains_of(d: f64, u: f64) -> (f64, f64) {
    pan_gains::<f64>(Pan::clamped(d * u), PanLaw::Sine)
}

#[cfg(test)]
mod tests;
