use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::LfoWave;
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Bipolar, Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::lfo_depth::LfoDepth;

/// Changes to a [`Tremolo`]'s rate and depth, one value per frame.
///
/// Both are required. A signal of zeros leaves the control exactly as it is. A signal must be at
/// least as long as the block. A value that is not finite counts as 0.
#[derive(Clone, Copy, Debug)]
pub struct TremoloSignals<'a, F> {
    /// Added to [`TremoloControls::rate`], in hertz or in octaves
    /// ([`Octaves`](tutti_dsp_interpolation::Offset::Octaves): 1 doubles it). The LFO's rate is
    /// kept under half the sample rate either way.
    pub rate: Modulation<'a, F>,
    /// Added to the depth. The sum is clamped to `-1..=1`, and this value is not ramped.
    pub depth: Modulation<'a, F>,
}

/// The settings of a [`Tremolo`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TremoloControls {
    /// How fast the volume swings.
    ///
    /// A negative rate runs the wave backwards. One that is not finite is not taken. The rate is
    /// kept under half the sample rate ([`Lfo::retarget`](tutti_dsp_oscillator::Lfo::retarget)).
    pub rate: Hz,
    /// How far the volume drops: 0 not at all, 1 to silence at the wave's lowest point.
    ///
    /// A negative depth swings the other way, to silence at the wave's highest point.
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

/// Makes the volume rise and fall, on any number of channels.
///
/// Every channel is multiplied by one *gain* (volume factor) that a slow wave moves. The gain never
/// goes above 1.
///
/// # Examples
///
/// At full depth the gain goes from silence to unchanged:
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
/// // The gain is 1/2 at the start of the wave, 0 at its trough (frame 360) and 1 at its peak (120).
/// assert!((output[0] - 0.5).abs() < 1e-6);
/// assert!((output[120] - 1.0).abs() < 1e-6);
/// assert!(output[360].abs() < 1e-6);
/// ```
///
/// # The gain
///
/// For a depth `d` and the wave's value `u`, from -1 to 1, the gain is `g = 1 - (|d| - d u) / 2`.
/// For a positive depth that is `1 - d (1 - u) / 2`: unchanged at the wave's peak and `1 - d` at
/// its trough. For a negative depth it is `1 - |d| (1 + u) / 2`.
///
/// The wave is any [`LfoWave`]; the jumps of the square and saws are smoothed
/// ([`Lfo::value`](tutti_dsp_oscillator::Lfo::value)). The sine and triangle start at zero, so the
/// first frame has the gain `1 - |d| / 2`.
///
/// This is amplitude modulation by a low-frequency oscillator: Udo Zölzer (ed.), *DAFX*, chapter
/// "Modulators and demodulators".
///
/// # Behaviour
///
/// A new depth is ramped over the `steps` given to [`new`](Self::new). The output does not depend
/// on how the stream is cut into blocks. There is no memory, so no latency and no tail, and a NaN
/// or an infinity in the input affects only its own frame. Nothing allocates.
#[derive(Clone, Debug)]
pub struct Tremolo {
    width: ChannelCount,
    swing: LfoDepth,
}

impl Tremolo {
    /// Creates a tremolo of `width` channels, reading `wave` at the rate and depth of `controls`.
    ///
    /// It starts at that depth with no ramp. A depth set later by [`retarget`](Self::retarget)
    /// takes `steps` frames to arrive.
    ///
    /// See [`Tremolo`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes new settings: the wave runs at the new rate from where it is, and the depth moves to
    /// the new one over the `steps`.
    ///
    /// A depth equal to the current target, or a rate that is not finite, changes nothing. This
    /// never allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{Tremolo, TremoloControls};
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::{Bipolar, Hz, SampleRate, Samples};
    ///
    /// let mut tremolo = Tremolo::new(ChannelCount::MONO, SampleRate::HZ_48000, LfoWave::Sine,
    ///     &TremoloControls::DEFAULT, Samples::new(240));
    /// tremolo.retarget(&TremoloControls { rate: Hz::new(8.0), depth: Bipolar::new(1.0).unwrap() });
    /// tremolo.jump_to_target(); // without the ramp
    /// ```
    pub fn retarget(&mut self, controls: &TremoloControls) {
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
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{Tremolo, TremoloControls};
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut tremolo = Tremolo::new(ChannelCount::MONO, SampleRate::HZ_48000, LfoWave::Sine,
    ///     &TremoloControls::DEFAULT, Samples::new(240));
    /// tremolo.locate(12.5); // the song moved to 12 and a half cycles
    /// ```
    ///
    /// # The glide
    ///
    /// The old value of the wave is kept as an offset from the new wave, which falls in a straight
    /// line to 0. Each frame the gain then moves at most `|d| / n` more than the wave itself moves
    /// it (`d` the depth). After `n` frames the output is exactly that of the new position.
    /// [`jump_to_target`](Self::jump_to_target) goes there at once.
    pub fn locate(&mut self, cycles: f64) {
        self.swing.locate(cycles);
    }

    /// Puts the wave at `cycles` cycles from its start, without a new glide.
    ///
    /// For a tremolo that follows a song: call it with the song's position every frame. The wave is
    /// then exactly there, or, after a [`locate`](Self::locate) across a jump of the song, glides
    /// onto it. Where the position is not where the wave was, the gain steps. A value that is not
    /// finite is ignored.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{Tremolo, TremoloControls};
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut tremolo = Tremolo::new(ChannelCount::MONO, SampleRate::HZ_48000, LfoWave::Sine,
    ///     &TremoloControls::DEFAULT, Samples::new(240));
    /// tremolo.follow(3.25);
    /// ```
    pub fn follow(&mut self, cycles: f64) {
        self.swing.follow(cycles);
    }

    /// Puts the wave back at its start. The depth keeps its target.
    pub fn restart(&mut self) {
        self.swing.restart();
    }

    /// Moves on by `frames` frames without processing them, in constant time.
    ///
    /// The wave and depth end where [`process`](Self::process) with signals of zeros would leave
    /// them, bit for bit, whatever the input. Call it for blocks you skip.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{Tremolo, TremoloControls};
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut tremolo = Tremolo::new(ChannelCount::MONO, SampleRate::HZ_48000, LfoWave::Sine,
    ///     &TremoloControls::DEFAULT, Samples::new(240));
    /// tremolo.advance(Samples::new(48_000));
    /// ```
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
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{Tremolo, TremoloControls};
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::{Db, SampleRate, Samples, Tail};
    ///
    /// let tremolo = Tremolo::new(ChannelCount::MONO, SampleRate::HZ_48000, LfoWave::Sine,
    ///     &TremoloControls::DEFAULT, Samples::new(240));
    /// assert_eq!(tremolo.tail(Db::new(-60.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Multiplies each channel of the block's input by the gain, into its output.
    ///
    /// The rate and depth are moved by `signals` frame by frame. Signals of zeros are the controls
    /// alone, bit for bit. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output does not have the tremolo's number
    /// of channels, or [`BlockMismatch::Frames`] if a signal is shorter than the block. Nothing is
    /// processed then.
    ///
    /// See [`Tremolo`] for an example.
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
        let width = self.width.count();
        self.swing.run(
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
        Ok(())
    }
}

/// The gain at the depth `d` and the wave `u`.
#[inline]
fn gain_of(d: f64, u: f64) -> f64 {
    1.0 - (d.abs() - d * u) * 0.5
}

/// A tremolo keeps nothing it has heard, so it is always at rest. [`reset`] ends its glides and
/// leaves the wave where it is; [`Tremolo::restart`] is what goes back to the start of the wave.
///
/// [`reset`]: StatefulProcessor::reset
impl StatefulProcessor for Tremolo {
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
