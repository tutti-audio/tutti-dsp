use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Ramp, Steps};
use tutti_units::{Db, Drive, Latency, Samples, Tail};

use crate::NonFiniteControl;
use crate::Waveshape;
use crate::curve::{Guard, History};
use crate::waveshape::{Antialiasing, Form};

/// The frames a pass over a block takes at a time: the hardness of a stretch is kept in a stack
/// array.
const CHUNK: usize = 64;

/// The settings of a [`Waveshaper`]: only the drive.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveshaperControls {
    /// The gain into the curve, or for a staircase the steps per unit.
    ///
    /// A finite value outside [`MIN_DRIVE`](WaveshaperControls::MIN_DRIVE) to
    /// [`MAX_DRIVE`](WaveshaperControls::MAX_DRIVE) is read as the nearer end, and a staircase's as
    /// at least 1. A value that is not finite is refused by [`Waveshaper::retarget`].
    pub drive: Drive,
}

impl WaveshaperControls {
    /// The lowest drive: 0, which maps every sample to the curve's value at 0.
    pub const MIN_DRIVE: Drive = Drive::new(0.0);
    /// The highest drive: a quarter of the largest `f32`, about `8.5e37`.
    ///
    /// Past it, a curve's arithmetic can overflow in `f32` and turn a silent sample into NaN.
    pub const MAX_DRIVE: Drive = Drive::new(f32::MAX as f64 / 4.0);
    /// Unity drive, which a new waveshaper starts at.
    pub const DEFAULT: Self = Self {
        drive: Drive::UNITY,
    };

    /// Returns settings with `drive` moved into range, and unity for a NaN.
    ///
    /// Use it for a drive that arrives every frame, where there is nobody to return an error to. An
    /// infinity goes to the end on its side.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_nonlinear::WaveshaperControls;
    /// use tutti_units::Drive;
    ///
    /// assert_eq!(WaveshaperControls::clamped(Drive::new(-1.0)).drive, WaveshaperControls::MIN_DRIVE);
    /// assert_eq!(WaveshaperControls::clamped(Drive::new(f64::NAN)), WaveshaperControls::DEFAULT);
    /// ```
    #[must_use]
    pub fn clamped(drive: Drive) -> Self {
        let raw = drive.get();
        if raw.is_nan() {
            return Self::DEFAULT;
        }
        Self {
            drive: Drive::new(raw.clamp(Self::MIN_DRIVE.get(), Self::MAX_DRIVE.get())),
        }
    }
}

impl Default for WaveshaperControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Adds warmth or distortion by bending every sample through a [`Curve`](crate::Curve).
///
/// The *drive* is a gain into the curve. At low drive, or with a quiet signal, little changes.
/// Louder peaks are squashed more, which is heard as warmth and then as distortion. Every channel
/// is shaped on its own with the same curve and drive.
///
/// # Examples
///
/// A stereo `tanh` shaper at drive 3:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
/// use tutti_units::{Drive, Samples};
///
/// let mut shaper = Waveshaper::<f32>::new(
///     ChannelCount::STEREO,
///     Waveshape::new(Curve::Tanh),
///     Samples::new(240), // a new drive glides over 240 frames
/// );
/// shaper.retarget(&WaveshaperControls { drive: Drive::new(3.0) }).unwrap();
/// shaper.jump_to_target(); // no glide before the first block
///
/// let input = [0.5f32; 2 * 8]; // the left plane, then the right
/// let mut output = [0.0f32; 2 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// shaper.process(None, &mut block).unwrap();
/// assert!((output[0] - 1.5f32.tanh()).abs() < 1e-6);
/// ```
///
/// # Changing the drive
///
/// The drive glides to a new value in a straight line over the `steps` given to
/// [`new`](Self::new). The result does not depend on how the sound is cut into blocks. To change it
/// sample by sample, pass a signal to [`process`](Self::process).
///
/// The drive scales the current input and the kept ones alike, so changing it does not click.
///
/// # Aliasing, latency and tail
///
/// Distortion makes high harmonics that can fold back as false tones (*aliasing*). Pick a
/// [`Waveshape`] with [antialiasing](crate::Antialiasing), or run at a higher rate with an
/// [`Oversampler`](tutti_dsp_fir::Oversampler). With antialiasing on, the shaper keeps the last
/// inputs and has a little [`latency`](Self::latency) and [`tail`](Self::tail).
///
/// # Bad input
///
/// A NaN or infinite input comes out as it is at its own frame. The one or two frames after it act
/// as if the input before had been 0. After a block that contained one, the channel starts from
/// rest.
///
/// Only [`new`](Self::new) and cloning allocate.
#[derive(Clone, Debug)]
pub struct Waveshaper<F: Float> {
    shape: Waveshape,
    drive: Ramp<F>,
    /// The frames a drive takes to arrive.
    steps: Samples,
    /// Each channel's last two inputs before the drive, newest first.
    history: Box<[History<F>]>,
    /// The closeness at which a quotient with no conditioned form takes its limit.
    guard: Guard<F>,
}

impl<F: Float> Waveshaper<F> {
    /// Creates a waveshaper of `width` channels of `shape` at unity drive.
    ///
    /// A new drive glides over `steps` frames. It allocates, so do not call it from the audio
    /// thread.
    ///
    /// See [`Waveshaper`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, shape: Waveshape, steps: Samples) -> Self {
        Self {
            shape,
            drive: Ramp::new(F::from_unit(WaveshaperControls::DEFAULT.drive)).with_steps(steps),
            steps,
            history: (0..width.count()).map(|_| History::REST).collect(),
            guard: Guard::new(),
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.history.len())
    }

    /// Returns the curve and order of antialiasing.
    #[must_use]
    pub fn shape(&self) -> Waveshape {
        self.shape
    }

    /// Changes the drive, which glides to its new value.
    ///
    /// Sending the same value again does not restart the glide. It does not allocate.
    /// [`retarget_clamped`](Self::retarget_clamped) moves a bad value into range instead.
    ///
    /// # Errors
    ///
    /// Returns [`NonFiniteControl`] if the drive is NaN or infinite, and nothing changes. Any
    /// finite drive is taken: one under [`MIN_DRIVE`](WaveshaperControls::MIN_DRIVE) is read as
    /// `MIN_DRIVE`, though the glide runs toward it, and one past
    /// [`MAX_DRIVE`](WaveshaperControls::MAX_DRIVE) in size is cut to that.
    ///
    /// See [`Waveshaper`] for an example.
    pub fn retarget(&mut self, controls: &WaveshaperControls) -> Result<(), NonFiniteControl> {
        NonFiniteControl::check("drive", controls.drive.get())?;
        self.retarget_clamped(controls);
        Ok(())
    }

    /// Changes the drive and refuses nothing.
    ///
    /// A NaN reads as unity and an infinity as the end on its side. A drive that
    /// [`retarget`](Self::retarget) accepts acts as it does there. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
    /// # use tutti_units::{Drive, Samples};
    /// # let mut shaper = Waveshaper::<f32>::new(ChannelCount::MONO, Waveshape::new(Curve::Tanh), Samples::new(240));
    /// shaper.retarget_clamped(&WaveshaperControls { drive: Drive::new(f64::INFINITY) });
    /// ```
    pub fn retarget_clamped(&mut self, controls: &WaveshaperControls) {
        let max = WaveshaperControls::MAX_DRIVE.get();
        let raw = controls.drive.get();
        let drive = if raw.is_nan() {
            WaveshaperControls::DEFAULT.drive
        } else {
            Drive::new(raw.clamp(-max, max))
        };
        self.drive
            .retarget_by(F::from_unit(drive), Steps::Fixed(self.steps));
    }

    /// Sets the drive to its new value at once, without the glide.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so the first block does not glide from
    /// the default.
    pub fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
    }

    /// Forgets the past inputs. The drive keeps its setting, and a glide ends at it.
    pub fn reset(&mut self) {
        self.drive.jump_to_target();
        for history in &mut self.history {
            history.clear();
        }
    }

    /// Returns the delay of the antialiasing, in frames of the rate the shaper runs at.
    ///
    /// See [`Antialiasing::latency`](crate::Antialiasing::latency) for an example.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.shape.antialiasing().latency(None)
    }

    /// Returns how long the shaper rings after its input stops, in frames of the rate it runs at.
    ///
    /// A shaper with no antialiasing has no tail.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        self.shape.antialiasing().tail(None)
    }

    /// Turns the block's input into its output, each channel through the curve.
    ///
    /// Pass `None` to use the gliding drive. Pass `Some` with one drive per frame to move it sample
    /// by sample. A frame that is not finite reads the drive the glide has at that frame. It does
    /// not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the waveshaper's width, or
    /// [`BlockMismatch::Frames`] if `drive` is shorter than the block. Nothing is processed then.
    ///
    /// # Examples
    ///
    /// A drive that rises across the block:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper};
    /// use tutti_units::Samples;
    ///
    /// let mut shaper =
    ///     Waveshaper::<f32>::new(ChannelCount::MONO, Waveshape::new(Curve::HardClip), Samples::new(16));
    /// let input = [0.5f32; 3];
    /// let mut output = [0.0f32; 3];
    /// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    /// shaper.process(Some(&[1.0, 2.0, 4.0]), &mut block).unwrap();
    /// assert_eq!(output, [0.5, 1.0, 1.0]);
    /// ```
    pub fn process(
        &mut self,
        drive: Option<&[F]>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        if let Some(signal) = drive
            && signal.len() < frames.get()
        {
            return Err(BlockMismatch::Frames {
                expected: frames,
                found: Samples::new(signal.len()),
            });
        }
        let (input, mut output) = block.split();
        let curve = self.shape.curve();
        let ramp = self.drive.block(frames);
        let blended = ramp.blended().get();
        let frames = frames.get();
        if self.shape.antialiasing() == Antialiasing::Off && drive.is_none() && blended == 0 {
            let hardness = curve.hardness(ramp.target());
            for c in 0..width.count() {
                curve.shape_steady(hardness, input.plane(c), output.plane_mut(c));
            }
            return Ok(());
        }
        let mut hardness = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let end = (start + CHUNK).min(frames);
            for (k, h) in hardness[..end - start].iter_mut().enumerate() {
                let i = start + k;
                let wanted = drive
                    .map(|signal| signal[i])
                    .filter(|d| d.is_finite())
                    .unwrap_or_else(|| ramp.value_at(i));
                *h = curve.hardness(wanted);
            }
            let hardness = &hardness[..end - start];
            for (c, history) in self.history.iter_mut().enumerate() {
                let x = &input.plane(c)[start..end];
                let y = &mut output.plane_mut(c)[start..end];
                match self.shape.form() {
                    Form::Memoryless(_) => curve.shape_each(hardness, x, y),
                    Form::FirstOrder(_) => {
                        curve.first_each(self.guard, hardness, x, y, history);
                    }
                    Form::SecondOrder(second) => {
                        second.second_each(self.guard, hardness, x, y, history);
                    }
                }
            }
            start = end;
        }
        for history in &mut self.history {
            if history.is_poisoned() {
                history.clear();
            }
        }
        Ok(())
    }
}

impl<F: Float> StatefulProcessor for Waveshaper<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.drive.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        self.history.iter().all(History::is_at_rest)
    }

    fn advance(&mut self, frames: Samples) {
        self.drive.advance(frames);
        if frames != Samples::ZERO {
            for history in &mut self.history {
                history.clear();
            }
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
