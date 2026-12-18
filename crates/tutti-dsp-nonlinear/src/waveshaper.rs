//! [`Waveshaper`]: a [`Waveshape`] applied to every channel of a block, at a drive it ramps.

use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Ramp, Steps};
use tutti_units::{Drive, Latency, Samples, Tail};

use crate::NonFiniteControl;
use crate::Waveshape;
use crate::curve::{Guard, History};
use crate::waveshape::{Antialiasing, Form};

/// The frames a pass over a block takes at a time: the hardness of a stretch is kept in a stack
/// array.
const CHUNK: usize = 64;

/// The settings that can change while a [`Waveshaper`] runs: currently only the drive.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveshaperControls {
    /// Input gain into the curve, or the levels per unit of a staircase; the waveshaper floors it
    /// as [`Curve::apply`](crate::Curve::apply) does. A finite value of any size is taken (a drive
    /// under 0 reads as 0); one that is not finite is refused by [`Waveshaper::retarget`].
    pub drive: Drive,
}

impl WaveshaperControls {
    /// The drive a new waveshaper starts at: unity.
    pub const DEFAULT: Self = Self {
        drive: Drive::UNITY,
    };
}

impl Default for WaveshaperControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A waveshaper of any width in the float `F`: one [`Waveshape`] at one drive shared by every
/// channel, each channel shaped alone (Zavalishin, *The Art of VA Filter Design*, 6.1
/// "Waveshaping"). Memoryless unless the shape's [`Antialiasing`] is on, when each channel keeps
/// its last two inputs.
///
/// The drive is a [`Ramp`] the waveshaper owns: [`retarget`](Self::retarget) aims it at a new
/// value and it moves in a straight line over the `steps` the waveshaper was built with, the same
/// line however the signal is split into blocks. A drive read at audio rate is a per-frame signal
/// argument of [`process`](Self::process) instead. The history is the input before the drive and
/// the drive of the frame scales all of it, so a change of drive does not cause a click.
///
/// A channel whose block contained a NaN or an infinity has its history cleared after that block. A NaN
/// or an infinity in the input appears in the output at its own frame; the one or two frames after
/// it are computed as if the input before it had been 0. The next block starts from rest.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # Examples
///
/// A stereo `tanh` waveshaper at drive 3:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
/// use tutti_units::{Drive, Samples};
///
/// let mut shaper = Waveshaper::<f32>::new(
///     ChannelCount::STEREO,
///     Waveshape::new(Curve::Tanh),
///     Samples::new(240),
/// );
/// shaper.retarget(&WaveshaperControls { drive: Drive::new(3.0) }).unwrap();
/// shaper.jump_to_target();
///
/// let input = [0.5f32; 2 * 8];
/// let mut output = [0.0f32; 2 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// shaper.process(None, &mut block).unwrap();
/// assert!((output[0] - 1.5f32.tanh()).abs() < 1e-6);
/// ```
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

impl<F: Float + Lerp> Waveshaper<F> {
    /// A waveshaper of `width` channels of `shape`, at unity drive. A new drive reached by
    /// [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates. Do not call it from
    /// the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, shape: Waveshape, steps: Samples) -> Self {
        Self {
            shape,
            drive: Ramp::new(F::from_unit(WaveshaperControls::DEFAULT.drive)).steps(steps),
            steps,
            history: (0..width.count()).map(|_| History::REST).collect(),
            guard: Guard::new(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.history.len())
    }

    /// The curve and the order the waveshaper shapes with.
    #[must_use]
    pub fn shape(&self) -> Waveshape {
        self.shape
    }

    /// Aims the drive at `controls`: it moves in a line from where it is over the waveshaper's
    /// `steps`. A drive that is already the target leaves the ramp as it is, so a value sent
    /// again every block does not stretch it. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`NonFiniteControl`] for a drive that is NaN or infinite; nothing changes then. A finite
    /// drive is taken as it is: [`Curve::apply`](crate::Curve::apply) floors a drive under 0 at 0
    /// itself.
    pub fn retarget(&mut self, controls: &WaveshaperControls) -> Result<(), NonFiniteControl> {
        NonFiniteControl::check("drive", controls.drive.get())?;
        self.drive
            .retarget_by(F::from_unit(controls.drive), Steps::Fixed(self.steps));
        Ok(())
    }

    /// Sets the drive to its target at once, without ramping. Call it after the first
    /// [`retarget`](Self::retarget) so the first block does not start from the default.
    pub fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
    }

    /// Silences every channel's history. The drive keeps its target.
    pub fn reset(&mut self) {
        for history in &mut self.history {
            history.clear();
        }
    }

    /// The processing latency, in frames of the rate the waveshaper runs at: the antialiasing's
    /// delay at that rate ([`Antialiasing::latency`] with no factor).
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.shape.antialiasing().latency(None)
    }

    /// How long the waveshaper rings after its input stops, in frames of the rate it runs at: the
    /// frames its antialiasing reads back ([`Antialiasing::tail`] with no factor), none for the
    /// memoryless curve.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.shape.antialiasing().tail(None)
    }

    /// Runs channel `c` of the block's input through the curve into channel `c` of its output.
    ///
    /// `drive` is the drive per frame where a signal drives it: a signal shorter than the block is
    /// refused, and a frame that is not finite reads the drive in force, the ramp's value at that
    /// frame. Without a `drive` signal, the drive moves along its ramp, one step per frame. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the waveshaper's width, or
    /// [`BlockMismatch::Frames`] when `drive` is shorter than the block. Nothing is processed
    /// then.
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
                    .unwrap_or_else(|| ramp.at(i));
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

#[cfg(test)]
mod tests;
