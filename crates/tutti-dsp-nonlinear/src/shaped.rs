// The processor shared by the shapers with a closed-form antiderivative that are not a
// [`Curve`](crate::Curve): a memoryless function `g` with the antiderivative `G` that first-order
// antiderivative antialiasing (ADAA) needs, at a drive the processor ramps.

use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Ramp, Steps};
use tutti_units::{Drive, Samples};

use crate::curve::{Guard, History, each_frame};
use crate::{Antialiasing, NonFiniteControl, WaveshaperControls};

/// The frames a pass over a block takes at a time: the drive of a stretch is kept in a stack
/// array.
const CHUNK: usize = 64;

/// A memoryless shape in the float `F` with the antiderivative of its function.
pub(crate) trait Shape<F: Float>: Copy {
    /// `g(x)`.
    fn value(&self, x: F) -> F;
    /// `G(x)`, an antiderivative of [`value`](Self::value) (its constant is free: only differences
    /// of it are read).
    fn integral(&self, x: F) -> F;
}

/// A shape at one drive per channel set, with the antialiasing it was built with and the history
/// the antialiasing reads.
#[derive(Clone, Debug)]
pub(crate) struct Shaped<F: Float, S> {
    shape: S,
    antialiasing: Antialiasing,
    drive: Ramp<F>,
    steps: Samples,
    history: Box<[History<F>]>,
    guard: Guard<F>,
}

impl<F: Float, S: Shape<F>> Shaped<F, S> {
    /// A processor of `width` channels of `shape` at unity drive; a new drive takes `steps` frames
    /// to arrive. Allocates.
    pub(crate) fn new(
        width: ChannelCount,
        shape: S,
        antialiasing: Antialiasing,
        steps: Samples,
    ) -> Self {
        Self {
            shape,
            antialiasing,
            drive: Ramp::new(F::from_unit(Drive::UNITY)).with_steps(steps),
            steps,
            history: (0..width.count()).map(|_| History::REST).collect(),
            guard: Guard::new(),
        }
    }

    pub(crate) fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.history.len())
    }

    pub(crate) fn steps(&self) -> Samples {
        self.steps
    }

    pub(crate) fn antialiasing(&self) -> Antialiasing {
        self.antialiasing
    }

    pub(crate) fn retarget(
        &mut self,
        controls: &WaveshaperControls,
    ) -> Result<(), NonFiniteControl> {
        NonFiniteControl::check("drive", controls.drive.get())?;
        let max = WaveshaperControls::MAX_DRIVE.get();
        let drive = Drive::new(controls.drive.get().clamp(-max, max));
        self.drive
            .retarget_by(F::from_unit(drive), Steps::Fixed(self.steps));
        Ok(())
    }

    pub(crate) fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
    }

    pub(crate) fn is_ramping(&self) -> bool {
        self.drive.is_moving()
    }

    pub(crate) fn advance(&mut self, frames: Samples) {
        self.drive.advance(frames);
    }

    pub(crate) fn is_at_rest(&self) -> bool {
        self.history.iter().all(History::is_at_rest)
    }

    pub(crate) fn reset(&mut self) {
        self.drive.jump_to_target();
        for history in &mut self.history {
            history.clear();
        }
    }

    pub(crate) fn process(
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
        let ramp = self.drive.block(frames);
        let frames = frames.get();
        // An argument past `sqrt(MAX) / 4` reads as its end, so a square of it is finite.
        let reach = F::MAX.sqrt() / F::lit(4.0);
        let max_drive = F::from_unit(WaveshaperControls::MAX_DRIVE);
        let mut gain = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let end = (start + CHUNK).min(frames);
            for (k, g) in gain[..end - start].iter_mut().enumerate() {
                let i = start + k;
                *g = drive
                    .map(|signal| signal[i])
                    .filter(|d| d.is_finite())
                    .unwrap_or_else(|| ramp.value_at(i))
                    .clamp(F::ZERO, max_drive);
            }
            let gain = &gain[..end - start];
            for (c, history) in self.history.iter_mut().enumerate() {
                let x = &input.plane(c)[start..end];
                let y = &mut output.plane_mut(c)[start..end];
                let (shape, guard) = (&self.shape, self.guard);
                match self.antialiasing {
                    Antialiasing::FirstOrder => {
                        each_frame(gain, x, y, history, |g, x, inputs| {
                            let arg = |v: F| (v * g).clamp(-reach, reach);
                            let (a, b) = (arg(x), arg(inputs[0]));
                            if a == b {
                                shape.value(a)
                            } else if guard.is_close(a, b) {
                                shape.value(F::lit(0.5) * (a + b))
                            } else {
                                (shape.integral(a) - shape.integral(b)) / (a - b)
                            }
                        });
                    }
                    _ => {
                        for ((o, &x), &g) in y.iter_mut().zip(x).zip(gain) {
                            *o = shape.value((x * g).clamp(-reach, reach));
                        }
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
