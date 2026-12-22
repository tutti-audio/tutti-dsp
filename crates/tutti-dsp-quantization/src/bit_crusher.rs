use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_units::{BitDepth, HoldFactor, Latency, Real, Samples, Tail};

use crate::uniform::{crush, levels};

/// The word length and the sample-rate reduction of a [`BitCrusher`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BitCrusherControls {
    /// The word length of the quantizer.
    pub bits: BitDepth,
    /// The factor of the sample-rate reducer, read by [`hold_frames`].
    pub hold: HoldFactor,
}

impl BitCrusherControls {
    /// 8 bits and a hold of 1 frame, which is no sample-rate reduction.
    pub const DEFAULT: Self = Self {
        bits: BitDepth::NEUTRAL,
        hold: HoldFactor::NEUTRAL,
    };
}

impl Default for BitCrusherControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Returns how many frames each captured value is repeated for: `hold` rounded to the nearest
/// whole number, ties to the even one (`2.4` is 2, `2.6` is 3, `2.5` is 2 and `3.5` is 4), and at
/// least 1. The largest factor, [`HoldFactor::MAX`], is `u32::MAX` frames: a hold that in practice
/// never captures again.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::hold_frames;
/// use tutti_units::{HoldFactor, Samples};
///
/// assert_eq!(hold_frames(HoldFactor::new(2.6).unwrap()), Samples::new(3));
/// assert_eq!(hold_frames(HoldFactor::new(2.5).unwrap()), Samples::new(2));
/// ```
#[must_use]
pub fn hold_frames(hold: HoldFactor) -> Samples {
    // A factor is within `1..=u32::MAX`, which `usize` holds on every target this crate runs on.
    Samples::new(<f64 as Real>::round_ties_even(hold.get()) as usize)
}

/// A bit crusher of any width in the float `F`: a sample-rate reducer followed by a requantizer,
/// the sample-rate reducer and the word-length reducer of a lo-fi effect (after Zölzer (ed.),
/// *DAFX*).
///
/// Each frame is two steps, in this order:
///
/// 1. **Sample-rate reduction.** A sample-and-hold: every `N` frames the input is captured, and the
///    captured value is repeated for the `N` frames from the capture on, with no filter before it
///    (so frequencies above the new Nyquist rate alias, which is the effect). `N` is
///    [`hold_frames`] of the [`HoldFactor`]. The count of frames since the capture is continuous
///    across blocks and shared by every channel, so all channels capture on the same frames:
///    frame `k` of the stream reads input frame `floor(k / N) N`.
/// 2. **Quantization.** The captured value goes through [`quantize`](crate::quantize) at the
///    [`BitDepth`], every frame, so a depth that changes while a value is repeated applies to it
///    at once.
///
/// [`retarget`](Self::retarget) takes effect from the next frame; the depth and the hold are not
/// smoothed, so a change is audible. A channel whose captured value is a NaN or an infinity after a
/// block is cleared after that block: the block that wrote it is passed on, and the next one
/// outputs silence until it captures.
///
/// A denormal input is quantized to 0 or to a level, so no denormal reaches the output.
///
/// # Real-time
///
/// Everything is allocated in [`new`](Self::new): build it on the control side. The other methods
/// allocate nothing, and [`process`](Self::process) does a fixed amount of work for each sample.
///
/// # Examples
///
/// Each captured input value repeated for three frames, at 3 bits (a step of 0.25):
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_quantization::{BitCrusher, BitCrusherControls};
/// use tutti_units::{BitDepth, HoldFactor};
///
/// let mut crusher = BitCrusher::<f32>::new(
///     ChannelCount::MONO,
///     BitCrusherControls {
///         bits: BitDepth::new(3.0).unwrap(),
///         hold: HoldFactor::new(3.0).unwrap(),
///     },
/// );
/// let input = [0.3f32, 0.9, 0.9, 0.55, 0.0, 0.0];
/// let mut output = [0.0f32; 6];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// crusher.process(&mut block).unwrap();
/// assert_eq!(output, [0.25, 0.25, 0.25, 0.5, 0.5, 0.5]);
/// ```
#[derive(Clone, Debug)]
pub struct BitCrusher<F: Float> {
    controls: BitCrusherControls,
    /// Frames since the last capture: the next frame captures when it is 0 or has reached the hold.
    since: usize,
    /// The captured input of each channel.
    captured: Box<[F]>,
}

impl<F: Float> BitCrusher<F> {
    /// Creates a bit crusher for `width` channels with `controls`. The first frame captures.
    ///
    /// # Real-time
    ///
    /// Allocates: build it on the control side.
    #[must_use]
    pub fn new(width: ChannelCount, controls: BitCrusherControls) -> Self {
        Self {
            controls,
            since: 0,
            captured: vec![F::ZERO; width.count()].into(),
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.captured.len())
    }

    /// Replaces the controls from the next frame on. The captured values are kept.
    pub fn retarget(&mut self, controls: &BitCrusherControls) {
        self.controls = *controls;
    }

    /// Clears the captured values: the output is silent up to the next capture. The signal state
    /// alone is cleared: the position in the hold keeps its value, so that `reset` and then
    /// [`advance`](Self::advance) leave the captures on the frames a run of silence puts them.
    pub fn reset(&mut self) {
        self.captured.fill(F::ZERO);
    }

    /// Moves the position in the hold on as `frames` frames of processing at the current controls
    /// would, in constant time, without touching the captured values. Call it for the frames a node
    /// skips on a crusher it has [reset](Self::reset).
    pub fn advance(&mut self, frames: Samples) {
        let Some(last) = frames.get().checked_sub(1) else {
            return;
        };
        let hold = hold_frames(self.controls.hold).get();
        let since = if self.since >= hold { 0 } else { self.since };
        // In `u64`: the sum of two values under a hold of up to `u32::MAX` passes a 32-bit `usize`.
        let at = (since as u64 + (last % hold) as u64) % hold as u64;
        self.since = at as usize + 1;
    }

    /// Returns the processing latency, which is zero: the first frame of a hold is the captured
    /// frame itself.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output can keep a value after the input stops: the hold of the
    /// current controls, in frames (a value captured at the last frame of input is repeated for
    /// that many).
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(hold_frames(self.controls.hold))
    }

    /// Runs channel `c` of the block's input into channel `c` of its output, every channel on the same
    /// capture frames.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the crusher's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let hold = hold_frames(self.controls.hold).get();
        let q = F::from_design(levels(self.controls.bits));
        let (input, mut output) = block.split();
        let start = self.since;
        let mut end = start;
        for (c, captured) in self.captured.iter_mut().enumerate() {
            let mut since = start;
            for (y, &x) in output.plane_mut(c).iter_mut().zip(input.plane(c)) {
                if since >= hold {
                    since = 0;
                }
                if since == 0 {
                    *captured = x;
                }
                since += 1;
                *y = crush(*captured, q);
            }
            end = since;
            // The block that wrote a NaN or an infinity is passed on; it is not carried into the next.
            if !captured.is_finite() {
                *captured = F::ZERO;
            }
        }
        if !self.captured.is_empty() {
            self.since = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
