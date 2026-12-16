//! [`BitCrusher`]: a sample-rate reducer followed by a requantizer.

use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_units::{BitDepth, HoldFactor, Latency, Tail};

use crate::hold_frames;
use crate::uniform::{crush, levels};

/// The controls of a [`BitCrusher`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BitCrusherControls {
    /// The word length of the quantizer.
    pub bits: BitDepth,
    /// The factor of the sample-rate reducer, read by [`hold_frames`].
    pub hold: HoldFactor,
}

impl BitCrusherControls {
    /// 8 bits and no hold.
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

/// A bit crusher of any width in the float `F`: the sample-rate reducer and the word-length reducer
/// of a lo-fi effect (Zölzer (ed.), *DAFX*).
///
/// Each frame is two steps, in this order:
///
/// 1. **Sample-rate reduction.** Every `N` frames the input is captured, and the captured value is
///    the output's source for the `N` frames from the capture on, with no filter before it (so
///    frequencies above the new Nyquist rate alias, which is the effect). `N` is [`hold_frames`] of
///    the [`HoldFactor`]. The count of frames since the capture is continuous across blocks and shared
///    by every channel, so all channels capture on the same frames: frame `k` of the stream reads
///    input frame `floor(k / N) N`.
/// 2. **Quantization.** The held value goes through [`quantize`](crate::quantize) at the
///    [`BitDepth`], every frame, so a depth that moves while a value is held changes what is heard of
///    it at once.
///
/// The controls land whole: a depth is a stepped value, not one to ramp. A channel whose held value
/// is a NaN or an infinity after a block is cleared after that block: the block that wrote it is
/// passed on, and the next one holds nothing until it captures.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # Examples
///
/// Each input value held for three frames, at 3 bits (a step of 0.25):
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
    /// The held input of each channel.
    held: Box<[F]>,
}

impl<F: Float> BitCrusher<F> {
    /// A crusher of `width` channels with `controls`, silent: its first frame captures. Allocates:
    /// build it on the control side.
    #[must_use]
    pub fn new(width: ChannelCount, controls: BitCrusherControls) -> Self {
        Self {
            controls,
            since: 0,
            held: vec![F::ZERO; width.count()].into(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.held.len())
    }

    /// Takes `controls` from the next frame on, the held values kept. No allocation.
    pub fn retarget(&mut self, controls: &BitCrusherControls) {
        self.controls = *controls;
    }

    /// Back to silence: the next frame captures.
    pub fn reset(&mut self) {
        self.held.fill(F::ZERO);
        self.since = 0;
    }

    /// The processing latency: none, a frame is held from the frame it captures.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long a value rings after the input stops: the hold the controls are aimed at, in frames
    /// (a value captured at the last frame of input is held for that many).
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(hold_frames(self.controls.hold))
    }

    /// Runs channel `c` of the block's input into channel `c` of its output, every channel on the same
    /// capture frames. No allocation.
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
        for (c, held) in self.held.iter_mut().enumerate() {
            let mut since = start;
            for (y, &x) in output.plane_mut(c).iter_mut().zip(input.plane(c)) {
                if since >= hold {
                    since = 0;
                }
                if since == 0 {
                    *held = x;
                }
                since += 1;
                *y = crush(*held, q);
            }
            end = since;
            // The block that wrote a NaN or an infinity is passed on; it is not held into the next.
            if !held.is_finite() {
                *held = F::ZERO;
            }
        }
        if !self.held.is_empty() {
            self.since = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
