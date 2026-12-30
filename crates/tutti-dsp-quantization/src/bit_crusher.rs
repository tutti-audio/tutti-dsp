use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_units::{BitDepth, Db, HoldFactor, Latency, Real, Samples, Tail};

use crate::uniform::{crush, levels};

/// The settings of a [`BitCrusher`]: how many bits, and how much the sample rate is reduced.
///
/// # Examples
///
/// Starting from the defaults and changing only the number of bits:
///
/// ```
/// use tutti_dsp_quantization::BitCrusherControls;
/// use tutti_units::{BitDepth, HoldFactor};
///
/// let controls = BitCrusherControls {
///     bits: BitDepth::new(4.0).unwrap(),
///     ..BitCrusherControls::default()
/// };
/// assert_eq!(controls.hold, HoldFactor::NEUTRAL);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BitCrusherControls {
    /// The number of bits each value is rounded to.
    pub bits: BitDepth,
    /// How many frames each captured value is repeated for, through [`hold_frames`]. 1 keeps the
    /// rate.
    pub hold: HoldFactor,
}

impl BitCrusherControls {
    /// 8 bits and a factor of 1, which leaves the sample rate alone.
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

/// Returns how many frames a captured value is repeated for, given a sample-rate reduction factor.
///
/// It is `hold` rounded to the nearest whole number, ties to the even one (2.4 gives 2, 2.6 gives
/// 3, 2.5 gives 2 and 3.5 gives 4), and at least 1. The largest factor, `u32::MAX`, never captures
/// again in practice.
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

/// A lo-fi effect: fewer bits and a lower sample rate, for the sound of old samplers and games.
///
/// The *sample rate* is how many samples a second describe the sound. This effect lowers it by
/// repeating each captured value for a few frames (a *frame* is one time step of audio, one sample
/// per channel). Then it rounds each value to a number of bits.
///
/// # Examples
///
/// Each value repeated for three frames, at 3 bits (a step of 0.25):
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
///
/// # What happens to each frame
///
/// 1. **Sample-rate reduction.** Every `N` frames the input is captured and repeated for those `N`
///    frames, where `N` is [`hold_frames`] of the factor. There is no filter before it, so high
///    frequencies turn into false tones (*aliasing*), which is the effect.
/// 2. **Rounding.** The captured value goes through [`quantize`](crate::quantize), every frame, so
///    a new number of bits applies at once even while a value repeats.
///
/// The count of frames since the capture runs on across blocks and is shared by all channels: frame
/// `k` of the stream reads input frame `floor(k / N) N`. This follows Zölzer (ed.), *DAFX*.
///
/// # Changing settings
///
/// [`retarget`](Self::retarget) takes effect from the next frame. Neither setting is smoothed, so a
/// change is audible.
///
/// # Bad input
///
/// A channel whose captured value is NaN or infinite after a block is cleared. The block is passed
/// on, and the next is silent in that channel until it captures again. A denormal input is rounded
/// to 0 or to a level, so none reaches the output.
///
/// # Real-time use
///
/// Only [`new`](Self::new) (and cloning) allocates, so build it before the audio starts.
/// [`process`](Self::process) does a fixed amount of work for each sample.
#[derive(Clone, Debug)]
pub struct BitCrusher<F: Float> {
    controls: BitCrusherControls,
    /// Frames since the last capture: the next frame captures when it is 0 or has reached the hold.
    since: usize,
    /// The captured input of each channel.
    captured: Box<[F]>,
}

impl<F: Float> BitCrusher<F> {
    /// Creates a bit crusher for `width` channels. The first frame captures.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// See [`BitCrusher`] for an example.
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

    /// Replaces the settings from the next frame on. The captured values are kept.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_quantization::{BitCrusher, BitCrusherControls};
    /// use tutti_units::{BitDepth, Db, HoldFactor, Samples, Tail};
    ///
    /// let mut crusher = BitCrusher::<f32>::new(ChannelCount::MONO, BitCrusherControls::DEFAULT);
    /// crusher.retarget(&BitCrusherControls {
    ///     bits: BitDepth::new(4.0).unwrap(),
    ///     hold: HoldFactor::new(8.0).unwrap(),
    /// });
    /// assert_eq!(crusher.tail(Db::new(-60.0)), Tail::Finite(Samples::new(8)));
    /// ```
    pub fn retarget(&mut self, controls: &BitCrusherControls) {
        self.controls = *controls;
    }

    /// Clears the captured values, so the output is silent until the next capture.
    ///
    /// The position in the current group of repeated frames is kept, so `reset` followed by
    /// [`advance`](Self::advance) captures on the same frames as running silence would.
    ///
    /// # Examples
    ///
    /// After a reset the output stays silent until the next capture, one frame in three:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_quantization::{BitCrusher, BitCrusherControls};
    /// use tutti_units::HoldFactor;
    ///
    /// let controls = BitCrusherControls {
    ///     hold: HoldFactor::new(3.0).unwrap(),
    ///     ..BitCrusherControls::DEFAULT
    /// };
    /// let mut crusher = BitCrusher::<f32>::new(ChannelCount::MONO, controls);
    /// let input = [0.5f32; 2];
    /// let mut output = [1.0f32; 2];
    /// let mut block = Block::new(
    ///     Planes::new(&input, ChannelCount::MONO).unwrap(),
    ///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    /// )
    /// .unwrap();
    /// crusher.process(&mut block).unwrap();
    /// crusher.reset();
    /// // The third frame is still part of the first group of three.
    /// let mut next = [1.0f32; 2];
    /// let mut block = Block::new(
    ///     Planes::new(&input, ChannelCount::MONO).unwrap(),
    ///     PlanesMut::new(&mut next, ChannelCount::MONO).unwrap(),
    /// )
    /// .unwrap();
    /// crusher.process(&mut block).unwrap();
    /// assert_eq!(next, [0.0, 0.5]);
    /// ```
    pub fn reset(&mut self) {
        self.captured.fill(F::ZERO);
    }

    /// Moves on by `frames` frames without processing audio, in constant time.
    ///
    /// It moves the position among the repeated frames as `frames` frames of processing would, and
    /// leaves the captured values alone. Use it for frames you skip on a crusher you have
    /// [reset](Self::reset).
    ///
    /// # Examples
    ///
    /// Skipping a silent stretch keeps the captures on the same frames:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_quantization::{BitCrusher, BitCrusherControls};
    /// use tutti_units::Samples;
    ///
    /// let mut crusher = BitCrusher::<f32>::new(ChannelCount::MONO, BitCrusherControls::DEFAULT);
    /// crusher.reset();
    /// // A second of silence at 48 kHz, skipped in one call.
    /// crusher.advance(Samples::new(48_000));
    /// assert_eq!(crusher.width(), ChannelCount::MONO);
    /// ```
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

    /// Returns the delay the effect adds, which is zero.
    ///
    /// The first frame of each group is the captured frame itself.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output can keep sounding after the input stops.
    ///
    /// It is the number of frames a value is repeated for, at the current settings.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::Finite(hold_frames(self.controls.hold))
    }

    /// Processes a block, channel `c` of the input into channel `c` of the output.
    ///
    /// All channels capture on the same frames.
    ///
    /// # Errors
    ///
    /// Returns a [`BlockMismatch`] if the block's input or output is not the crusher's width.
    /// Nothing is processed then.
    ///
    /// See [`BitCrusher`] for an example.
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

impl<F: Float> StatefulProcessor for BitCrusher<F> {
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
        self.captured.iter().all(|&x| x == F::ZERO)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
