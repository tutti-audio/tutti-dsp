//! [`Polarity`]: which channels of a block are inverted.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, ChannelIndex, Float, MAX_CHANNELS};
use tutti_units::{Latency, Tail};

/// A channel an inversion names that the width lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("channel {} is not in a width of {} channels", channel.get(), width.count())]
pub struct ChannelOutOfRange {
    /// The channel named.
    pub channel: ChannelIndex,
    /// The width it was named in.
    pub width: ChannelCount,
}

/// The channels of a width that [`process`](Self::process) inverts: `y = -x`, exactly, for every
/// sample of an inverted channel, and a copy for the others.
///
/// The inversion is a multiplication by -1 and nothing else: a zero stays a zero (of the other sign)
/// and a NaN stays a NaN, and it is memoryless, so a block renders the same wherever the stream is
/// cut. A channel the width lacks is refused when the set is built, never wrapped or dropped.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, ChannelIndex};
/// use tutti_dsp_spatial::Polarity;
///
/// let flip_right = Polarity::new(ChannelCount::STEREO, [ChannelIndex::new(1).unwrap()]).unwrap();
/// assert!(!flip_right.inverts(ChannelIndex::new(0).unwrap()));
/// assert!(flip_right.inverts(ChannelIndex::new(1).unwrap()));
/// assert!(Polarity::new(ChannelCount::STEREO, [ChannelIndex::new(2).unwrap()]).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Polarity {
    width: ChannelCount,
    /// Bit `c` is set when channel `c` is inverted; a width holds at most [`MAX_CHANNELS`] = 16.
    inverted: u16,
}

const _: () = assert!(MAX_CHANNELS == u16::BITS as usize);

impl Polarity {
    /// Every channel of `width` inverted.
    #[must_use]
    pub fn all(width: ChannelCount) -> Self {
        let count = width.count();
        let inverted = if count >= MAX_CHANNELS {
            u16::MAX
        } else {
            (1u16 << count) - 1
        };
        Self { width, inverted }
    }

    /// Only `channels` of `width` inverted (none, for none named).
    ///
    /// # Errors
    ///
    /// [`ChannelOutOfRange`] for the first channel named that the width lacks.
    pub fn new(
        width: ChannelCount,
        channels: impl IntoIterator<Item = ChannelIndex>,
    ) -> Result<Self, ChannelOutOfRange> {
        let mut inverted = 0u16;
        for channel in channels {
            if width.index(channel.get()).is_none() {
                return Err(ChannelOutOfRange { channel, width });
            }
            inverted |= 1 << channel.get();
        }
        Ok(Self { width, inverted })
    }

    /// The width it was built for.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Whether `channel` is inverted; `false` for a channel the width lacks.
    #[must_use]
    pub fn inverts(&self, channel: ChannelIndex) -> bool {
        channel.get() < MAX_CHANNELS && self.inverted >> channel.get() & 1 == 1
    }

    /// The processing latency: none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: not at all.
    #[must_use]
    pub const fn tail(&self) -> Tail {
        Tail::None
    }

    /// Runs channel `c` of the block's input into channel `c` of its output, negated where
    /// [`inverts`](Self::inverts) and copied elsewhere. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the width the set was built for.
    /// Nothing is processed then.
    pub fn process<F: Float>(&self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let (input, mut output) = block.split();
        for (c, (x, y)) in input.iter().zip(output.iter_mut()).enumerate() {
            if self.inverted >> c & 1 == 1 {
                for (y, &x) in y.iter_mut().zip(x) {
                    *y = -x;
                }
            } else {
                y.copy_from_slice(x);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
