use tutti_buffers::{Block, BlockMismatch, ChannelCount, ChannelIndex, Float, MAX_CHANNELS};
use tutti_units::{Latency, Tail};

/// The error for naming a channel that a width does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("channel {} is not in a width of {} channels", channel.get(), width.count())]
pub struct ChannelOutOfRange {
    /// The channel named.
    pub channel: ChannelIndex,
    /// The width it was named in.
    pub width: ChannelCount,
}

/// Flips the sign of chosen channels and copies the others.
///
/// Flipping the sign (`y = -x`) is also called inverting the *polarity*. It is used to fix a
/// microphone wired backwards, or to test what two signals have in common.
///
/// # Examples
///
/// Invert the right channel of a stereo pair:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
/// use tutti_dsp_spatial::Polarity;
///
/// let [left, right] = [0, 1].map(|c| ChannelIndex::new(c).unwrap());
/// let flip_right = Polarity::new(ChannelCount::STEREO, [right]).unwrap();
/// assert!(!flip_right.is_inverted(left));
/// assert!(flip_right.is_inverted(right));
///
/// let input = [0.5f32, 0.5];
/// let mut output = [0.0f32; 2];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// flip_right.process(&mut block).unwrap();
/// assert_eq!(output, [0.5, -0.5]);
///
/// // Every channel at once.
/// assert!(Polarity::all(ChannelCount::STEREO).is_inverted(left));
/// // A channel the width does not have is refused, never wrapped or dropped.
/// assert!(Polarity::new(ChannelCount::STEREO, [ChannelIndex::new(2).unwrap()]).is_err());
/// ```
///
/// # Saving
///
/// With the `serde` feature a polarity saves as its width and the list of inverted channels.
/// Reading goes through [`new`](Self::new), which refuses a channel outside the width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "PolarityForm", try_from = "PolarityForm")
)]
pub struct Polarity {
    width: ChannelCount,
    /// Bit `c` is set when channel `c` is inverted; a width holds at most [`MAX_CHANNELS`] = 64.
    inverted: u64,
}

const _: () = assert!(MAX_CHANNELS == u64::BITS as usize);

impl Polarity {
    /// Creates an inversion of every channel of `width`.
    ///
    /// See [`Polarity`] for an example.
    #[must_use]
    pub fn all(width: ChannelCount) -> Self {
        let count = width.count();
        let inverted = if count >= MAX_CHANNELS {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        Self { width, inverted }
    }

    /// Creates an inversion of the `channels` of `width`, or of none if the list is empty.
    ///
    /// See [`Polarity`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`ChannelOutOfRange`] for the first channel named that the width does not have.
    pub fn new(
        width: ChannelCount,
        channels: impl IntoIterator<Item = ChannelIndex>,
    ) -> Result<Self, ChannelOutOfRange> {
        let mut inverted = 0u64;
        for channel in channels {
            if width.index(channel.get()).is_none() {
                return Err(ChannelOutOfRange { channel, width });
            }
            inverted |= 1u64 << channel.get();
        }
        Ok(Self { width, inverted })
    }

    /// Returns the width this was built for.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns `true` if `channel` is inverted.
    ///
    /// It is `false` for a channel the width does not have. See [`Polarity`] for an example.
    #[must_use]
    pub fn is_inverted(&self, channel: ChannelIndex) -> bool {
        channel.get() < MAX_CHANNELS && self.inverted >> channel.get() & 1 == 1
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: not at all.
    #[must_use]
    pub const fn tail(&self) -> Tail {
        Tail::None
    }

    /// Copies the input of `block` to its output, negating the inverted channels.
    ///
    /// The sign flip is exact: a zero stays a zero of the other sign, and a NaN stays a NaN. This
    /// does not allocate. See [`Polarity`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output of the block is not the width this was
    /// built for. Nothing is processed then.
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

/// The saved form of [`Polarity`]: the arguments of [`Polarity::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Polarity")]
struct PolarityForm {
    width: ChannelCount,
    inverted: alloc::vec::Vec<ChannelIndex>,
}

#[cfg(feature = "serde")]
impl From<Polarity> for PolarityForm {
    fn from(polarity: Polarity) -> Self {
        Self {
            width: polarity.width,
            inverted: (0..MAX_CHANNELS)
                .filter(|&c| polarity.inverted >> c & 1 == 1)
                .filter_map(ChannelIndex::new)
                .collect(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<PolarityForm> for Polarity {
    type Error = ChannelOutOfRange;

    fn try_from(form: PolarityForm) -> Result<Self, ChannelOutOfRange> {
        Self::new(form.width, form.inverted)
    }
}
#[cfg(test)]
mod tests;
