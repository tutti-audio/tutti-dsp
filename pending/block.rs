//! [`BlockMismatch`] and the checks a processor makes on a [`Block`] before it touches a sample.

use tutti_buffers::{Block, ChannelCount, Float, Planes, Sample};
use tutti_units::Samples;

/// A block that is not the shape a processor was built for.
///
/// A processor refuses such a block before it writes a sample, so no block is ever processed in
/// part. A [`Block`] already has equal frame counts on its input and output, so a mismatch is in
/// the channels, or in a third view (a sidechain key) that is not at the block's frame count.
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_core::{BlockMismatch, expect_widths};
///
/// let input = [0.0f32; 4];
/// let mut output = [0.0f32; 8];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO)?,
///     PlanesMut::new(&mut output, ChannelCount::STEREO)?,
/// )?;
/// assert_eq!(
///     expect_widths(&mut block, ChannelCount::STEREO, ChannelCount::STEREO),
///     Err(BlockMismatch::Input { expected: ChannelCount::STEREO, found: ChannelCount::MONO }),
/// );
/// # Ok::<(), tutti_buffers::BufferError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BlockMismatch {
    /// The input has other channels than the processor takes. The input is checked before the
    /// output.
    #[error("the block's input has {found:?}; the processor takes {expected:?}")]
    Input {
        /// The channels the processor takes in.
        expected: ChannelCount,
        /// The channels the block's input has.
        found: ChannelCount,
    },
    /// The output has other channels than the processor writes.
    #[error("the block's output has {found:?}; the processor writes {expected:?}")]
    Output {
        /// The channels the processor writes.
        expected: ChannelCount,
        /// The channels the block's output has.
        found: ChannelCount,
    },
    /// The key has frames, but not as many as the block.
    #[error("the key has {found} frames; the block has {block}")]
    Key {
        /// The block's frame count.
        block: Samples,
        /// The key's frame count.
        found: Samples,
    },
}

/// Checks that `block` has `input` channels in and `output` channels out.
///
/// The input is checked first. A side with no channels ([`ChannelCount::EMPTY`]) is a side the
/// processor does not have, so `EMPTY` is the width to expect of an instrument's input.
///
/// This takes `&mut Block` because a [`Block`] hands out its output only through
/// [`Block::output`], which borrows it mutably.
///
/// # Errors
///
/// [`BlockMismatch::Input`] or [`BlockMismatch::Output`] for the first side whose width differs.
pub fn expect_widths<S: Sample>(
    block: &mut Block<'_, S>,
    input: ChannelCount,
    output: ChannelCount,
) -> Result<(), BlockMismatch> {
    let found = block.input().channels();
    if found != input {
        return Err(BlockMismatch::Input {
            expected: input,
            found,
        });
    }
    expect_output(block, output)
}

/// Checks that `block` has `output` channels out, whatever its input: the check of a processor
/// that mixes any input down to a fixed width.
///
/// # Errors
///
/// [`BlockMismatch::Output`] when the output's width differs.
pub fn expect_output<S: Sample>(
    block: &mut Block<'_, S>,
    output: ChannelCount,
) -> Result<(), BlockMismatch> {
    let found = block.output().channels();
    if found != output {
        return Err(BlockMismatch::Output {
            expected: output,
            found,
        });
    }
    Ok(())
}

/// Checks that `key`, a sidechain view next to `block`, has the block's frames. A key with no
/// channels is a processor with no key connected, and passes.
///
/// # Errors
///
/// [`BlockMismatch::Key`] when the key has channels at another frame count.
pub fn expect_key<S: Sample>(
    block: &Block<'_, S>,
    key: &Planes<'_, S>,
) -> Result<(), BlockMismatch> {
    if key.channels() != ChannelCount::EMPTY && key.frames() != block.frames() {
        return Err(BlockMismatch::Key {
            block: block.frames(),
            found: key.frames(),
        });
    }
    Ok(())
}

/// Runs each channel of `block` through `tick` with its own state, one frame at a time:
/// channel `c` is `states[c]`'s.
///
/// # Errors
///
/// [`BlockMismatch`] when the block is not `states.len()` channels wide on both sides. Nothing is
/// written then.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_core::tick_channels;
///
/// let input = [1.0f32, 2.0, 10.0, 20.0];
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO)?,
///     PlanesMut::new(&mut output, ChannelCount::STEREO)?,
/// )?;
/// // A running sum per channel.
/// let mut sums = [0.0f32; 2];
/// tick_channels(&mut block, &mut sums, |sum, x| {
///     *sum += x;
///     *sum
/// })?;
/// drop(block);
/// assert_eq!(output, [1.0, 3.0, 10.0, 30.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn tick_channels<S: Sample, T>(
    block: &mut Block<'_, S>,
    states: &mut [T],
    mut tick: impl FnMut(&mut T, S) -> S,
) -> Result<(), BlockMismatch> {
    let width = ChannelCount::clamped(states.len());
    expect_widths(block, width, width)?;
    let (input, mut output) = block.split();
    for ((state, x), y) in states.iter_mut().zip(input.iter()).zip(output.iter_mut()) {
        for (y, &x) in y.iter_mut().zip(x) {
            *y = tick(state, x);
        }
    }
    Ok(())
}

/// Whether every word of `words` is finite: neither NaN nor infinite.
///
/// A recursive processor that has written a non-finite value passes the block on and resets its
/// state after it, so one bad sample does not latch; this is the test of that state.
///
/// ```
/// use tutti_dsp_core::all_finite;
///
/// assert!(all_finite(&[0.0f32, -1.5, f32::MAX]));
/// assert!(!all_finite(&[0.0, f64::INFINITY]));
/// assert!(!all_finite(&[f32::NAN]));
/// ```
#[must_use]
pub fn all_finite<F: Float>(words: &[F]) -> bool {
    words.iter().all(|w| w.is_finite())
}

#[cfg(test)]
mod tests;
