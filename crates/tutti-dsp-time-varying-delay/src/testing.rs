//! The helpers the tests of this crate share that name its types.

use alloc::vec::Vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};

/// Renders the planar `input` of `width` channels through `process`, `cut` frames at a time (the last
/// block may be shorter), and returns the planar output.
pub(crate) fn render<F: Float>(
    width: ChannelCount,
    input: &[F],
    cut: usize,
    mut process: impl FnMut(&mut Block<'_, F>) -> Result<(), BlockMismatch>,
) -> Vec<F> {
    let channels = width.count();
    let frames = input.len() / channels;
    let mut output = alloc::vec![F::ZERO; input.len()];
    let mut start = 0;
    while start < frames {
        let n = cut.min(frames - start);
        let block_in: Vec<F> = (0..channels)
            .flat_map(|c| {
                input[c * frames + start..c * frames + start + n]
                    .iter()
                    .copied()
            })
            .collect();
        let mut block_out = alloc::vec![F::ZERO; n * channels];
        let mut block = Block::new(
            Planes::new(&block_in, width).unwrap(),
            PlanesMut::new(&mut block_out, width).unwrap(),
        )
        .unwrap();
        process(&mut block).unwrap();
        for c in 0..channels {
            output[c * frames + start..c * frames + start + n]
                .copy_from_slice(&block_out[c * n..(c + 1) * n]);
        }
        start += n;
    }
    output
}

/// Channel `c` of the planar `signal` of `width` channels.
pub(crate) fn channel<F>(signal: &[F], width: ChannelCount, c: usize) -> &[F] {
    let frames = signal.len() / width.count();
    &signal[c * frames..(c + 1) * frames]
}
