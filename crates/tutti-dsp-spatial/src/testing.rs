//! The helpers the tests of this crate share that name its types.

use alloc::vec::Vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};

/// Renders the planar `input` of `inputs` channels through `process` into a planar output of
/// `outputs` channels, `cut` frames at a time (the last block may be shorter).
pub(crate) fn render<F: Float>(
    inputs: ChannelCount,
    outputs: ChannelCount,
    input: &[F],
    cut: usize,
    mut process: impl FnMut(&mut Block<'_, F>) -> Result<(), BlockMismatch>,
) -> Vec<F> {
    let (ci, co) = (inputs.count(), outputs.count());
    let frames = input.len() / ci;
    let mut output = alloc::vec![F::ZERO; frames * co];
    let mut start = 0;
    while start < frames {
        let n = cut.min(frames - start);
        let block_in: Vec<F> = (0..ci)
            .flat_map(|c| {
                input[c * frames + start..c * frames + start + n]
                    .iter()
                    .copied()
            })
            .collect();
        let mut block_out = alloc::vec![F::ZERO; n * co];
        let mut block = Block::new(
            Planes::new(&block_in, inputs).unwrap(),
            PlanesMut::new(&mut block_out, outputs).unwrap(),
        )
        .unwrap();
        process(&mut block).unwrap();
        for c in 0..co {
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

/// The convolution of `x` with `h` by its definition, `y[n] = sum_k h[k] x[n - k]`, as many frames as `x`.
#[cfg(feature = "fft")]
pub(crate) fn direct(x: &[f64], h: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| {
            h.iter()
                .enumerate()
                .filter(|&(k, _)| k <= n)
                .map(|(k, &h)| h * x[n - k])
                .sum()
        })
        .collect()
}
