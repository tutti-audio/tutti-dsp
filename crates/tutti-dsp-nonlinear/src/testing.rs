//! Helpers the unit tests share.

use tutti_buffers::{Block, ChannelCount, Float, Planes, PlanesMut};

/// `channels` (each a plane of one length) through `process` as one block, and what it wrote.
pub(crate) fn run<F: Float, R>(
    channels: &[Vec<F>],
    process: impl FnOnce(&mut Block<'_, F>) -> R,
) -> (Vec<Vec<F>>, R) {
    let frames = channels[0].len();
    let width = ChannelCount::clamped(channels.len());
    let flat: Vec<F> = channels.iter().flatten().copied().collect();
    let mut out = vec![F::ZERO; flat.len()];
    let result = {
        let mut block = Block::new(
            Planes::new(&flat, width).unwrap(),
            PlanesMut::new(&mut out, width).unwrap(),
        )
        .unwrap();
        process(&mut block)
    };
    (out.chunks(frames).map(<[F]>::to_vec).collect(), result)
}
