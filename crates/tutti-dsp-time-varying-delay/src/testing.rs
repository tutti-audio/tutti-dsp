//! The helpers the tests of this crate share that name its types.

use alloc::vec::Vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;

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

/// The inputs a ring-out is measured after, each ending at its last frame: a unit impulse,
/// `burst` frames of full-scale noise in `[-1, 1)` and `burst` frames of a full-scale step (every
/// line gets the same sign at DC, the loop gain's highest). A burst longer than the longest loop is
/// the caller's.
pub(crate) fn stimuli(burst: usize) -> [(&'static str, Vec<f32>); 3] {
    let noise = tutti_dsp_fixtures::noise(burst, 0x7a11)
        .iter()
        .map(|&v| v as f32)
        .collect();
    [
        ("impulse", tutti_dsp_fixtures::impulse(1)),
        ("noise burst", noise),
        ("full-scale step", alloc::vec![1.0; burst]),
    ]
}

/// Asserts that every frame of `channel` at and after `tail` frames past the last of `input_frames`
/// of input is at most [`TAIL_FLOOR`] of the render's own peak.
///
/// The reference is the render's peak, not the input's: the floor is "below what it carried", and what a
/// loop carries is its own response. A tail of `T` after a last input frame at index `n - 1` keeps
/// frames `n ..= n - 1 + T`; the check starts at frame `n - 1 + T`, the last frame the tail keeps.
///
/// # Panics
///
/// When the render is silent (it would prove nothing), or a frame at or past the tail is above the
/// floor or not a number.
#[track_caller]
pub(crate) fn assert_tail_covers(what: &str, input_frames: usize, tail: usize, channel: &[f32]) {
    let top = channel
        .iter()
        .fold(0.0f64, |p, &y| p.max(f64::from(y).abs()));
    assert!(top > 0.0, "{what}: the render is silent");
    let floor = TAIL_FLOOR.to_amplitude().get() * top;
    let from = input_frames - 1 + tail;
    let last = channel
        .iter()
        .rposition(|y| y.is_nan() || f64::from(y.abs()) > floor);
    assert!(
        last.is_none_or(|l| l < from),
        "{what}: frame {last:?} is above {floor:e} past the tail ({tail} frames after {input_frames} of input)"
    );
}
