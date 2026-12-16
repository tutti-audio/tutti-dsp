//! A fold applies to a block, and to a frame, without allocating, a NaN in the input included.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, ChannelMap, Planes, PlanesMut, SoundSystem};
use tutti_dsp_spatial::Fold;

const FRAMES: usize = 100;

#[test]
fn a_fold_applies_to_a_block_without_allocating() {
    let src = ChannelMap::from(SoundSystem::Surround714);
    let fold = Fold::<f32>::between(&src, &ChannelMap::STEREO).unwrap();
    let mut input = vec![0.25f32; 12 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    let mut frame = [0.0f32; 2];
    assert_no_alloc(|| {
        for _ in 0..50 {
            let mut block = Block::new(
                Planes::new(&input, src.channels()).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            fold.process(&mut block).unwrap();
            fold.frame(&input[..12], &mut frame);
        }
    });
    // Channel 1 is the front right: the NaN reaches the right output and not the left.
    assert!(output[FRAMES..].iter().any(|v| v.is_nan()));
    assert!(output[..FRAMES].iter().all(|v| v.is_finite()));
}
