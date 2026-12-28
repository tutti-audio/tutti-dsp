use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_splice::{Entry, Splice};

/// Jumping, composing, also in place, and clearing allocate nothing, with both entries, jumps
/// inside fades and blocks shorter and longer than the fade.
#[test]
fn the_per_block_calls_allocate_nothing() {
    let old = [0.5f32; 2 * 64];
    let new = [0.25f32; 2 * 200];
    let mut out = [0.0f32; 2 * 200];
    let mut splice = Splice::<f32>::new(ChannelCount::STEREO);
    assert_no_alloc(|| {
        for (block, frames) in [3, 200, 64, 1, 100].into_iter().enumerate() {
            let old = Planes::new(&old, ChannelCount::STEREO).unwrap();
            let entry = if block == 1 {
                Entry::Full
            } else {
                Entry::Faded
            };
            splice.jump(old, entry).unwrap();
            let new = Planes::new(&new[..2 * frames], ChannelCount::STEREO).unwrap();
            let mut view = PlanesMut::new(&mut out[..2 * frames], ChannelCount::STEREO).unwrap();
            splice.compose(new, &mut view).unwrap();
            splice.compose_in_place(&mut view).unwrap();
            assert!(splice.is_fading() || frames >= 32);
            if block == 3 {
                splice.clear();
            }
        }
    });
    assert!(out[..100].iter().all(|y| y.is_finite()));
}
