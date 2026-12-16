//! Every colour fills a block without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_noise::{Noise, NoiseColour};

#[test]
fn a_block_of_every_colour_is_filled_without_allocating() {
    let mut noises = [
        Noise::<f32>::new(NoiseColour::White, 1),
        Noise::<f32>::new(NoiseColour::Pink, 2),
        Noise::<f32>::new(NoiseColour::Brown, 3),
    ];
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for _ in 0..100 {
            for noise in &mut noises {
                noise.process(&mut block);
            }
        }
    });
    assert!(block.iter().any(|&y| y != 0.0));
}
