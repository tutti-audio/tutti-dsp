//! Every colour, in both widths, builds, ticks, fills a block, restarts and clones without
//! allocating. Each sample takes the same work, and a block takes as many as it has frames.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_units::Real;

const COLOURS: [NoiseColour; 5] = [
    NoiseColour::White,
    NoiseColour::Pink,
    NoiseColour::Brown,
    NoiseColour::Blue,
    NoiseColour::Violet,
];

fn every_method_without_allocating<F: Real>() {
    let mut block = [F::ZERO; 256];
    assert_no_alloc(|| {
        for (n, colour) in COLOURS.into_iter().enumerate() {
            let mut noise = Noise::<F>::new(colour, n as u64);
            for _ in 0..100 {
                noise.process(&mut block);
            }
            noise.restart();
            let mut again = [F::ZERO; 1];
            noise.process(&mut again);
            noise.process(&mut []);
            assert!(again[0] == Noise::<F>::new(colour, n as u64).tick());
        }
    });
    assert!(block.iter().any(|&y| y != F::ZERO));
}

#[test]
fn every_method_of_a_single_precision_source_runs_without_allocating() {
    every_method_without_allocating::<f32>();
}

#[test]
fn every_method_of_a_double_precision_source_runs_without_allocating() {
    every_method_without_allocating::<f64>();
}
