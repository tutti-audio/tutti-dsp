use core::num::NonZeroUsize;
use std::vec::Vec;

use tutti_units::Samples;

use super::*;
use crate::rms;

fn blocks_of(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// Fixed noise in [-1, 1), from a linear congruential generator.
fn noise(len: usize) -> Vec<f32> {
    let mut state = 1_u32;
    let next = |_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state as i32 as f32 / 2_147_483_648.0
    };
    (0..len).map(next).collect()
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 4.0 * f32::EPSILON * a.abs().max(b.abs())
}

/// Each block against its own samples, with a last block that is full and one that is not.
#[test]
fn a_block_has_the_extent_and_level_of_its_samples() {
    let samples = noise(1_000);
    for per_block in [1, 3, 8, 64, 333, 5_000] {
        let waveform = Waveform::new(&samples, blocks_of(per_block));
        assert_eq!(waveform.blocks().len(), 1_000_usize.div_ceil(per_block));
        assert_eq!(waveform.len(), Samples::new(1_000));
        for (block, of) in waveform.blocks().iter().zip(samples.chunks(per_block)) {
            assert_eq!(block.min, of.iter().copied().fold(f32::INFINITY, f32::min));
            assert_eq!(block.max, of.iter().copied().fold(-f32::INFINITY, f32::max));
            assert!(close(block.rms, rms(of).get() as f32));
        }
    }
}

/// A block with no sample above zero does not reach up to it.
#[test]
fn an_offset_stays_off_zero() {
    let block = Waveform::new(&[-0.5f32; 10], blocks_of(10)).blocks()[0];
    assert_eq!((block.min, block.max, block.rms), (-0.5, -0.5, 0.5));
}

#[test]
fn no_samples_have_no_blocks() {
    let waveform = Waveform::new::<f32>(&[], blocks_of(4));
    assert!(waveform.is_empty() && waveform.blocks().is_empty());
    assert_eq!(
        waveform.zoomed_out(blocks_of(2)),
        Waveform::new::<f32>(&[], blocks_of(8))
    );
}

#[test]
fn the_pieces_do_not_change_the_result() {
    let samples = noise(2_000);
    for per_block in [1, 7, 256, 3_000] {
        let whole = Waveform::new(&samples, blocks_of(per_block));
        for piece in [1, 5, 8, 100, 257] {
            let mut builder = WaveformBuilder::new(blocks_of(per_block));
            for samples in samples.chunks(piece) {
                builder.push(samples);
                let full = builder.blocks();
                assert_eq!(full, &whole.blocks()[..full.len()]);
            }
            assert_eq!(builder.finish(), whole, "{per_block} in pieces of {piece}");
        }
    }
}

/// The last block is shorter: its level counts by its length, once and again.
#[test]
fn zooming_out_is_measuring_longer_blocks() {
    let mut samples = noise(1_003);
    samples[1_000..].fill(1.0);
    let fine = Waveform::new(&samples, blocks_of(8));
    for factor in [1, 2, 5, 1_000] {
        for (coarse, times) in [
            (fine.zoomed_out(blocks_of(factor)), factor),
            (
                fine.zoomed_out(blocks_of(factor)).zoomed_out(blocks_of(3)),
                factor * 3,
            ),
        ] {
            let measured = Waveform::new(&samples, blocks_of(8 * times));
            assert_eq!(coarse.samples_per_block(), measured.samples_per_block());
            assert_eq!(coarse.len(), measured.len());
            assert_eq!(coarse.blocks().len(), measured.blocks().len());
            for (a, b) in coarse.blocks().iter().zip(measured.blocks()) {
                assert_eq!((a.min, a.max), (b.min, b.max));
                assert!(close(a.rms, b.rms), "{a:?} {b:?}");
            }
        }
    }
}

/// Two channels that add up to silence are both seen.
#[test]
fn a_union_does_not_cancel() {
    let left = Waveform::new(&[0.5f32, 0.25], blocks_of(2)).blocks()[0];
    let right = Waveform::new(&[-0.5f32, -0.25], blocks_of(2)).blocks()[0];
    let both = WaveformBlock::union(&[left, right]);
    assert_eq!((both.min, both.max), (-0.5, 0.5));
    assert!(close(both.rms, left.rms));
}

#[test]
fn a_sample_that_is_none_counts_as_zero() {
    let samples = [f64::NAN, 1.0, f64::INFINITY, f64::NEG_INFINITY];
    let block = Waveform::new(&samples, blocks_of(4)).blocks()[0];
    assert_eq!((block.min, block.max, block.rms), (0.0, 1.0, 0.5));
    let huge = Waveform::new(&[f64::MAX, f64::MIN], blocks_of(2)).blocks()[0];
    assert_eq!(
        huge,
        WaveformBlock {
            min: f32::MIN,
            max: f32::MAX,
            rms: f32::MAX
        }
    );
}

/// The sums before rounding to `f32`, which would hide a difference.
#[test]
fn the_pieces_do_not_change_the_sums() {
    let samples = noise(1_003);
    let sums = |piece: usize| {
        let mut builder = WaveformBuilder::new(blocks_of(5_000));
        samples
            .chunks(piece)
            .for_each(|samples| builder.push(samples));
        let Sums {
            min,
            max,
            squares,
            count,
        } = builder.open;
        (
            min.map(f64::to_bits),
            max.map(f64::to_bits),
            squares.map(f64::to_bits),
            count,
        )
    };
    for piece in [1, 3, 5, 8, 100, 257] {
        assert_eq!(sums(piece), sums(samples.len()), "in pieces of {piece}");
    }
}

#[test]
fn every_channel_counts_alike_in_a_union() {
    let level = |rms: f32| WaveformBlock {
        min: -rms,
        max: rms,
        rms,
    };
    for blocks in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]] {
        let union = WaveformBlock::union(&blocks.map(level));
        assert!(close(union.rms, (1.0_f32 / 3.0).sqrt()));
    }
    let high = WaveformBlock {
        min: 0.5,
        max: 0.75,
        rms: 0.6,
    };
    assert_eq!(WaveformBlock::union(&[high]).min, 0.5);
    assert_eq!(WaveformBlock::union(&[]), WaveformBlock::default());
}
