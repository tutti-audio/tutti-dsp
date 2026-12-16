use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, planar};
use tutti_units::StereoWidth;

use super::*;
use crate::testing::{channel, render};

const STEREO: ChannelCount = ChannelCount::STEREO;

/// The encoding is the half sum and the half difference, by definition.
#[test]
fn encoding_is_the_half_sum_and_the_half_difference() {
    let input = planar(2, 300);
    let out = render(STEREO, STEREO, &input, 300, |b| MidSide::Encode.process(b));
    let (l, r) = (channel(&input, STEREO, 0), channel(&input, STEREO, 1));
    let mid: Vec<f64> = l.iter().zip(r).map(|(l, r)| (l + r) / 2.0).collect();
    let side: Vec<f64> = l.iter().zip(r).map(|(l, r)| (l - r) / 2.0).collect();
    assert_close(channel(&out, STEREO, 0), &mid, 0.0);
    assert_close(channel(&out, STEREO, 1), &side, 0.0);
}

/// Where the sums are exact (samples that are small multiples of a power of two) the round trip
/// returns the input bit for bit.
#[test]
fn a_round_trip_is_exact_where_the_sums_are() {
    let input: Vec<f32> = (0..2 * 512)
        .map(|k| ((k * 37 + 11) % 1024) as f32 / 256.0 - 2.0)
        .collect();
    let coded = render(STEREO, STEREO, &input, 77, |b| MidSide::Encode.process(b));
    let back = render(STEREO, STEREO, &coded, 77, |b| MidSide::Decode.process(b));
    assert_eq!(back, input);
}

/// For any other signal the round trip is within a rounding of the larger channel.
#[test]
fn a_round_trip_is_within_a_rounding_for_any_signal() {
    for seed in [1u64, 2, 3] {
        let input: Vec<f32> = tutti_dsp_fixtures::noise(2 * 400, seed)
            .iter()
            .map(|&v| v as f32)
            .collect();
        let coded = render(STEREO, STEREO, &input, 64, |b| MidSide::Encode.process(b));
        let back = render(STEREO, STEREO, &coded, 64, |b| MidSide::Decode.process(b));
        assert_close(&back, &input, 2.0 * f64::from(f32::EPSILON));
    }
}

/// A block of the wrong width is refused before anything is written.
#[test]
fn a_block_that_is_not_stereo_is_refused() {
    let input = [0.0f32; 3];
    let mut output = [1.0f32; 3];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::from_count(3)).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::from_count(3)).unwrap(),
    )
    .unwrap();
    assert!(MidSide::Encode.process(&mut block).is_err());
    assert_eq!(output, [1.0; 3]);
}

fn widened(width: StereoWidth, input: &[f64], cut: usize) -> Vec<f64> {
    let mut widening = StereoWidening::<f64>::new(Samples::new(32));
    widening.retarget(width);
    widening.jump_to_target();
    render(STEREO, STEREO, input, cut, |b| widening.process(b))
}

/// `L' = M + w S`, `R' = M - w S`, by definition, at several widths.
#[test]
fn the_width_scales_the_side_and_keeps_the_mid() {
    let input = planar(2, 256);
    let (l, r) = (channel(&input, STEREO, 0), channel(&input, STEREO, 1));
    for w in [0.0, 0.5, 1.0, 2.0, 12.0] {
        let out = widened(StereoWidth::new(w).unwrap(), &input, 256);
        let left: Vec<f64> = l
            .iter()
            .zip(r)
            .map(|(l, r)| (l + r) / 2.0 + w * (l - r) / 2.0)
            .collect();
        let right: Vec<f64> = l
            .iter()
            .zip(r)
            .map(|(l, r)| (l + r) / 2.0 - w * (l - r) / 2.0)
            .collect();
        assert_close(channel(&out, STEREO, 0), &left, 1e-14);
        assert_close(channel(&out, STEREO, 1), &right, 1e-14);
    }
}

/// Width 0 is the mono sum and width 1 is the pair itself.
#[test]
fn width_zero_is_mono_and_width_one_is_the_pair() {
    let input = planar(2, 128);
    let mono = widened(StereoWidth::MONO, &input, 128);
    assert_close(channel(&mono, STEREO, 0), channel(&mono, STEREO, 1), 0.0);
    let same = widened(StereoWidth::NEUTRAL, &input, 128);
    assert_close(&same, &input, 1e-15);
}

/// Widening scales the side's energy by `w^2` and leaves the mid's alone.
#[test]
fn the_side_energy_scales_with_the_square_of_the_width() {
    let input = planar(2, 4096);
    let energy = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let side_of = |out: &[f64]| -> Vec<f64> {
        let (l, r) = (channel(out, STEREO, 0), channel(out, STEREO, 1));
        l.iter().zip(r).map(|(l, r)| (l - r) / 2.0).collect()
    };
    let before = energy(&side_of(&input));
    for w in [0.25, 1.5, 3.0] {
        let out = widened(StereoWidth::new(w).unwrap(), &input, 4096);
        assert!(
            (energy(&side_of(&out)) / before - w * w).abs() < 1e-12,
            "width {w}"
        );
    }
}

/// A width that ramps lands exactly after its steps, and the render is the same for any cut.
#[test]
fn a_moving_width_renders_the_same_bits_for_any_cut() {
    let input = planar(2, 500);
    let run = |cut: usize| {
        let mut widening = StereoWidening::<f64>::new(Samples::new(100));
        widening.retarget(StereoWidth::new(3.0).unwrap());
        render(STEREO, STEREO, &input, cut, |b| widening.process(b))
    };
    let whole = run(500);
    for cut in [1, 7, 64, 333] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
    // After the 100 steps the width is 3: frame 100 on is the formula at w = 3.
    let (l, r) = (channel(&input, STEREO, 0), channel(&input, STEREO, 1));
    let tail_left: Vec<f64> = (100..500)
        .map(|i| (l[i] + r[i]) / 2.0 + 3.0 * (l[i] - r[i]) / 2.0)
        .collect();
    assert_close(&channel(&whole, STEREO, 0)[100..], &tail_left, 1e-14);
}
