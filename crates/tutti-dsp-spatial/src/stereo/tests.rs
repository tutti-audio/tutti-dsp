use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, planar};
use tutti_units::StereoWidth;

use super::*;
use tutti_dsp_fixtures::{channel, render};

const STEREO: ChannelCount = ChannelCount::STEREO;

/// The encoding is the half sum and the half difference, by definition.
#[test]
fn encoding_is_the_half_sum_and_the_half_difference() {
    let input = planar(2, 300);
    let out = render(STEREO, STEREO, &input, 300, |_, b| {
        MidSide::Encode.process(b).unwrap()
    });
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
    let coded = render(STEREO, STEREO, &input, 77, |_, b| {
        MidSide::Encode.process(b).unwrap()
    });
    let back = render(STEREO, STEREO, &coded, 77, |_, b| {
        MidSide::Decode.process(b).unwrap()
    });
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
        let coded = render(STEREO, STEREO, &input, 64, |_, b| {
            MidSide::Encode.process(b).unwrap()
        });
        let back = render(STEREO, STEREO, &coded, 64, |_, b| {
            MidSide::Decode.process(b).unwrap()
        });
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
    render(STEREO, STEREO, input, cut, |_, b| {
        widening.process(b).unwrap()
    })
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
        render(STEREO, STEREO, &input, cut, |_, b| {
            widening.process(b).unwrap()
        })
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

/// A width that moves is a line over the steps: frame `k - 1` is at step `k`, so the left channel of
/// a pair with only a side (`L = 1`, `R = -1`) reads `1 + (w - 1) k / n`, and `w` from step `n` on.
#[test]
fn a_moving_width_is_a_line_that_lands_on_its_target() {
    let (n, target) = (20usize, 3.0);
    let mut input = vec![1.0f64; 60];
    input[60 / 2..].fill(-1.0);
    let mut widening = StereoWidening::<f64>::new(Samples::new(n));
    widening.retarget(StereoWidth::new(target).unwrap());
    let out = render(STEREO, STEREO, &input, 7, |_, b| {
        widening.process(b).unwrap()
    });
    for (i, &left) in channel(&out, STEREO, 0).iter().enumerate() {
        let want = 1.0 + (target - 1.0) * ((i + 1).min(n) as f64) / n as f64;
        assert!(
            (left - want).abs() < 1e-12,
            "frame {i}: {left}, want {want}"
        );
    }
}

/// A width sent again before every block is the target already set, so the ramp keeps going and lands
/// at its step count: a retarget that restarted the ramp would still be short of it.
#[test]
fn a_width_sent_again_every_block_lands_in_the_steps() {
    let (n, target) = (64usize, 3.0);
    let input: Vec<f64> = (0..2 * 256)
        .map(|k| if k < 256 { 1.0 } else { -1.0 })
        .collect();
    let mut widening = StereoWidening::<f64>::new(Samples::new(n));
    let out = render(STEREO, STEREO, &input, 16, |_, b| {
        widening.retarget(StereoWidth::new(target).unwrap());
        widening.process(b).unwrap();
    });
    for (i, &left) in channel(&out, STEREO, 0).iter().enumerate() {
        let want = 1.0 + (target - 1.0) * ((i + 1).min(n) as f64) / n as f64;
        assert!(
            (left - want).abs() < 1e-12,
            "frame {i}: {left}, want {want}"
        );
    }
}

/// A width that is NaN or infinite is no width: the range type refuses it, so the ramp has none to
/// take.
#[test]
fn a_width_that_is_not_finite_is_refused() {
    for width in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(StereoWidth::new(width).is_none());
    }
}

/// `advance` is a run of silence, bit for bit, wherever in the ramp it ends.
#[test]
fn advance_matches_rendering_silence_along_the_ramp() {
    let x = planar(2, 64);
    let run = |w: &mut StereoWidening<f64>, input: &[f64]| {
        render(STEREO, STEREO, input, 61, |_, b| w.process(b).unwrap())
    };
    for skipped in [0usize, 1, 31, 32, 33, 1_000] {
        let mut ran = StereoWidening::<f64>::new(Samples::new(32));
        ran.retarget(StereoWidth::new(3.0).unwrap());
        let mut skip = ran.clone();
        run(&mut ran, &vec![0.0; 2 * skipped]);
        skip.advance(Samples::new(skipped));
        assert_eq!(run(&mut skip, &x), run(&mut ran, &x), "{skipped}");
    }
}

/// At a width of exactly 1 each frame is the input bit for bit, from the start and from the frame
/// a ramp arrives there; the frames of the ramp before it are not. The pair is one whose mid and
/// side cannot rebuild it: `1.0` and `1e-9` in `f32`, and a zero's sign.
#[test]
fn a_width_of_one_passes_the_pair_bit_for_bit() {
    let frames = 16;
    let input: Vec<f32> = [1.0f32, -0.0]
        .into_iter()
        .flat_map(|first| (0..frames).map(move |i| if i % 2 == 0 { first } else { 1e-9 }))
        .collect();
    let run = |widening: &mut StereoWidening<f32>| {
        let mut output = vec![0.0f32; input.len()];
        let mut block = tutti_buffers::Block::new(
            Planes::new(&input, STEREO).unwrap(),
            PlanesMut::new(&mut output, STEREO).unwrap(),
        )
        .unwrap();
        widening.process(&mut block).unwrap();
        output
    };
    let bits = |samples: &[f32]| samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>();

    let mut fresh = StereoWidening::<f32>::new(Samples::new(4));
    assert_eq!(bits(&run(&mut fresh)), bits(&input));

    let mut arriving = StereoWidening::<f32>::new(Samples::new(4));
    arriving.retarget(StereoWidth::MONO);
    arriving.jump_to_target();
    arriving.retarget(StereoWidth::NEUTRAL);
    let out = run(&mut arriving);
    // The fourth step, frame 3, is the target.
    assert_ne!(out[2], input[2]);
    for channel in [0, frames] {
        assert_eq!(
            bits(&out[channel + 3..channel + frames]),
            bits(&input[channel + 3..channel + frames])
        );
    }
}
