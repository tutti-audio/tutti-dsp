use super::*;
use crate::quantize;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, wide_signal};

fn controls(bits: f64, hold: f64) -> BitCrusherControls {
    BitCrusherControls {
        bits: BitDepth::new(bits).unwrap(),
        hold: HoldFactor::new(hold).unwrap(),
    }
}

fn crusher(width: ChannelCount, bits: f64, hold: f64) -> BitCrusher<f64> {
    BitCrusher::new(width, controls(bits, hold))
}

/// Runs the planar `input` (`width` planes of equal length) through `crusher` in blocks of `piece`
/// frames, and returns the planar output.
fn run(crusher: &mut BitCrusher<f64>, input: &[Vec<f64>], piece: usize) -> Vec<Vec<f64>> {
    let width = ChannelCount::clamped(input.len());
    let frames = input[0].len();
    let mut output = vec![vec![0.0; frames]; input.len()];
    let mut at = 0;
    while at < frames {
        let end = (at + piece).min(frames);
        let n = end - at;
        let x: Vec<f64> = input
            .iter()
            .flat_map(|p| p[at..end].iter().copied())
            .collect();
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(&x, width).unwrap(),
            PlanesMut::new(&mut y, width).unwrap(),
        )
        .unwrap();
        crusher.process(&mut block).unwrap();
        for (c, plane) in output.iter_mut().enumerate() {
            plane[at..end].copy_from_slice(&y[c * n..(c + 1) * n]);
        }
        at = end;
    }
    output
}

fn mono(x: Vec<f64>) -> Vec<Vec<f64>> {
    vec![x]
}

/// With no hold the output is `quantize` of the input, at each depth, whatever the cut of blocks.
#[test]
fn with_no_hold_the_output_is_the_quantized_input() {
    let x = noise(777, 3);
    for b in [1.0, 3.0, 8.0, 12.5, 24.0] {
        let y = run(
            &mut crusher(ChannelCount::MONO, b, 1.0),
            &mono(x.clone()),
            100,
        );
        for (&y, &x) in y[0].iter().zip(&x) {
            assert_eq!(y, quantize(x, BitDepth::new(b).unwrap()));
        }
    }
}

/// A sample-rate reducer by `N` holds each captured value for `N` frames: frame `k` of the output
/// is the quantized input frame `floor(k / N) N`.
#[test]
fn each_value_is_kept_for_its_factor() {
    let x = noise(500, 4);
    let bits = BitDepth::new(6.0).unwrap();
    for n in [1usize, 2, 3, 7, 16] {
        let y = run(
            &mut crusher(ChannelCount::MONO, 6.0, n as f64),
            &mono(x.clone()),
            500,
        );
        for (k, &y) in y[0].iter().enumerate() {
            assert_eq!(y, quantize(x[k / n * n], bits), "factor {n}, frame {k}");
        }
    }
}

/// The count of frames since the capture is continuous across blocks: any cut of the stream gives
/// the same bits.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let x = noise(1000, 5);
    let whole = run(
        &mut crusher(ChannelCount::MONO, 5.0, 7.0),
        &mono(x.clone()),
        1000,
    );
    for piece in [1, 3, 7, 8, 100, 999] {
        assert_eq!(
            whole,
            run(
                &mut crusher(ChannelCount::MONO, 5.0, 7.0),
                &mono(x.clone()),
                piece
            ),
            "piece {piece}"
        );
    }
}

/// Every channel captures on the same frames, and each holds its own value.
#[test]
fn every_channel_holds_on_the_same_frames() {
    let input = vec![noise(60, 6), noise(60, 7)];
    let y = run(&mut crusher(ChannelCount::STEREO, 16.0, 4.0), &input, 13);
    let bits = BitDepth::new(16.0).unwrap();
    for (c, plane) in y.iter().enumerate() {
        for (k, &y) in plane.iter().enumerate() {
            assert_eq!(
                y,
                quantize(input[c][k / 4 * 4], bits),
                "channel {c} frame {k}"
            );
        }
    }
}

/// The factor is read rounded, ties to even: 2.4 holds 2 frames, 2.6 holds 3, 2.5 holds 2 and 3.5
/// holds 4.
#[test]
fn the_hold_factor_is_read_rounded() {
    let x: Vec<f64> = (0..24).map(|k| f64::from(k) / 32.0).collect();
    for (factor, frames) in [(2.4, 2), (2.6, 3), (2.5, 2), (3.5, 4)] {
        let y = run(
            &mut crusher(ChannelCount::MONO, 32.0, factor),
            &mono(x.clone()),
            24,
        );
        for (k, &y) in y[0].iter().enumerate() {
            assert_eq!(y, x[k / frames * frames], "factor {factor}, frame {k}");
        }
    }
}

/// The depth is applied to the captured value every frame, so a depth that moves in a hold is heard at
/// once; a hold that grows waits for the new count, and one that shrinks captures at once.
#[test]
fn a_retarget_lands_whole_and_keeps_the_current_value() {
    let mut c = crusher(ChannelCount::MONO, 16.0, 8.0);
    let x = mono(vec![
        0.3, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9,
    ]);
    let first = run(&mut c, &mono(x[0][..3].to_vec()), 3);
    assert_eq!(
        first[0],
        vec![quantize(0.3, BitDepth::new(16.0).unwrap()); 3]
    );
    // The depth drops to 2 bits (a step of 0.5) in the middle of the hold of 0.3.
    c.retarget(&controls(2.0, 8.0));
    let second = run(&mut c, &mono(x[0][3..8].to_vec()), 5);
    assert_eq!(second[0], vec![0.5; 5]);
    // A hold of 2 frames, with 8 frames since the capture, captures on the next frame.
    c.retarget(&controls(2.0, 2.0));
    let third = run(&mut c, &mono(x[0][8..12].to_vec()), 4);
    assert_eq!(third[0], vec![1.0; 4]);
}

/// A 29-bit signal in `f64` passes a 32-bit crusher with no hold exactly.
#[test]
fn an_f64_crusher_at_thirty_two_bits_passes_a_wide_signal_exactly() {
    let x = wide_signal(256);
    let y = run(
        &mut crusher(ChannelCount::MONO, 32.0, 1.0),
        &mono(x.clone()),
        256,
    );
    assert_eq!(y[0], x);
}

/// A NaN is captured and passed on, and an infinity is clamped to the end level; the block that wrote
/// one is the last that holds it: the next block, at a hold far longer than the block, holds
/// nothing until it captures, so it is equal to a fresh crusher's on a block of zeros.
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c = crusher(ChannelCount::STEREO, 8.0, 1000.0);
        let first = run(&mut c, &[vec![bad, 0.2, 0.2], vec![0.4, 0.2, 0.2]], 3);
        assert_eq!(
            first[0].iter().filter(|y| y.is_finite()).count(),
            if bad.is_nan() { 0 } else { 3 }
        );
        assert!(
            first[1]
                .iter()
                .all(|&y| y == quantize(0.4, BitDepth::new(8.0).unwrap()))
        );
        let zeros = vec![vec![0.0; 16]; 2];
        let after = run(&mut c, &zeros, 16);
        // The finite channel keeps its captured value; the one that took the non-finite one is cleared.
        assert!(after[0].iter().all(|&y| y == 0.0), "{bad}");
        assert!(
            after[1]
                .iter()
                .all(|&y| y == quantize(0.4, BitDepth::new(8.0).unwrap()))
        );
        // A block of zeros through a fresh crusher is silent.
        let fresh = run(&mut crusher(ChannelCount::STEREO, 8.0, 1000.0), &zeros, 16);
        assert!(fresh.iter().flatten().all(|&y| y == 0.0));
    }
}

/// `reset` clears the captured values and keeps the position in the hold: a crusher that ran sound,
/// was reset and skipped is one that ran as many frames of silence, bit for bit.
#[test]
fn reset_keeps_the_frames_the_captures_fall_on() {
    let x: Vec<f64> = (0..200).map(|n| 0.01 * f64::from(n % 90 + 1)).collect();
    let fresh_crusher = || crusher(ChannelCount::STEREO, 8.0, 5.0);
    let both = |x: &[f64]| vec![x.to_vec(), x.to_vec()];
    for (sound, skipped) in [(17, 0), (17, 1), (61, 4), (61, 5), (17, 43)] {
        let mut ran = fresh_crusher();
        run(&mut ran, &both(&vec![0.0; sound + skipped]), 64);
        let mut reset = fresh_crusher();
        run(&mut reset, &both(&x[..sound]), 64);
        reset.reset();
        reset.advance(Samples::new(skipped));
        assert_eq!(
            run(&mut reset, &both(&x), 64),
            run(&mut ran, &both(&x), 64),
            "{sound} {skipped}"
        );
    }
}

/// After the input stops (a run of zeros), the captured value rings for at most `tail` frames: the
/// output is silent from there on, and the tail is reached by a value captured on the last frame.
#[test]
fn the_tail_covers_the_ring_out() {
    for factor in [1.0, 2.0, 5.0, 16.0] {
        let c = crusher(ChannelCount::MONO, 8.0, factor);
        let Tail::Finite(tail) = c.tail(tutti_units::Db::new(-60.0)) else {
            panic!("a finite hold has a finite tail");
        };
        assert_eq!(c.latency(), Latency::ZERO);
        // The input is 1.0 for `n` frames and then silence, at every phase of the capture.
        for n in 1..=20 {
            let mut x = vec![1.0; n];
            x.extend(vec![0.0; 64]);
            let y = run(&mut crusher(ChannelCount::MONO, 8.0, factor), &mono(x), 17);
            assert!(
                y[0][n - 1 + tail.get()..].iter().all(|&y| y == 0.0),
                "factor {factor}, {n} frames of input"
            );
        }
    }
}

#[test]
fn a_block_of_the_wrong_width_is_refused() {
    let mut c = crusher(ChannelCount::STEREO, 8.0, 1.0);
    let x = [0.0; 4];
    let mut y = [0.0; 4];
    let mut block = Block::new(
        Planes::new(&x, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut y, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert_eq!(
        c.process(&mut block),
        Err(BlockMismatch::Input {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        })
    );
}

/// The factor is read rounded to the nearest whole, ties to even, and is at least 1.
#[test]
fn the_hold_factor_is_read_rounded_ties_to_even() {
    for (factor, frames) in [
        (1.0, 1),
        (1.4, 1),
        (1.5, 2),
        (2.4, 2),
        (2.5, 2),
        (2.6, 3),
        (3.5, 4),
        (4_294_967_295.0, u32::MAX as usize),
    ] {
        assert_eq!(
            hold_frames(HoldFactor::new(factor).unwrap()),
            Samples::new(frames),
            "{factor}"
        );
    }
}

/// An `f32` crusher is `quantize` of the captured input in `f32`, frame by frame: with a hold of 3 the
/// output of frame `k` is `quantize(x[3 floor(k / 3)])`.
#[test]
fn an_f32_crusher_is_quantize_of_the_captured_input() {
    let x: Vec<f32> = (0..30).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut y = vec![0.0f32; 30];
    let mut crusher = BitCrusher::<f32>::new(ChannelCount::MONO, controls(5.0, 3.0));
    let mut block = Block::new(
        Planes::new(&x, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut y, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    crusher.process(&mut block).unwrap();
    for (k, &got) in y.iter().enumerate() {
        let want = quantize(x[3 * (k / 3)], BitDepth::new(5.0).unwrap());
        assert_eq!(got, want, "frame {k}");
    }
}

/// Both controls moving every four frames: the position in the hold is kept, so a longer hold
/// goes on repeating the value it has, a shorter one captures at once, and the value is
/// quantized at the depth of the period it is read in.
#[test]
fn controls_that_move_every_period_keep_the_captured_value_and_the_hold_position() {
    // Levels per unit of `b` bits are `2^(b-1)`.
    let periods: [(f64, f64, [f64; 4], [f64; 4]); 4] = [
        // Captures at frames 0 and 3, on eighths.
        (4.0, 3.0, [0.02, 0.14, 0.26, 0.38], [0.0, 0.0, 0.0, 0.375]),
        // 0.38 on quarters, and a hold of 8 keeps it.
        (3.0, 8.0, [0.8, 0.9, 1.0, 0.7], [0.5, 0.5, 0.5, 0.5]),
        // Past a hold of 2 already, so frame 8 captures; sixteenths.
        (
            5.0,
            2.0,
            [0.9, 0.44, 0.19, 0.07],
            [0.875, 0.875, 0.1875, 0.1875],
        ),
        // Every frame, on the levels -1, 0 and 1.
        (1.0, 1.0, [0.6, -0.7, 0.2, -0.9], [1.0, -1.0, 0.0, -1.0]),
    ];
    let mut crusher = crusher(ChannelCount::MONO, 8.0, 1.0);
    for (period, (bits, hold, input, want)) in periods.into_iter().enumerate() {
        crusher.retarget(&controls(bits, hold));
        let got = run(&mut crusher, &mono(input.to_vec()), 4);
        assert_eq!(got[0], want, "period {period}");
    }
}
