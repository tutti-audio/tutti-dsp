use super::*;
use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_units::Samples;

fn levels(planes: &[f32], channels: u16, frames: Range<usize>) -> Vec<f32> {
    let key = Planes::new(planes, ChannelCount::from_count(channels)).unwrap();
    let mut out = vec![9.0; frames.len()];
    key_levels(&key, frames, &mut out);
    out
}

/// The level of a frame is the loudest channel's magnitude there, whatever the sign.
#[test]
fn a_level_is_the_loudest_channels_magnitude() {
    let key = [0.5, -0.25, 0.0, 2.0, 0.1, -0.75]; // two planes of three frames
    assert_eq!(levels(&key, 2, 0..3), [2.0, 0.25, 0.75]);
    assert_eq!(levels(&key, 2, 1..3), [0.25, 0.75]);
}

/// A sample that is not finite reads as quiet, at both widths, so a detector's dB stays finite and
/// one such sample cannot push it to a state it takes seconds to leave; a finite sample past
/// `f32::MAX` reads as `f32::MAX`.
#[test]
fn a_sample_that_is_not_finite_is_quiet() {
    let key = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5, f32::MAX];
    assert_eq!(levels(&key, 1, 0..5), [0.0, 0.0, 0.0, 0.5, f32::MAX]);
    let wide = [f64::INFINITY, f64::NAN, 1.0e300, -1.0e300];
    let key = Planes::new(&wide, ChannelCount::MONO).unwrap();
    let mut out = [9.0f64; 4];
    key_levels(&key, 0..4, &mut out);
    assert_eq!(out, [0.0, 0.0, f64::from(f32::MAX), f64::from(f32::MAX)]);
}

/// A key with no channels is silent, and a NaN on one channel does not hide a sample on another.
#[test]
fn an_empty_key_is_silent_and_a_nan_does_not_hide_another_channel() {
    let mut out = [9.0f32; 3];
    key_levels(&Planes::default(), 0..0, &mut out[..0]);
    let mut out3 = [9.0f32; 2];
    let key = [f32::NAN, 0.25, 0.5, f32::NAN];
    key_levels(
        &Planes::new(&key, ChannelCount::STEREO).unwrap(),
        0..2,
        &mut out3,
    );
    assert_eq!(out3, [0.5, 0.25]);
    assert_eq!(out, [9.0; 3], "an empty range writes nothing");
}

const FRAMES: usize = 8;

/// A key with channels must hold the block's frames; the refusal names both counts and a key with
/// no channels (not connected) passes.
#[test]
fn a_key_must_hold_the_blocks_frames() {
    let input = [0.0f32; FRAMES];
    let mut output = [0.0f32; FRAMES];
    let block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    let long = [0.0f32; FRAMES + 1];
    assert_eq!(
        expect_key(&block, &Planes::mono(&long)),
        Err(BlockMismatch::Frames {
            expected: Samples::new(FRAMES),
            found: Samples::new(FRAMES + 1),
        })
    );
    let exact = [0.0f32; FRAMES];
    assert_eq!(expect_key(&block, &Planes::mono(&exact)), Ok(()));
    assert_eq!(
        expect_key(&block, &Planes::default()),
        Ok(()),
        "no key connected"
    );
}
