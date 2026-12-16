use super::*;
use tutti_buffers::{BufferError, PlanesMut};

const FRAMES: usize = 8;
/// What the output holds before a call: a processor that wrote nothing leaves it.
const UNTOUCHED: f32 = 7.0;

/// `process` over a block of `channels_in` planes of ones in and `channels_out` planes of
/// [`UNTOUCHED`] out: its result, and the output it left behind.
fn run(
    channels_in: usize,
    channels_out: usize,
    process: impl FnOnce(&mut Block<'_, f32>) -> Result<(), BlockMismatch>,
) -> (Result<(), BlockMismatch>, Vec<f32>) {
    let input = vec![1.0f32; FRAMES * channels_in];
    let mut output = vec![UNTOUCHED; FRAMES * channels_out];
    let result = {
        let mut block = Block::new(
            Planes::new(&input, ChannelCount::try_from(channels_in).unwrap()).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::try_from(channels_out).unwrap()).unwrap(),
        )
        .unwrap();
        process(&mut block)
    };
    (result, output)
}

fn width(channels: usize) -> ChannelCount {
    ChannelCount::try_from(channels).unwrap()
}

/// The input is checked before the output: a block wrong on both sides names the input.
#[test]
fn the_input_is_checked_before_the_output() {
    let (result, _) = run(1, 1, |block| expect_widths(block, width(2), width(2)));
    assert_eq!(
        result,
        Err(BlockMismatch::Input {
            expected: width(2),
            found: width(1)
        })
    );
}

/// `expect_output` looks at the output alone: a mixdown takes any input.
#[test]
fn a_mixdown_checks_only_the_output() {
    for input in [1, 2, 3, 20] {
        let (result, _) = run(input, 2, |block| expect_output(block, width(2)));
        assert_eq!(result, Ok(()), "{input} channels in");
        let (result, _) = run(input, 1, |block| expect_output(block, width(2)));
        assert_eq!(
            result,
            Err(BlockMismatch::Output {
                expected: width(2),
                found: width(1)
            }),
            "{input} channels in"
        );
    }
}

/// An instrument has no input: a block with an empty input has the width an instrument expects.

#[test]
fn an_empty_side_is_a_width_of_its_own() {
    let mut output = [0.0f32; 8];
    let mut block = Block::new(
        Planes::default(),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert_eq!(
        expect_widths(&mut block, ChannelCount::EMPTY, ChannelCount::STEREO),
        Ok(())
    );
    assert_eq!(
        expect_widths(&mut block, ChannelCount::MONO, ChannelCount::STEREO),
        Err(BlockMismatch::Input {
            expected: ChannelCount::MONO,
            found: ChannelCount::EMPTY
        })
    );
}

/// A key at another frame count is refused; one at the block's frames, or none, is taken.
#[test]
fn a_key_must_hold_the_blocks_frames() {
    let key = vec![0.0f32; FRAMES + 1];
    let (result, out) = run(1, 1, |block| {
        expect_key(block, &Planes::new(&key, ChannelCount::MONO).unwrap())
    });
    assert_eq!(
        result,
        Err(BlockMismatch::Key {
            block: Samples::new(FRAMES),
            found: Samples::new(FRAMES + 1),
        })
    );
    assert!(out.iter().all(|&y| y == UNTOUCHED));
    let key = vec![0.0f32; FRAMES];
    let (result, _) = run(1, 1, |block| {
        expect_key(block, &Planes::new(&key, ChannelCount::MONO).unwrap())
    });
    assert_eq!(result, Ok(()));
    let (result, _) = run(1, 1, |block| expect_key(block, &Planes::default()));
    assert_eq!(result, Ok(()), "no key connected");
}

/// `Block` refuses an input and an output at two frame counts, so a processor taking one never
/// meets that case and has no variant for it.
#[test]
fn a_block_cannot_have_unequal_frames() {
    let input = vec![0.0f32; FRAMES];
    let mut output = vec![0.0f32; FRAMES + 1];
    let err = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, BufferError::LengthMismatch { .. }), "{err:?}");
}

/// NaN and both infinities are not finite; the extremes of the format are.
#[test]
fn a_nan_or_an_infinity_is_not_finite() {
    assert!(all_finite::<f32>(&[]));
    assert!(all_finite(&[
        0.0f64,
        -0.0,
        f64::MAX,
        f64::MIN_POSITIVE / 2.0
    ]));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in 0..3 {
            let mut words = [1.0f32; 3];
            words[at] = bad;
            assert!(!all_finite(&words), "{bad} at {at}");
        }
    }
}
