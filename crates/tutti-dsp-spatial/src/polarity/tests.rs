use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::planar;

use super::*;
use tutti_dsp_fixtures::{channel, render};

fn index(c: usize) -> ChannelIndex {
    ChannelIndex::new(c).unwrap()
}

/// An inverted channel is `-x` exactly (a negative zero and a NaN included) and the others are
/// copies.
#[test]
fn inverted_channels_are_negated_and_the_others_copied() {
    let width = ChannelCount::from_count(4);
    let polarity = Polarity::new(width, [index(1), index(3)]).unwrap();
    let mut input = planar(4, 64);
    input[64] = 0.0;
    input[65] = f64::NAN;
    let out = render(width, width, &input, 64, |_, b| {
        polarity.process(b).unwrap()
    });
    for c in 0..4 {
        let (x, y) = (channel(&input, width, c), channel(&out, width, c));
        for (x, y) in x.iter().zip(y) {
            if polarity.is_inverted(index(c)) {
                assert_eq!(y.to_bits(), (-x).to_bits(), "channel {c}");
            } else {
                assert_eq!(y.to_bits(), x.to_bits(), "channel {c}");
            }
        }
    }
}

/// `all` inverts every channel of a width, up to the 16 a bus holds.
#[test]
fn all_inverts_every_channel_of_the_width() {
    for n in [1usize, 2, 5, 16] {
        let width = ChannelCount::clamped(n);
        let polarity = Polarity::all(width);
        assert!((0..n).all(|c| polarity.is_inverted(index(c))), "{n}");
        assert!(!polarity.is_inverted(index(n)), "{n}");
    }
}

/// A channel the width lacks is refused by name, and a block of another width is refused.
#[test]
fn a_missing_channel_and_a_wrong_block_are_refused() {
    let err = Polarity::new(ChannelCount::STEREO, [index(0), index(2)]).unwrap_err();
    assert_eq!(
        err,
        ChannelOutOfRange {
            channel: index(2),
            width: ChannelCount::STEREO
        }
    );
    assert!(err.to_string().contains("channel 2"));
    let polarity = Polarity::all(ChannelCount::STEREO);
    let input = [0.5f32; 4];
    let mut output = [0.0f32; 8];
    let mut block = Block::new(
        Planes::mono(&input),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(polarity.process(&mut block).is_err());
    assert_eq!(output, [0.0; 8], "nothing is written");
}

/// Applying it twice is the identity: `-(-x) = x` bit for bit.
#[test]
fn twice_is_the_identity() {
    let width = ChannelCount::STEREO;
    let polarity = Polarity::all(width);
    let input = planar(2, 100);
    let once = render(width, width, &input, 33, |_, b| {
        polarity.process(b).unwrap()
    });
    let twice = render(width, width, &once, 33, |_, b| polarity.process(b).unwrap());
    assert_eq!(twice, input);
}
