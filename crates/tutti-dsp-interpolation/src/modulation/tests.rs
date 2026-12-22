//! A signal's reading at each frame, its length check and the rule for a frame that is not finite.

use tutti_buffers::BlockMismatch;
use tutti_units::Samples;

use crate::{Modulation, Offset};

#[test]
fn each_frame_moves_the_base_by_the_law_exactly() {
    let frames = [0.0f32, 0.5, -0.25, 2.0];
    let linear = Modulation {
        law: Offset::Linear,
        frames: &frames,
    };
    let octaves = Modulation {
        law: Offset::Octaves,
        frames: &frames,
    };
    let decibels = Modulation {
        law: Offset::Decibels,
        frames: &[0.0f64, 20.0, -20.0],
    };
    for (i, &x) in frames.iter().enumerate() {
        assert_eq!(linear.apply(3.0, i), 3.0 + f64::from(x));
        assert_eq!(octaves.apply(3.0, i), 3.0 * f64::from(x).exp2());
    }
    assert_eq!(decibels.apply(0.5, 0), 0.5);
    assert!((decibels.apply(0.5, 1) - 5.0).abs() < 1e-12);
    assert!((decibels.apply(0.5, 2) - 0.05).abs() < 1e-12);
}

#[test]
fn a_frame_that_is_not_finite_is_the_base() {
    let frames = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    for law in [Offset::Linear, Offset::Octaves, Offset::Decibels] {
        let m = Modulation {
            law,
            frames: &frames,
        };
        for i in 0..3 {
            assert_eq!(m.apply(7.0, i), 7.0, "{law:?} frame {i}");
        }
    }
    // A finite frame whose result overflows is the base too.
    let big = [f32::MAX];
    let m = Modulation {
        law: Offset::Octaves,
        frames: &big,
    };
    assert_eq!(m.apply(1.0, 0), 1.0);
}

#[test]
fn a_signal_of_zeros_is_the_base_bit_for_bit() {
    let zeros = [0.0f32; 4];
    for law in [Offset::Linear, Offset::Octaves, Offset::Decibels] {
        let m = Modulation {
            law,
            frames: &zeros,
        };
        for base in [0.0f64, 1.0, 0.123_456_789, 48_000.5] {
            assert_eq!(m.apply(base, 2).to_bits(), base.to_bits());
        }
    }
}

#[test]
fn a_signal_shorter_than_the_frames_is_refused_naming_both() {
    let frames = [0.0f32; 7];
    let m = Modulation {
        law: Offset::Linear,
        frames: &frames,
    };
    assert_eq!(
        m.check(Samples::new(8)),
        Err(BlockMismatch::Frames {
            expected: Samples::new(8),
            found: Samples::new(7)
        })
    );
    assert_eq!(m.check(Samples::new(7)), Ok(()));
    assert_eq!(m.check(Samples::new(3)), Ok(()));
}

#[test]
fn a_signal_is_zero_over_the_frames_asked_and_only_there() {
    let mut frames = [0.0f32, -0.0, 0.0, 0.0, 1e-30];
    let modulation = |frames: &[f32]| {
        Modulation {
            law: Offset::Octaves,
            frames,
        }
        .is_zero(Samples::new(4))
    };
    assert!(modulation(&frames));
    for (i, bad) in [
        (0, 1e-30f32),
        (3, f32::NAN),
        (2, f32::INFINITY),
        (1, -1e-30),
    ] {
        let keep = frames[i];
        frames[i] = bad;
        assert!(!modulation(&frames), "frame {i} = {bad}");
        frames[i] = keep;
    }
    // Shorter than asked is not zero; none asked is.
    let z = Modulation {
        law: Offset::Linear,
        frames: &[0.0f32; 3],
    };
    assert!(!z.is_zero(Samples::new(4)));
    assert!(z.is_zero(Samples::new(3)));
    assert!(z.is_zero(Samples::new(0)));
}
