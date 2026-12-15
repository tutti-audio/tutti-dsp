use super::*;
use tutti_units::Samples;

/// A pole of 0.5 halves each frame, so 2^-10 is reached after 10 frames; 6.020599913 dB per halving
/// puts 2^-10 at -20 log10(1024) dB.
#[test]
fn ring_frames_of_a_half_pole_to_two_to_the_minus_ten_is_ten() {
    let floor = Db::from_amplitude(tutti_units::Amplitude::new(1.0 / 1024.0).unwrap());
    assert!((ring_frames(0.5, floor).get() - 10.0).abs() < 1e-12);
}

#[test]
fn ring_frames_edges_are_instant_for_pole_zero_and_never_for_pole_one() {
    assert_eq!(ring_frames(0.0, Db::new(-60.0)), SampleSpan::MIN);
    assert_eq!(ring_frames(1.0, Db::new(-60.0)), SampleSpan::MAX);
    assert_eq!(ring_frames(2.0, Db::new(-60.0)), SampleSpan::MAX);
    assert_eq!(
        ring_frames(0.5, Db::new(6.0)),
        SampleSpan::MIN,
        "a floor above 0 dB is reached"
    );
    assert_eq!(ring_frames(f64::NAN, Db::new(-60.0)), SampleSpan::MIN);
}

/// A span rounds up to the whole frames a caller needs, and one that never ends stops at the
/// largest count.
#[test]
fn a_span_rounds_up_to_whole_frames() {
    assert_eq!(
        ring_frames(0.5, Db::new(-60.0)).to_samples_ceil(),
        Samples::new(10)
    );
    assert_eq!(
        ring_frames(1.0, Db::new(-60.0)).to_samples_ceil(),
        Samples::new(usize::MAX)
    );
}
