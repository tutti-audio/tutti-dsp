use super::*;
use tutti_units::Samples;

/// A pole of 0.5 halves each frame, so 2^-10 is reached after 10 frames; 6.020599913 dB per halving
/// puts 2^-10 at -20 log10(1024) dB.
#[test]
fn ring_of_a_half_pole_to_two_to_the_minus_ten_is_ten() {
    let floor = Db::from_amplitude(tutti_units::Amplitude::new(1.0 / 1024.0).unwrap());
    assert!((ring(0.5, floor).get() - 10.0).abs() < 1e-12);
}

#[test]
fn ring_edges_are_instant_for_pole_zero_and_never_for_pole_one() {
    assert_eq!(ring(0.0, Db::new(-60.0)), SampleSpan::MIN);
    assert_eq!(ring(1.0, Db::new(-60.0)), SampleSpan::MAX);
    assert_eq!(ring(2.0, Db::new(-60.0)), SampleSpan::MAX);
    assert_eq!(
        ring(0.5, Db::new(6.0)),
        SampleSpan::MIN,
        "a floor above 0 dB is reached"
    );
    assert_eq!(ring(f64::NAN, Db::new(-60.0)), SampleSpan::MIN);
}

/// A span rounds up to the whole frames a caller needs, and one that never ends stops at the
/// largest count.
#[test]
fn a_span_rounds_up_to_whole_frames() {
    assert_eq!(
        ring(0.5, Db::new(-60.0)).to_samples_ceil(),
        Samples::new(10)
    );
    assert_eq!(
        ring(1.0, Db::new(-60.0)).to_samples_ceil(),
        Samples::new(usize::MAX)
    );
}

/// The sum of the terms past `n` is `pole^n / (1 - pole)`: a pole of 0.5 to 2^-10 of the sum takes the
/// ten terms of `ring` and one more, and the edges are `ring`'s.
#[test]
fn ring_summed_is_the_frames_to_the_floor_of_the_sum_of_what_follows() {
    let floor = Db::from_amplitude(tutti_units::Amplitude::new(1.0 / 1024.0).unwrap());
    assert!((ring_summed(0.5, floor).get() - 11.0).abs() < 1e-12);
    // At 0.9: 0.9^n / 0.1 at 1e-3 is n = ln(1e-4) / ln(0.9).
    let want = (1e-4f64).ln() / 0.9f64.ln();
    assert!((ring_summed(0.9, Db::new(-60.0)).get() - want).abs() < 1e-9);
    assert_eq!(ring_summed(0.0, Db::new(-60.0)), SampleSpan::MIN);
    assert_eq!(ring_summed(1.0, Db::new(-60.0)), SampleSpan::MAX);
    assert_eq!(ring_summed(f64::NAN, Db::new(-60.0)), SampleSpan::MIN);
}
