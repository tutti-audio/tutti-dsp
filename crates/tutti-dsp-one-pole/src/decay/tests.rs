use super::*;

const RATE: f64 = 48_000.0;

fn rate() -> SampleRate {
    SampleRate::new(RATE).unwrap()
}

/// A pole of 0.5 halves each frame, so 2^-10 is reached after 10 frames; 6.020599913 dB per halving
/// puts 2^-10 at -20 log10(1024) dB.
#[test]
fn ring_frames_of_a_half_pole_to_two_to_the_minus_ten_is_ten() {
    let floor = Db::from_amplitude(tutti_units::Amplitude::new(1.0 / 1024.0).unwrap());
    assert!((ring_frames(0.5, floor) - 10.0).abs() < 1e-12);
}

#[test]
fn ring_frames_edges_are_instant_for_pole_zero_and_never_for_pole_one() {
    assert_eq!(ring_frames(0.0, Db::new(-60.0)), 0.0);
    assert_eq!(ring_frames(1.0, Db::new(-60.0)), f64::INFINITY);
    assert_eq!(
        ring_frames(0.5, Db::new(6.0)),
        0.0,
        "a floor above 0 dB is reached"
    );
}

/// `exp(-2 pi fc / fs)` for fc = fs / (2 pi) is `exp(-1)`.
#[test]
fn cutoff_pole_at_rate_over_two_pi_is_exp_minus_one() {
    let fc = Hz::new(RATE / core::f64::consts::TAU);
    assert!((cutoff_pole(fc, rate()) - (-1.0f64).exp()).abs() <= f64::EPSILON);
}

/// The complement and the pole sum to one, and the complement keeps its relative precision where
/// `1 - pole` has none: a 1 Hz cutoff at 192 kHz has `c = 3.27e-5`, and a 1 mHz one `3.27e-8`.
#[test]
fn the_complement_is_one_minus_the_pole_without_the_cancellation() {
    let fc = Hz::new(RATE / core::f64::consts::TAU);
    let sum = cutoff_pole(fc, rate()) + cutoff_complement(fc, rate());
    assert!((sum - 1.0).abs() <= f64::EPSILON);
    let rate = SampleRate::HZ_192000;
    for hz in [1.0, 1e-3] {
        let angle = core::f64::consts::TAU * hz / rate.get();
        // `-expm1(-x) = x - x^2/2 + x^3/6 - x^4/24`, to a relative error under `x^4 / 120`.
        let series = angle - angle.powi(2) / 2.0 + angle.powi(3) / 6.0 - angle.powi(4) / 24.0;
        let got = cutoff_complement(Hz::new(hz), rate);
        assert!(
            ((got - series) / series).abs() < 1e-15,
            "{hz} Hz: {got} vs {series}"
        );
    }
}
