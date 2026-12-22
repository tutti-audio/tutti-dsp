//! Each formula at points whose result is known without the code under test, and the rule for a
//! value that is not finite.

use super::Offset;

const UNITS: [Offset; 3] = [Offset::Linear, Offset::Octaves, Offset::Decibels];

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "got {got}, want {want}"
    );
}

#[test]
fn linear_adds_the_offset_to_the_value() {
    assert_eq!(Offset::Linear.apply(0.25, 0.5), 0.75);
    assert_eq!(Offset::Linear.apply(0.25, -0.5), -0.25);
    assert_eq!(Offset::Linear.apply(3.0, 0.0), 3.0);
}

#[test]
fn octaves_scales_the_value_by_two_to_the_offset() {
    assert_eq!(Offset::Octaves.apply(1_000.0, 1.0), 2_000.0);
    assert_eq!(Offset::Octaves.apply(1_000.0, -1.0), 500.0);
    assert_eq!(Offset::Octaves.apply(440.0, 2.0), 1_760.0);
    close(
        Offset::Octaves.apply(1_000.0, 0.5),
        1_000.0 * core::f64::consts::SQRT_2,
    );
}

#[test]
fn decibels_scales_the_value_by_ten_to_the_offset_over_twenty() {
    close(Offset::Decibels.apply(0.5, 20.0), 5.0);
    close(Offset::Decibels.apply(2.0, -20.0), 0.2);
    close(Offset::Decibels.apply(1.0, 40.0), 100.0);
    // 6.0206 dB is a doubling of the amplitude: 20 log10(2).
    close(
        Offset::Decibels.apply(
            1.0,
            20.0 * core::f64::consts::LN_2 / core::f64::consts::LN_10,
        ),
        2.0,
    );
}

#[test]
fn an_offset_of_zero_moves_nothing_in_any_unit() {
    for unit in UNITS {
        assert_eq!(unit.apply(123.456, 0.0).to_bits(), 123.456f64.to_bits());
        assert_eq!(unit.apply(0.0, 0.0).to_bits(), 0.0f64.to_bits());
    }
}

#[test]
fn a_nan_or_infinite_offset_returns_the_value_unchanged() {
    for unit in UNITS {
        for offset in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(unit.apply(440.0, offset), 440.0, "{unit:?} {offset}");
        }
    }
}

#[test]
fn an_offset_whose_result_overflows_returns_the_value_unchanged() {
    assert_eq!(Offset::Octaves.apply(1_000.0, 5_000.0), 1_000.0);
    assert_eq!(Offset::Decibels.apply(1_000.0, 100_000.0), 1_000.0);
    assert_eq!(Offset::Linear.apply(f64::MAX, f64::MAX), f64::MAX);
}

#[test]
fn a_zero_value_stays_zero_where_the_scale_overflows() {
    // `0 * inf` is NaN, which would reach a clamp that keeps NaN.
    assert_eq!(Offset::Octaves.apply(0.0, 5_000.0), 0.0);
}
