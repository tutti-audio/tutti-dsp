use super::*;
use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// 3-4-5, and the magnitude is exact where `hypot` is: a bin on an axis is its own absolute value.
#[test]
fn the_magnitude_of_a_345_triangle_is_5() {
    assert_eq!(magnitude(Complex::new(3.0f32, 4.0)), 5.0);
    assert_eq!(magnitude(Complex::new(-3.0f64, -4.0)), 5.0);
    assert_eq!(magnitude(Complex::new(0.0f64, -2.5)), 2.5);
    assert_eq!(magnitude(Complex::new(0.0f32, 0.0)), 0.0);
}

/// `re^2 + im^2` would overflow `f32`; the magnitude is taken at `f64` and does not, and it does
/// not underflow where the squares would at `f64`.
#[test]
fn the_magnitude_is_widened_and_does_not_overflow_or_underflow() {
    let big = f32::MAX;
    let want = f64::from(big) * core::f64::consts::SQRT_2;
    assert!((magnitude(Complex::new(big, big)) - want).abs() <= want * 1e-15);
    let tiny = 1e-200f64;
    assert!(
        (magnitude(Complex::new(tiny, tiny)) - tiny * core::f64::consts::SQRT_2).abs() < 1e-214
    );
    assert!(magnitude(Complex::new(f64::NAN, 1.0)).is_nan());
    assert_eq!(
        magnitude(Complex::new(f64::INFINITY, f64::NAN)),
        f64::INFINITY
    );
}

/// The phase is the angle from the positive real axis, from `-pi` to `pi`, at the four axes and the
/// four diagonals.
#[test]
fn the_phase_is_the_angle_from_the_real_axis() {
    let at = |re: f64, im: f64| phase(Complex::new(re, im));
    assert_eq!(at(1.0, 0.0), 0.0);
    assert_eq!(at(0.0, 1.0), FRAC_PI_2);
    assert_eq!(at(0.0, -1.0), -FRAC_PI_2);
    assert_eq!(at(-1.0, 0.0), PI);
    assert_eq!(at(1.0, 1.0), FRAC_PI_4);
    assert_eq!(at(-1.0, 1.0), 3.0 * FRAC_PI_4);
    assert_eq!(at(-1.0, -1.0), -3.0 * FRAC_PI_4);
    assert_eq!(phase(Complex::new(0.0f32, 1.0)), FRAC_PI_2);
    assert_eq!(
        at(-1.0, -0.0),
        -PI,
        "the sign of a zero imaginary part picks the side of the cut"
    );
}

/// A bin is its magnitude and phase: `m e^(j p)` returns the bin to rounding, at both widths.
#[test]
fn magnitude_and_phase_rebuild_the_bin() {
    for (re, im) in [(0.3f64, -1.7), (-2.0, 0.25), (5.0, 5.0), (-0.001, -0.002)] {
        let bin = Complex::new(re, im);
        let (m, p) = (magnitude(bin), phase(bin));
        assert!((m * libm::cos(p) - re).abs() < 1e-14 * m);
        assert!((m * libm::sin(p) - im).abs() < 1e-14 * m);
    }
}

/// The platform's `norm` and `arg` agree with `libm`'s to a few ulps: what the bench trades
/// speed against is not a different answer.
#[test]
fn libm_and_the_platforms_functions_agree_to_rounding() {
    for k in 0..2048 {
        let k = f64::from(k);
        let bin = Complex::new((k * 0.37).sin() * 3.0, (k * 0.11).cos() * 2.0);
        let (m, n) = (magnitude(bin), bin.norm());
        assert!(
            (m - n).abs() <= 4.0 * f64::EPSILON * n,
            "bin {k}: {m} vs {n}"
        );
        assert!(
            (phase(bin) - bin.arg()).abs() <= 8.0 * f64::EPSILON * PI,
            "bin {k}"
        );
    }
}
