use super::*;
use tutti_dsp_fixtures::wide_signal;

fn bits(b: f64) -> BitDepth {
    BitDepth::new(b).unwrap()
}

/// The step of a quantizer of `b` bits is `2^(1-b)`, for every whole depth and for a fractional one
/// (a real `b`): exactly, because the step is a power of two for a whole depth and `exp2` of the
/// real exponent otherwise.
#[test]
fn the_step_is_two_to_the_one_minus_bits() {
    for b in 1..=32 {
        assert_eq!(
            quantization_step(bits(f64::from(b))).get(),
            2f64.powi(1 - b),
            "{b} bits"
        );
    }
    for b in [1.5, 3.5, 7.25, 11.9] {
        let want = 2f64.powf(1.0 - b);
        let got = quantization_step(bits(b)).get();
        assert!(
            (got / want - 1.0).abs() < 1e-15,
            "{b} bits: {got} vs {want}"
        );
    }
}

/// The error of the quantizer is within half a step for every `|x| <= 1`, and the output is a
/// multiple of the step: a sweep of 20 001 values at whole and fractional depths, in `f64`.
#[test]
fn the_error_is_within_half_a_step_and_the_output_is_on_the_grid() {
    for b in [1.0, 2.0, 3.0, 3.5, 8.0, 12.0, 16.0, 24.0] {
        let step = quantization_step(bits(b)).get();
        for i in -10_000..=10_000 {
            let x = f64::from(i) / 10_000.0;
            let y = quantize(x, bits(b));
            assert!(
                (y - x).abs() <= step / 2.0 * (1.0 + 1e-12),
                "{b} bits at {x}: {y}"
            );
            let j = y / step;
            if b.fract() == 0.0 {
                assert_eq!(j, j.round(), "{b} bits at {x}: {j} steps");
            }
        }
    }
}

/// A whole depth `b` has the levels `j / q` for the integers `j` in `-q..=q`, `q = 2^(b-1)`:
/// `2^b + 1` of them over `-1..=1` (a fine ramp reaches every one), and 0 is one.
#[test]
fn a_full_ramp_has_two_to_the_bits_plus_one_levels() {
    for b in 1..=8 {
        let mut levels = Vec::new();
        for i in -40_000..=40_000 {
            let y = quantize(f64::from(i) / 40_000.0, bits(f64::from(b)));
            if levels.last() != Some(&y) {
                levels.push(y);
            }
        }
        assert_eq!(levels.len(), (1 << b) + 1, "{b} bits");
        assert!(levels.contains(&0.0));
        assert_eq!((levels[0], levels[levels.len() - 1]), (-1.0, 1.0));
    }
}

/// A value exactly between two levels goes to the even one: at 3 bits (a step of 0.25) a half step
/// is 0.125, 0.375, 0.625, 0.875, which round to 0, 0.5, 0.5 and 1 (levels 0, 2, 2, 4 steps).
#[test]
fn ties_round_to_even() {
    let b = bits(3.0);
    assert_eq!(quantize(0.125f64, b), 0.0);
    assert_eq!(quantize(0.375f64, b), 0.5);
    assert_eq!(quantize(0.625f64, b), 0.5);
    assert_eq!(quantize(0.875f64, b), 1.0);
    assert_eq!(quantize(-0.375f64, b), -0.5);
}

/// A value past full scale is held at the end level; an infinity is an end level; a NaN stays a NaN.
#[test]
fn the_ends_clamp_and_a_nan_stays_a_nan() {
    let b = bits(5.0);
    assert_eq!(quantize(1.7f64, b), 1.0);
    assert_eq!(quantize(-1.7f64, b), -1.0);
    assert_eq!(quantize(f64::INFINITY, b), 1.0);
    assert_eq!(quantize(f64::NEG_INFINITY, b), -1.0);
    assert!(quantize(f64::NAN, b).is_nan());
    assert!(quantize(f32::NAN, b).is_nan());
}

/// In `f32` the same figures hold: the step is a power of two, so `x q` and `/ q` are exact.
#[test]
fn f32_has_the_same_grid() {
    let b = bits(10.0);
    let step = quantization_step(b).get() as f32;
    for i in -2000..=2000 {
        let x = i as f32 / 2000.0;
        let y = quantize(x, b);
        assert!((y - x).abs() <= step / 2.0, "{x}: {y}");
        assert_eq!((y / step).fract(), 0.0);
    }
}

/// At 32 bits the step is `2^-31`: a 29-bit signal in `f64` passes exactly, and an `f32` quantizer
/// at 32 bits is the identity (`f32` has 24 bits).
#[test]
fn thirty_two_bits_passes_a_wide_signal_exactly() {
    for x in wide_signal(4096) {
        assert_eq!(quantize(x, bits(32.0)), x);
        assert_eq!(quantize(x as f32, bits(32.0)), x as f32);
    }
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
