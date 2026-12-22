use tutti_dsp_delay_line::DelayLine;
use tutti_dsp_section::negligible;
use tutti_units::Samples;

use super::*;

fn bits<F: Real>(x: F) -> u64 {
    Into::<f64>::into(x).to_bits()
}

/// A value at or above the level keeps every bit, whatever its sign; one under it is exactly 0; a NaN and
/// an infinity are kept. The level is the sections' own.
fn snaps<F: Real>() {
    let level = negligible::<F>();
    for x in [
        level,
        -level,
        F::ONE,
        -F::ONE,
        level + level,
        F::from_design(1e-3),
    ] {
        assert_eq!(bits(snap(x)), bits(x));
    }
    for x in [
        F::ZERO,
        level * F::from_design(0.999),
        -level * F::from_design(0.5),
        F::from_design(1e-30) * level,
    ] {
        assert_eq!(bits(snap(x)), bits(F::ZERO));
    }
    assert!(Into::<f64>::into(snap(F::from_design(f64::NAN))).is_nan());
    assert!(Into::<f64>::into(snap(F::ONE / F::ZERO)).is_infinite());
}

#[test]
fn a_value_under_the_level_is_zero_and_the_rest_keep_their_bits() {
    snaps::<f32>();
    snaps::<f64>();
}

/// A line is silent until a write that is not 0 and again after a capacity (and the reach) of zeros;
/// a write under the level counts as a zero, and a reset makes it silent.
#[test]
fn a_line_is_silent_after_a_capacity_of_exact_zero_writes() {
    let mut line = DelayLine::<f32>::new(Samples::new(10));
    let mut quiet = Quiet::of(&line);
    assert!(quiet.is_silent());
    quiet.push(&mut line, 1.0);
    assert!(!quiet.is_silent());
    let full = line.capacity().get() + REACH;
    for _ in 0..full - 1 {
        quiet.push(&mut line, 1e-30);
        assert!(!quiet.is_silent());
    }
    quiet.push(&mut line, 0.0);
    assert!(quiet.is_silent());
    // Every word of the line is 0 then.
    assert!((0..=10).all(|d| line.read_whole(Samples::new(d)) == 0.0));
    quiet.push(&mut line, 1e-18);
    assert!(!quiet.is_silent());
    quiet.reset();
    assert!(quiet.is_silent());
}
