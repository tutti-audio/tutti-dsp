use super::*;

/// The blend `a (1 - t) + b t` is exactly `a` at 0 and exactly `b` at 1 for ends where
/// `a + (b - a) t` rounds off `b` (1e8 to 1 in `f32`: `1 - 1e8` rounds to `-1e8`, so that
/// form lands on 0), is the midpoint at 1/2 and a quarter of the way at 1/4.
#[test]
fn lerp_is_exact_at_both_ends_and_linear_between() {
    let (a, b) = (1.0e8_f32, 1.0_f32);
    assert_eq!(lerp(a, b, 0.0), a);
    assert_eq!(lerp(a, b, 1.0), b);
    assert_ne!(a + (b - a) * 1.0, b, "the other form misses the end");
    assert_eq!(lerp(2.0_f32, 4.0, 0.5), 3.0);
    assert_eq!(lerp(-1.0_f64, 3.0, 0.25), 0.0);
    assert_eq!(lerp(5.0_f32, 5.0, 0.37), 5.0);
}

#[test]
fn a_ramp_step_past_the_end_reads_the_far_end_in_either_direction() {
    let (a, b) = (
        Position::new(ReadPosition::new(100)),
        Position::new(ReadPosition::new(900)),
    );
    assert_eq!(a.lerp(&b, 50, 8), b);
    assert_eq!(b.lerp(&a, 50, 8), a);
}

/// With no steps, step 0 is `self` and any later step is `to`, for floats and for positions.
#[test]
fn a_blend_over_zero_steps_is_the_start_at_step_zero_and_the_end_after() {
    assert_eq!(2.0f32.lerp(&6.0, 0, 0), 2.0);
    assert_eq!(2.0f32.lerp(&6.0, 1, 0), 6.0);
    assert_eq!(2.0f64.lerp(&6.0, 0, 0), 2.0);
    assert_eq!(2.0f64.lerp(&6.0, 5, 0), 6.0);
    let (a, b) = (
        Position::new(ReadPosition::new(100)),
        Position::new(ReadPosition::new(900)),
    );
    assert_eq!(a.lerp(&b, 0, 0), a);
    assert_eq!(a.lerp(&b, 1, 0), b);
}
