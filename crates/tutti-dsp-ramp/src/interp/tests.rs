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

/// The curve passes through its inner taps at `t = 0` and `t = 1`. For
/// the taps -1, 0, 1, 8 the coefficients are `c1 = 1`, `c2 = -3`,
/// `c3 = 3`, so the curve is `3t^3 - 3t^2 + t` and its midpoint is 0.125.
#[test]
fn passes_through_its_inner_taps_and_follows_the_cubic() {
    let (y0, y1, y2, y3) = (-1.0, 0.0, 1.0, 8.0);
    assert_eq!(cubic_hermite(y0, y1, y2, y3, 0.0), y1);
    assert_eq!(cubic_hermite(y0, y1, y2, y3, 1.0), y2);
    assert_eq!(cubic_hermite(y0, y1, y2, y3, 0.5), 0.125);
}
