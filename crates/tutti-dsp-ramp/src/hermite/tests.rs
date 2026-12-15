use super::*;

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
