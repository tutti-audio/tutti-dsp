use super::*;

/// The distance of `got` from `want` in units of the last place of `want` rounded to `f32`.
fn ulps_32(got: f32, want: f64) -> f64 {
    let near = (want as f32).abs();
    let ulp = f64::from(near.next_up()) - f64::from(near);
    (f64::from(got) - want).abs() / ulp
}

/// `10^(db / 20)` to past `f64`'s precision: `db ln(10) / 20` as a sum of two floats, the
/// exponential of the first corrected by the second.
fn reference(db: f64) -> f64 {
    let (high, low) = (
        core::f64::consts::LN_10 / 20.0,
        // `ln(10)` less its nearest `f64`, over 20.
        -2.170_756_223_382_249_4e-16 / 20.0,
    );
    let product = db * high;
    let rest = db.mul_add(high, -product) + db * low;
    product.exp() * (1.0 + rest)
}

/// Every level from under the quietest a detector reads to the top of `f32`, against the gain in
/// `f64`, whose own error is under a millionth of an `f32` ulp.
#[test]
fn an_f32_gain_is_the_nearest_float_to_within_0_51_ulp() {
    let mut db = -1000.0_f32;
    while db < 770.0 {
        let want = reference(f64::from(db));
        let off = ulps_32(db_to_gain(db), want);
        assert!(off <= 0.51, "{db} dB: {off} ulp");
        db += 0.013_7;
    }
}

/// The same figure in `f64` over the levels a control reaches.
#[test]
fn an_f64_gain_is_within_5e_15() {
    for i in 0..=40_000 {
        let db = -200.0 + 0.01 * f64::from(i);
        let want = reference(db);
        let off = (db_to_gain(db) - want).abs() / want;
        assert!(off <= 5e-15, "{db} dB: {off:e}");
    }
}

/// The ends of the line: silence, overflow and what is not a number.
#[test]
fn the_ends_of_the_range() {
    assert_eq!(db_to_gain(f32::NEG_INFINITY), 0.0);
    assert_eq!(db_to_gain(-2_000.0_f32), 0.0);
    assert_eq!(db_to_gain(f32::INFINITY), f32::INFINITY);
    assert_eq!(db_to_gain(800.0_f32), f32::INFINITY);
    assert!(db_to_gain(f32::NAN).is_nan());
    assert_eq!(db_to_gain(f64::NEG_INFINITY), 0.0);
    assert_eq!(db_to_gain(f64::INFINITY), f64::INFINITY);
    assert!(db_to_gain(f64::NAN).is_nan());
}
