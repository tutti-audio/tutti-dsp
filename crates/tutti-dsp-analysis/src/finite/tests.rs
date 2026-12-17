use super::*;

/// The index named is the first of the non-finite values, whatever kind they are.
#[test]
fn the_first_non_finite_value_is_named() {
    assert_eq!(first_non_finite(&[1.0f32, 2.0, 3.0]), None);
    assert_eq!(first_non_finite::<f64>(&[]), None);
    assert_eq!(
        first_non_finite(&[1.0f32, f32::INFINITY, f32::NAN]),
        Some(1)
    );
    assert_eq!(first_non_finite(&[0.0f64, 0.0, f64::NAN]), Some(2));
    assert_eq!(first_non_finite(&[f64::NEG_INFINITY]), Some(0));
}
