//! The range contract for the three parameters.

use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

#[test]
fn an_exponent_takes_exactly_the_finite_positive_floats() {
    check_range_contract(&RangeContract {
        new: Exponent::new,
        get: Exponent::get,
        valid: &[f64::MIN_POSITIVE, 0.5, 1.0, 2.0, 1.7, 1e300],
        invalid: &[0.0, -0.0, -2.0, f64::MIN, NAN, INF, -INF],
    });
    assert_eq!(
        format!("{:?}", Exponent::try_from(-2.0).unwrap_err()),
        "OutOfRange<Exponent>(-2.0)"
    );
}

#[test]
fn a_curvature_takes_exactly_the_finite_floats_within_64() {
    check_range_contract(&RangeContract {
        new: Curvature::new,
        get: Curvature::get,
        valid: &[0.0, -0.0, 1e-5, 3.0, -3.0, 64.0, -64.0],
        invalid: &[64.001, -64.001, 100.0, NAN, INF, -INF, f64::MAX],
    });
    assert_eq!(
        format!("{:?}", Curvature::try_from(100.0).unwrap_err()),
        "OutOfRange<Curvature>(100.0)"
    );
}

#[test]
fn decades_take_exactly_the_finite_positive_floats() {
    check_range_contract(&RangeContract {
        new: Decades::new,
        get: Decades::get,
        valid: &[f64::MIN_POSITIVE, 0.5, 2.4, 4.8, 1e300],
        invalid: &[0.0, -0.0, -2.4, f64::MIN, NAN, INF, -INF],
    });
    assert_eq!(
        format!("{:?}", Decades::try_from(0.0).unwrap_err()),
        "OutOfRange<Decades>(0.0)"
    );
}
