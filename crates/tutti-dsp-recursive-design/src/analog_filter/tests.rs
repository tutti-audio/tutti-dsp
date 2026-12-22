use super::*;

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// `H(j w)` of `1 / (s + 2)` is `1 / (2 + j w)`; a pair `-1 +/- 2j` with the gain 5 is `5 / (s^2 + 2 s
/// + 5)`, whose DC gain is 1 (the closed forms of a first and a second order system).
#[test]
fn the_response_is_the_zero_pole_gain_form() {
    let one = AnalogFilter::new(&[complex(-2.0, 0.0)], &[], 1.0).unwrap();
    let h = one.response(3.0);
    let expected = Complex64::new(1.0, 0.0) / complex(2.0, 3.0);
    assert!((h - expected).norm_sqr() < 1e-30);
    let two = AnalogFilter::new(&[complex(-1.0, 2.0), complex(-1.0, -2.0)], &[], 5.0).unwrap();
    assert!((two.response(0.0) - complex(1.0, 0.0)).norm_sqr() < 1e-30);
    // At w = 2: 5 / (5 - 4 + 4j) = 5 / (1 + 4j).
    let h = two.response(2.0);
    assert!((h - complex(5.0, 0.0) / complex(1.0, 4.0)).norm_sqr() < 1e-28);
}

/// A real root given with a rounding-sized imaginary part is real, and the conjugates in any order
/// are one pair: the filter has the poles it was given.
#[test]
fn near_real_roots_snap_and_conjugates_pair_in_any_order() {
    let filter = AnalogFilter::new(
        &[
            complex(-1.0, -2.0),
            complex(-3.0, 1e-14),
            complex(-1.0, 2.0 + 1e-12),
        ],
        &[],
        1.0,
    )
    .unwrap();
    assert_eq!(filter.order(), 3);
    let poles: Vec<_> = filter.poles().collect();
    assert_eq!(poles[0], complex(-3.0, 0.0));
    assert_eq!(poles[1].im, -poles[2].im);
    assert!(poles[1].im > 0.0);
}

#[test]
fn bad_arguments_are_refused_by_name() {
    assert_eq!(
        AnalogFilter::new(&[complex(-1.0, 2.0)], &[], 1.0).unwrap_err(),
        AnalogFilterError::Roots
    );
    assert_eq!(
        AnalogFilter::new(&[complex(f64::NAN, 0.0)], &[], 1.0).unwrap_err(),
        AnalogFilterError::Roots
    );
    assert_eq!(
        AnalogFilter::new(
            &[complex(-1.0, 0.0)],
            &[complex(1.0, 0.0), complex(2.0, 0.0)],
            1.0
        )
        .unwrap_err(),
        AnalogFilterError::Improper { zeros: 2, poles: 1 }
    );
    assert_eq!(
        AnalogFilter::new(&[complex(0.0, 0.0)], &[], 1.0).unwrap_err(),
        AnalogFilterError::NotStable
    );
    assert_eq!(
        AnalogFilter::new(&[complex(-1.0, 0.0)], &[], f64::INFINITY).unwrap_err(),
        AnalogFilterError::Gain
    );
    let many = [complex(-1.0, 0.0); MAX_POLES + 1];
    assert_eq!(
        AnalogFilter::new(&many, &[], 1.0).unwrap_err(),
        AnalogFilterError::Roots
    );
    assert!(AnalogFilter::new(&many[..MAX_POLES], &[], 1.0).is_ok());
}
