use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `I0(0) = 1`; `I0(1)` and `I0(5)` are Abramowitz & Stegun table 9.8.
#[test]
fn bessel_i0_matches_known_values() {
    assert_eq!(bessel_i0(0.0), 1.0);
    assert!((bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-14);
    assert!((bessel_i0(5.0) - 27.239_871_823_604_442).abs() < 1e-11);
}

/// The series of the largest shape stops by its tolerance, under half the bound, and its sum is
/// finite: `I0(700)` is about `1e302`.
#[test]
fn the_series_of_the_largest_shape_stops_under_its_bound() {
    let (sum, terms) = bessel_i0_terms(KaiserBeta::MAX.get());
    assert!(sum.is_finite() && sum > 1e300, "{sum}");
    assert!(terms < I0_MAX_TERMS / 2, "{terms} terms");
}

/// `KaiserBeta` is range-checked: 0 to 700, no NaN, no infinity, no clamping.
#[test]
fn a_beta_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: KaiserBeta::new,
        get: KaiserBeta::get,
        valid: &[0.0, 1e-9, 5.0, 8.6, 700.0],
        invalid: &[
            -1e-9,
            -5.0,
            700.000_001,
            720.0,
            1e6,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// `I0(0) = 1` makes `beta = 0` the constant 1, the rectangular window.
#[test]
fn kaiser_at_beta_zero_is_rectangular() {
    let k = KaiserWindow::new(KaiserBeta::new(0.0).unwrap());
    for x in [-0.5, -0.25, 0.0, 0.1, 0.5] {
        assert_eq!(k.centred(x), 1.0);
    }
    assert_eq!(k.coefficients(4), vec![1.0; 4]);
}

/// `w(0) = 1` at the centre and `w(±1/2) = 1 / I0(beta)`, with `I0(5)` from A&S table 9.8.
#[test]
fn kaiser_peaks_at_one_in_the_middle_and_ends_at_one_over_i0_of_beta() {
    let k = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
    assert_eq!(k.centred(0.0), 1.0);
    assert!((k.centred(0.5) - 1.0 / 27.239_871_823_604_442).abs() < 1e-14);
    assert!((k.centred(-0.5) - 1.0 / 27.239_871_823_604_442).abs() < 1e-14);
    assert_eq!(k.beta().get(), 5.0);
}

/// Outside `[-0.5, 0.5]` the weight stays at the end value (the `.max(0.0)` guard of the square
/// root), and a NaN position gives NaN.
#[test]
fn kaiser_outside_the_window_stays_at_the_end_value() {
    let k = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
    for x in [0.5, 0.75, 3.0, 1e300, f64::INFINITY] {
        assert_eq!(k.centred(x), k.centred(0.5), "{x}");
        assert_eq!(k.centred(-x), k.centred(0.5), "{x}");
    }
    assert!(k.centred(f64::NAN).is_nan());
}

/// The largest shape builds a finite window whose ends are `1 / I0(700)`, about `1e-304`.
#[test]
fn the_largest_beta_gives_a_finite_window() {
    let k = KaiserWindow::new(KaiserBeta::MAX);
    assert_eq!(k.centred(0.0), 1.0);
    let end = k.centred(0.5);
    assert!(end > 0.0 && end < 1e-300, "{end}");
    assert!(k.coefficients(64).iter().all(|w| w.is_finite()));
}

/// As a `Window`, `value_at(t)` is `centred(t - 1/2)`, and the sampled table is symmetric about `n / 2`:
/// the weight at `i` equals the weight at `n - i`.
#[test]
fn kaiser_as_a_window_is_the_centred_form_shifted_by_half() {
    let k = KaiserWindow::new(KaiserBeta::new(6.0).unwrap());
    for i in 0..=20 {
        let t = f64::from(i) / 20.0;
        assert_eq!(k.value_at(t), k.centred(t - 0.5));
    }
    let n = 64;
    let table = k.coefficients(n);
    assert_eq!(table[n / 2], 1.0);
    for i in 1..n {
        assert_eq!(table[i], table[n - i], "tap {i}");
    }
}

/// The mean of a Kaiser window is `sinh(beta) / (beta I0(beta))`, because
/// `∫ I0(beta sqrt(1 - r^2)) dr = 2 sinh(beta) / beta` over `[-1, 1]`; at `beta = 5` that is
/// `0.5448132...`. The default `coherent_gain` sums 4096 samples, whose left-sided rule is off by
/// about `h^2/12` times the jump of the slope across the ends, under `1e-7`.
#[test]
fn the_default_coherent_gain_is_the_analytic_mean_of_a_kaiser_window() {
    let k = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
    let analytic = 5.0f64.sinh() / (5.0 * 27.239_871_823_604_442);
    assert!((analytic - 0.544_813_213_940_960_5).abs() < 1e-12);
    assert!(
        (k.coherent_gain() - analytic).abs() < 1e-7,
        "{} vs {analytic}",
        k.coherent_gain()
    );
}

/// The shape of a stopband attenuation, from the formula's own arithmetic: 0 below 21 dB, 0 at
/// 21 dB (`0.5842 * 0^0.4 + 0.07886 * 0`), `0.1102 * (60 - 8.7) = 5.65326` and
/// `0.1102 * (65 - 8.7) = 6.20426` above 50 dB, and the two middle-branch values worked by hand:
/// `0.5842 * 9^0.4 + 0.07886 * 9 = 2.1166248...` at 30 dB and `3.39532105...` at 40 dB.
#[test]
fn kaiser_beta_matches_the_worked_values() {
    let cases = [
        (20.0, 0.0),
        (21.0, 0.0),
        (30.0, 2.116_624_861_140_981),
        (40.0, 3.395_321_052_261_461),
        (60.0, 5.653_26),
        (65.0, 6.204_26),
        (80.0, 7.857_26),
    ];
    for (a, want) in cases {
        let got = kaiser_beta(Db::new(a)).get();
        assert!((got - want).abs() < 1e-9, "A = {a}: {got} vs {want}");
    }
}

/// A greater attenuation never gives a smaller shape within a branch, a huge one saturates at the
/// largest shape, and one that is NaN or below 21 dB gives 0.
#[test]
fn kaiser_beta_is_monotone_within_each_branch_and_saturates() {
    for (lo, hi) in [(21.0, 50.0), (50.1, 400.0)] {
        let mut previous = -1.0;
        let mut a = lo;
        while a <= hi {
            let beta = kaiser_beta(Db::new(a)).get();
            assert!(beta >= previous, "A = {a}");
            previous = beta;
            a += 0.5;
        }
    }
    assert_eq!(kaiser_beta(Db::new(1e9)), KaiserBeta::MAX);
    assert_eq!(kaiser_beta(Db::new(f64::INFINITY)), KaiserBeta::MAX);
    assert_eq!(kaiser_beta(Db::new(f64::NAN)).get(), 0.0);
    assert_eq!(kaiser_beta(Db::new(-5.0)).get(), 0.0);
}
