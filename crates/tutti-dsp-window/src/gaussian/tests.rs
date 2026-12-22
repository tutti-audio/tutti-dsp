use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

fn gaussian(sigma: f64) -> GaussianWindow {
    GaussianWindow::new(GaussianSigma::new(sigma).unwrap())
}

/// `sigma` is the standard deviation: the weight is 1 at the middle, `exp(-1/2)` one sigma away
/// either side, `exp(-2)` two away, and a half at `σ √(2 ln 2)`, the half width at half maximum.
#[test]
fn the_weight_at_sigma_is_the_bell_figure() {
    for sigma in [0.05, 0.1, 0.2] {
        let w = gaussian(sigma);
        assert_eq!(w.value_at(0.5), 1.0);
        for side in [-1.0, 1.0] {
            assert!(
                (w.value_at(0.5 + side * sigma) - (-0.5f64).exp()).abs() < 1e-15,
                "{sigma}"
            );
            assert!(
                (w.value_at(0.5 + side * 2.0 * sigma) - (-2.0f64).exp()).abs() < 1e-15,
                "{sigma}"
            );
            let half = sigma * (2.0 * 2.0f64.ln()).sqrt();
            assert!(
                (w.value_at(0.5 + side * half) - 0.5).abs() < 1e-15,
                "{sigma}"
            );
        }
    }
}

/// The weight at the ends is `exp(-1 / 8 sigma^2)`, the window is symmetric about the middle, and a
/// narrower bell falls faster.
#[test]
fn the_ends_are_cut_where_the_bell_is_small() {
    let w = gaussian(0.1);
    assert!((w.value_at(0.0) - (-12.5f64).exp()).abs() < 1e-18);
    assert!(w.value_at(0.0) < 4e-6);
    for i in 0..=100 {
        let t = f64::from(i) / 100.0;
        assert!((w.value_at(t) - w.value_at(1.0 - t)).abs() < 1e-15, "{t}");
    }
    assert!(gaussian(0.05).value_at(0.3) < gaussian(0.1).value_at(0.3));
}

/// **The standard deviation of the window is `sigma`.** The second central moment of the weight over
/// `[0, 1]`, `sqrt(sum (t - 1/2)^2 w / sum w)`, is sigma for a narrow window (the cut at the ends is
/// ten sigma out), and the mean `coherent_gain` is `sigma sqrt(2 pi)`.
#[test]
fn the_second_moment_is_sigma_and_the_mean_is_sigma_root_two_pi() {
    let n = 1 << 14;
    for sigma in [0.02, 0.05] {
        let w = gaussian(sigma);
        let (mut mass, mut moment) = (0.0, 0.0);
        for (i, v) in w.coefficients(n).into_iter().enumerate() {
            let t = i as f64 / n as f64 - 0.5;
            mass += v;
            moment += t * t * v;
        }
        let deviation = (moment / mass).sqrt();
        assert!(
            (deviation / sigma - 1.0).abs() < 1e-9,
            "{sigma}: {deviation}"
        );
        let gain = sigma * (2.0 * core::f64::consts::PI).sqrt();
        assert!(
            (w.coherent_gain() - gain).abs() < 1e-9,
            "{sigma}: {}",
            w.coherent_gain()
        );
    }
}

/// **The transform is a Gaussian: `exp(-ω² σ² / 2)`** (SASP, "Gaussian Window and Transform"), at
/// `ω = 2 π f` for `f` cycles per window length. The magnitude of the DFT of a table of 4096 relative
/// to its value at 0 is `exp(-2 π² σ² f²)` at whole `f`, to a few parts in a million: the cut
/// of the ends and the sampling are far under that for `σ = 0.05`.
#[test]
fn the_transform_is_a_gaussian_of_the_inverse_width() {
    let n = 4096;
    let sigma = 0.05;
    let table = gaussian(sigma).coefficients(n);
    let magnitude = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in table.iter().enumerate() {
            let angle = core::f64::consts::TAU * f * i as f64 / n as f64;
            re += v * angle.cos();
            im -= v * angle.sin();
        }
        re.hypot(im)
    };
    let dc = magnitude(0.0);
    for f in [1.0, 2.0, 4.0, 6.0] {
        let want = (-2.0 * core::f64::consts::PI.powi(2) * sigma * sigma * f * f).exp();
        let got = magnitude(f) / dc;
        assert!((got - want).abs() < 1e-6, "f {f}: {got} against {want}");
    }
}

/// A position that is not a number gives NaN, and the accessor gives the width back.
#[test]
fn nan_is_nan_and_the_width_is_kept() {
    assert!(gaussian(0.1).value_at(f64::NAN).is_nan());
    assert_eq!(gaussian(0.1).sigma().get(), 0.1);
}

/// The width is a finite number above 0.
#[test]
fn the_width_is_range_checked() {
    check_range_contract(&RangeContract {
        new: GaussianSigma::new,
        get: GaussianSigma::get,
        valid: &[1e-6, 0.1, 0.5, 3.0, 1e6],
        invalid: &[0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}
