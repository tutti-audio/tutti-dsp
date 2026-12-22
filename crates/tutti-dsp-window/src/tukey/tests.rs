use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::CosineWindow;

fn tukey(alpha: f64) -> TukeyWindow {
    TukeyWindow::new(Normalized::new(alpha).unwrap())
}

/// **`α = 0` is the rectangular window and `α = 1` is the periodic Hann window**, at every sample
/// of a table and at positions between them.
#[test]
fn alpha_zero_is_rectangular_and_alpha_one_is_hann() {
    for n in [8usize, 64, 129] {
        assert_eq!(
            tukey(0.0).coefficients(n),
            CosineWindow::RECTANGULAR.coefficients(n)
        );
        let got = tukey(1.0).coefficients(n);
        for (i, (g, h)) in got
            .iter()
            .zip(CosineWindow::HANN.coefficients(n))
            .enumerate()
        {
            assert!((g - h).abs() < 1e-15, "n {n} tap {i}: {g} {h}");
        }
    }
    for i in 0..=100 {
        let t = f64::from(i) / 100.0;
        assert!(
            (tukey(1.0).value_at(t) - CosineWindow::HANN.value_at(t)).abs() < 1e-15,
            "{t}"
        );
        assert_eq!(tukey(0.0).value_at(t), 1.0);
    }
}

/// The figures worked from the definition: at `α = 1/2` the tapers are the first and last
/// quarter, the weight at the start is 0, an eighth of the way in (halfway along the taper) a half,
/// from a quarter to three quarters 1, and the mirror of each.
#[test]
fn the_tapers_have_the_values_worked_by_hand() {
    let w = tukey(0.5);
    assert_eq!(w.value_at(0.0), 0.0);
    assert!((w.value_at(0.125) - 0.5).abs() < 1e-15);
    assert!(
        (w.value_at(0.0625) - 0.5 * (1.0 - (core::f64::consts::FRAC_PI_4).cos())).abs() < 1e-15
    );
    for t in [0.25, 0.4, 0.5, 0.6, 0.75] {
        assert_eq!(w.value_at(t), 1.0, "{t}");
    }
    assert!((w.value_at(0.875) - 0.5).abs() < 1e-15);
    // A taper fraction of 0.8: each taper is 0.4 long and `d = 0.2` is halfway along it.
    assert!((tukey(0.8).value_at(0.2) - 0.5).abs() < 1e-15);
}

/// The window is symmetric about the middle, rises monotonically over the first taper, and has
/// its value and slope continuous where the taper meets the flat: the slope there is 0.
#[test]
fn the_window_is_symmetric_smooth_and_rises_over_the_taper() {
    for alpha in [0.1, 0.5, 0.9] {
        let w = tukey(alpha);
        let mut last = -1.0;
        for i in 0..=1000 {
            let t = f64::from(i) / 1000.0;
            assert!(
                (w.value_at(t) - w.value_at(1.0 - t)).abs() < 1e-14,
                "{alpha} {t}"
            );
            if t <= alpha / 2.0 {
                assert!(w.value_at(t) >= last, "{alpha} {t}");
                last = w.value_at(t);
            }
        }
        let edge = alpha / 2.0;
        let h = 1e-6;
        let slope = (w.value_at(edge) - w.value_at(edge - h)) / h;
        assert!(slope.abs() < 1e-4 * alpha.recip(), "{alpha}: {slope}");
        assert!((w.value_at(edge) - 1.0).abs() < 1e-15);
    }
}

/// `coherent_gain` is `1 - α / 2`, and it is the mean of the window: a sum over a large table
/// agrees.
#[test]
fn the_coherent_gain_is_one_less_half_alpha_and_the_mean() {
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let w = tukey(alpha);
        assert_eq!(w.coherent_gain(), 1.0 - alpha / 2.0);
        let n = 4096;
        let mean = w.coefficients(n).iter().sum::<f64>() / n as f64;
        assert!((mean - w.coherent_gain()).abs() < 1e-9, "{alpha}: {mean}");
    }
}

/// A position that is not a number gives NaN, and one outside the window takes the end's weight.
#[test]
fn nan_is_nan_and_outside_is_the_nearer_end() {
    assert!(tukey(0.5).value_at(f64::NAN).is_nan());
    assert_eq!(tukey(0.5).value_at(-3.0), 0.0);
    assert_eq!(tukey(0.5).value_at(7.0), 0.0);
    assert_eq!(tukey(0.0).value_at(-3.0), 1.0);
    assert_eq!(tukey(0.5).alpha().get(), 0.5);
}

/// The taper fraction is the unit's range: 0 to 1, and nothing else makes a window.
#[test]
fn the_taper_fraction_is_range_checked() {
    check_range_contract(&RangeContract {
        new: Normalized::new,
        get: Normalized::get,
        valid: &[0.0, 0.5, 1.0],
        invalid: &[-0.1, 1.1, f64::NAN, f64::INFINITY],
    });
}
