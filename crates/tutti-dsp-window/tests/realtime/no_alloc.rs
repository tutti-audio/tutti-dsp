//! Every method of this crate that its docs do not label `# Real-time` allocates nothing: the
//! weights, the closed-form facts of the cosine windows, and the construction of a Kaiser window.
//! The methods that sample a window into a table (`coefficients` and the default `coherent_gain`
//! and `cola_overlap`) are the labelled ones and are not called here.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_window::{
    CosineWindow, GaussianSigma, GaussianWindow, KaiserBeta, KaiserWindow, TukeyWindow, Window,
    kaiser_beta,
};
use tutti_units::{Db, Normalized};

#[test]
fn the_cosine_windows_allocate_nothing() {
    let mut sum = 0.0;
    assert_no_alloc(|| {
        for w in [
            CosineWindow::HANN,
            CosineWindow::BLACKMAN_HARRIS_SQUARED,
            CosineWindow::NUTTALL,
            CosineWindow::FLAT_TOP,
            CosineWindow::new(&[0.5, 0.5]),
        ] {
            for i in 0..1000 {
                let t = f64::from(i) / 1000.0;
                sum += w.value_at(t) + w.centred(t - 0.5);
            }
            sum += w.coherent_gain() + w.cola_overlap() as f64 + w.term_count() as f64;
        }
    });
    assert!(sum > 0.0);
}

#[test]
fn a_kaiser_window_allocates_nothing() {
    let mut sum = 0.0;
    assert_no_alloc(|| {
        for beta in [0.0, 5.0, 700.0] {
            let w = KaiserWindow::new(KaiserBeta::new(beta).unwrap());
            for i in 0..1000 {
                let t = f64::from(i) / 1000.0;
                sum += w.value_at(t) + w.centred(t - 0.5);
            }
            sum += w.beta().get();
        }
        sum += kaiser_beta(Db::new(65.0)).get();
    });
    assert!(sum > 0.0);
}

#[test]
fn a_tukey_and_a_gaussian_window_allocate_nothing() {
    let mut sum = 0.0;
    assert_no_alloc(|| {
        for alpha in [0.0, 0.5, 1.0] {
            let w = TukeyWindow::new(Normalized::new(alpha).unwrap());
            for i in 0..1000 {
                sum += w.value_at(f64::from(i) / 1000.0);
            }
            sum += w.coherent_gain() + w.alpha().get();
        }
        for sigma in [0.01, 0.1, 5.0] {
            let w = GaussianWindow::new(GaussianSigma::new(sigma).unwrap());
            for i in 0..1000 {
                sum += w.value_at(f64::from(i) / 1000.0);
            }
            sum += w.sigma().get();
        }
    });
    assert!(sum > 0.0);
}
