use super::*;
use crate::{CosineWindow, KaiserBeta, KaiserWindow};

/// A window with no closed forms, so the trait defaults run.
struct Numeric<W>(W);

impl<W: Window> Window for Numeric<W> {
    fn value_at(&self, t: f64) -> f64 {
        self.0.value_at(t)
    }
}

/// The default `coherent_gain` agrees with the closed form `a0` of every cosine window, and the
/// default `cola_overlap` with the one derived from the term count: each is the only independent
/// statement of what the other says.
#[test]
fn the_defaults_agree_with_the_closed_forms_of_the_cosine_windows() {
    for w in crate::cosine::tests::ALL {
        let numeric = Numeric(w);
        assert!(
            (numeric.coherent_gain() - w.coherent_gain()).abs() < 1e-12,
            "{}-term: integrated {} vs closed form {}",
            w.term_count(),
            numeric.coherent_gain(),
            w.coherent_gain()
        );
        assert_eq!(
            numeric.cola_overlap(),
            w.cola_overlap(),
            "{}-term: searched overlap disagrees with the derived one",
            w.term_count()
        );
    }
}

/// `Σ w²` of Hann at overlap 2 is `3/4 + cos(2 theta) / 4` (`w² = 3/8 - cos(theta)/2 +
/// cos(2 theta)/8`, and the `cos(theta)` terms of two copies half a period apart cancel), which
/// swings between 1 and 1/2: a ripple of 1/2. At overlap 4 the sum is the constant `3/2`.
#[test]
fn the_ripple_of_hann_squared_is_half_at_overlap_two_and_zero_at_four() {
    let at_two = cola_ripple(&CosineWindow::HANN, 64, 2);
    assert!((at_two - 0.5).abs() < 1e-12, "{at_two}");
    assert!(cola_ripple(&CosineWindow::HANN, 64, 4) < 1e-12);
}

/// The default `cola_overlap` answers 16 for a window that is flat at no power of two: a Kaiser
/// window of a nonzero shape. The answer says only that the search ran out.
#[test]
fn the_default_answers_sixteen_when_no_power_of_two_is_flat() {
    let kaiser = KaiserWindow::new(KaiserBeta::new(8.0).unwrap());
    for overlap in [1, 2, 4, 8, 16] {
        assert!(
            cola_ripple(&kaiser, 64, overlap) > 1e-9,
            "flat at {overlap}"
        );
    }
    assert_eq!(kaiser.cola_overlap(), 16);
}

/// A boxed window works: the trait is object safe.
#[test]
fn a_window_can_be_boxed() {
    let windows: Vec<Box<dyn Window>> = vec![
        Box::new(CosineWindow::HANN),
        Box::new(KaiserWindow::new(KaiserBeta::new(5.0).unwrap())),
    ];
    for w in &windows {
        assert_eq!(w.coefficients(16).len(), 16);
        assert_eq!(w.value_at(0.5), 1.0);
    }
}

/// `size == 0` is an empty table and `size == 1` samples the window once, at 0.
#[test]
fn degenerate_sizes_do_not_divide_by_zero() {
    for w in crate::cosine::tests::ALL {
        assert!(w.coefficients(0).is_empty(), "{}-term at 0", w.term_count());
        assert_eq!(w.coefficients(1), vec![w.value_at(0.0)]);
    }
}
