use super::*;

/// `a = [1, 2, 3]` against `b = [0, 1, 0.5]` on 8 points, as the correlator computes it: with
/// `r[lag] = sum a[n + lag] b[n]`, lags -2..=2 are 0.5, 2, 3.5, 3 and 0 (by hand), the negative
/// ones wrapped to the end. The view reads them in signed order, and nothing outside.
#[cfg(feature = "fft")]
#[test]
fn the_view_reads_the_wrapped_lags_in_signed_order() {
    use crate::Correlator;

    let mut out = [0.0f64; 8];
    Correlator::<f64>::new(8)
        .unwrap()
        .correlate(&[1.0, 2.0, 3.0], &[0.0, 1.0, 0.5], &mut out)
        .unwrap();
    let lags = LagView::new(&out, Samples::new(2), Samples::new(2)).unwrap();
    let want = [(-2isize, 0.5f64), (-1, 2.0), (0, 3.5), (1, 3.0), (2, 0.0)];
    for (lag, value) in want {
        assert!((lags.get(lag).unwrap() - value).abs() < 1e-12, "lag {lag}");
    }
    assert_eq!((lags.min_lag(), lags.max_lag()), (-2, 2));
    assert_eq!(lags.get(3), None);
    assert_eq!(lags.get(-3), None);
}

/// A view of `negative + positive + 1` points is the longest that is not aliased, and a longer one
/// is refused, a sum that overflows included.
#[test]
fn a_view_that_would_alias_a_lag_is_refused() {
    let circular = [0.0f32; 8];
    assert!(LagView::new(&circular, Samples::new(3), Samples::new(4)).is_ok());
    assert_eq!(
        LagView::new(&circular, Samples::new(4), Samples::new(4)),
        Err(LagViewError {
            negative: 4,
            positive: 4,
            len: 8
        })
    );
    assert!(LagView::new(&circular, Samples::new(usize::MAX), Samples::new(1)).is_err());
    assert!(LagView::new(&[0.0f32; 0], Samples::ZERO, Samples::ZERO).is_err());
}

/// The peak is the largest value of the window, the lowest lag of a tie; the window is the bound
/// either side, clamped to the lags in the view.
#[test]
fn the_peak_is_the_largest_in_the_window_and_the_lowest_lag_of_a_tie() {
    // Lags -2..=2 read 1, 5, 2, 5, 9: the 9 at lag 2 is outside a bound of 1, and 5 ties at -1, 1.
    let circular = [2.0f64, 5.0, 9.0, 0.0, 1.0, 5.0];
    let lags = LagView::new(&circular, Samples::new(2), Samples::new(2)).unwrap();
    let peak = lags.peak_within(Samples::new(1)).unwrap();
    assert_eq!((peak.lag, peak.value), (-1, 5.0));
    let all = lags.peak_within(Samples::new(100)).unwrap();
    assert_eq!((all.lag, all.value), (2, 9.0));
    let zero = lags.peak_within(Samples::ZERO).unwrap();
    assert_eq!((zero.lag, zero.value), (0, 2.0));
    assert_eq!(lags.window(Samples::new(usize::MAX)), (-2, 2));
}

/// A NaN is never the peak, and a view of NaNs has none.
#[test]
fn a_nan_is_never_the_peak() {
    let circular = [f64::NAN, 1.0, f64::NAN, 0.5];
    let lags = LagView::new(&circular, Samples::new(1), Samples::new(2)).unwrap();
    let peak = lags.peak_within(Samples::new(5)).unwrap();
    assert_eq!((peak.lag, peak.value), (1, 1.0));
    let nans = LagView::new(&[f64::NAN; 3], Samples::new(1), Samples::new(1)).unwrap();
    assert_eq!(nans.peak_within(Samples::new(1)), None);
}
