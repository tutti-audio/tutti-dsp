use super::*;

/// The printed formula of Zwicker and Terhardt at chosen frequencies, evaluated by hand with
/// `f` in kHz: `13 atan(0.76 f) + 3.5 atan((f / 7.5)^2)`.
#[test]
fn bark_matches_the_printed_formula() {
    for (hz, z) in [
        (0.0, 0.0),
        (100.0, 0.986_726_558_171_704_6),
        (1000.0, 8.510_531_510_721_993),
        (5000.0, 18.538_929_107_236_804),
        (15000.0, 23.923_274_640_740_683),
    ] {
        assert!((bark(Hz::new(hz)) - z).abs() < 1e-12, "{hz} Hz");
    }
}

/// The ERB at 1 kHz is 132.639 Hz (24.7 * 5.37), and 24.7 Hz at DC.
#[test]
fn erb_at_one_kilohertz() {
    assert!((erb(Hz::new(1000.0)).get() - 132.639).abs() < 1e-9);
    assert!((erb(Hz::new(0.0)).get() - 24.7).abs() < 1e-12);
}

/// The ERB-rate is `21.4 log10(4.37 f / 1000 + 1)`: `21.4 log10(5.37)` at 1 kHz.
#[test]
fn erb_rate_matches_the_printed_formula() {
    assert!((erb_rate(Hz::new(1000.0)) - 15.621_449_713_970_488).abs() < 1e-12);
    assert!((erb_rate(Hz::new(5000.0)) - 29.080_164_774_285_592).abs() < 1e-12);
    assert_eq!(erb_rate(Hz::new(0.0)), 0.0);
}

/// Each conversion round-trips over the audible range.
#[test]
fn conversions_round_trip() {
    for hz in [1.0, 20.0, 440.0, 1000.0, 8000.0, 20_000.0] {
        let f = Hz::new(hz);
        let back = bark_to_hz(bark(f)).unwrap().get();
        assert!((back - hz).abs() < 1e-6 * hz.max(1.0), "bark {hz}");
        let back = erb_rate_to_hz(erb_rate(f)).get();
        assert!((back - hz).abs() < 1e-9 * hz, "erb {hz}");
    }
}

/// A rate that no frequency has is `None`, not a clamped frequency.
#[test]
fn bark_to_hz_refuses_what_is_out_of_range() {
    for z in [-0.1, f64::NAN, f64::INFINITY, 26.0] {
        assert_eq!(bark_to_hz(z), None, "{z}");
    }
}

/// Edges rise strictly, start and end at the range, and are equally spaced on their own scale.
#[test]
fn band_edges_are_monotone_equal_on_their_scale_and_span_the_range() {
    let (low, high) = (Hz::new(50.0), Hz::new(15_000.0));
    let bark_edges = bark_band_edges(low, high, 20).unwrap();
    let erb_edges = erb_band_edges(low, high, 20).unwrap();
    for edges in [&bark_edges, &erb_edges] {
        assert_eq!(edges.len(), 21);
        assert_eq!((edges[0], edges[20]), (low, high));
        assert!(edges.windows(2).all(|p| p[0] < p[1]));
    }
    let step = (bark(high) - bark(low)) / 20.0;
    for p in bark_edges.windows(2) {
        assert!((bark(p[1]) - bark(p[0]) - step).abs() < 1e-8);
    }
    let step = (erb_rate(high) - erb_rate(low)) / 20.0;
    for p in erb_edges.windows(2) {
        assert!((erb_rate(p[1]) - erb_rate(p[0]) - step).abs() < 1e-9);
    }
}

/// The range checks are the log band edges'.
#[test]
fn bad_ranges_are_refused() {
    let (a, b) = (Hz::new(100.0), Hz::new(1000.0));
    assert_eq!(bark_band_edges(a, b, 0), Err(BandEdgesError::NoBands));
    assert_eq!(erb_band_edges(a, b, 0), Err(BandEdgesError::NoBands));
    assert_eq!(
        erb_band_edges(b, a, 3),
        Err(BandEdgesError::Unordered { low: b, high: a })
    );
    assert!(matches!(
        bark_band_edges(Hz::new(f64::NAN), b, 3),
        Err(BandEdgesError::Edge(_))
    ));
    assert!(matches!(
        bark_band_edges(a, Hz::new(2.0e7), 3),
        Err(BandEdgesError::Edge(_))
    ));
    assert!(matches!(
        erb_band_edges(a, b, MAX_BANDS + 1),
        Err(BandEdgesError::TooManyBands { .. })
    ));
}
