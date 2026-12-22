use super::*;

/// Neighbouring log-band edges have one ratio, and the ends are the range's.
#[test]
fn log_edges_share_one_ratio_from_the_low_edge_to_the_high() {
    let edges = log_band_edges(Hz::new(20.0), Hz::new(20_480.0), 10).unwrap();
    assert_eq!(edges.len(), 11);
    assert_eq!(edges[0], Hz::new(20.0));
    assert!((edges[10].get() - 20_480.0).abs() < 1e-6);
    // 20480 / 20 = 2^10, so each band is one octave.
    for pair in edges.windows(2) {
        assert!((pair[1].get() / pair[0].get() - 2.0).abs() < 1e-12);
    }
}

/// No bands is refused by name, not answered with a NaN edge or an empty list.
#[test]
fn zero_bands_are_refused() {
    assert_eq!(
        log_band_edges(Hz::new(20.0), Hz::new(20_000.0), 0),
        Err(BandEdgesError::NoBands)
    );
    assert_eq!(
        octave_band_edges(Hz::new(100.0), Hz::new(1000.0), 0),
        Err(BandEdgesError::NoBands)
    );
}

/// A range with a zero, negative, NaN or infinite edge, or an inverted one, is refused: the
/// logarithm of its ratio has no meaning.
#[test]
fn a_range_with_no_logarithm_is_refused() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        // A NaN is not equal to itself, so the refusal is matched, not compared.
        assert!(
            matches!(
                log_band_edges(Hz::new(bad), Hz::new(1000.0), 3),
                Err(BandEdgesError::Edge(_))
            ),
            "low {bad}"
        );
        assert!(
            matches!(
                octave_band_edges(Hz::new(100.0), Hz::new(bad), 3),
                Err(BandEdgesError::Edge(_))
            ),
            "high {bad}"
        );
    }
    let (low, high) = (Hz::new(1000.0), Hz::new(100.0));
    assert_eq!(
        octave_band_edges(low, high, 3),
        Err(BandEdgesError::Unordered { low, high })
    );
    assert_eq!(
        log_band_edges(low, low, 3),
        Err(BandEdgesError::Unordered { low, high: low })
    );
}

/// A count past the cap is refused before anything is allocated, however it is reached.
#[test]
fn more_bands_than_the_cap_are_refused() {
    assert_eq!(
        log_band_edges(Hz::new(20.0), Hz::new(20_000.0), MAX_BANDS + 1),
        Err(BandEdgesError::TooManyBands {
            bands: MAX_BANDS + 1,
            max: MAX_BANDS
        })
    );
    // A range of 1e300 octaves would saturate the cast.
    assert!(matches!(
        octave_band_edges(Hz::new(1e-300), Hz::new(1e300), 1_000),
        Err(BandEdgesError::TooManyBands { max: MAX_BANDS, .. })
    ));
    // Whole octaves from 1 Hz hold 2^16 bands at the cap.
    assert!(octave_band_edges(Hz::new(1.0), Hz::new(1e300), 1).is_ok());
    assert!(octave_band_edges(Hz::new(1.0), Hz::new(1e300), 100).is_err());
}

/// Octave edges are `low * 2^(j / n)`, and a band that would end past the
/// top is left off: 100..=1000 holds `floor(3 * log2(10)) = 9` third-octave
/// bands.
#[test]
fn octave_edges_count_whole_bands_only() {
    let edges = octave_band_edges(Hz::new(100.0), Hz::new(1000.0), 3).unwrap();
    assert_eq!(edges.len(), 10);
    for (j, e) in edges.iter().enumerate() {
        assert!(
            (e.get() - 100.0 * 2f64.powf(j as f64 / 3.0)).abs() < 1e-9,
            "{j}"
        );
    }
    assert!(edges[9].get() <= 1000.0);
    // The next band would end above the top.
    assert!(100.0 * 2f64.powf(10.0 / 3.0) > 1000.0);
}

/// An exact whole number of bands keeps its last edge despite the rounding of
/// the logarithm: 100..=400 is two octaves exactly.
#[test]
fn an_exact_octave_multiple_keeps_its_top_band() {
    assert_eq!(
        octave_band_edges(Hz::new(100.0), Hz::new(400.0), 1)
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        octave_band_edges(Hz::new(100.0), Hz::new(400.0), 6)
            .unwrap()
            .len(),
        13
    );
}

/// A range narrower than one band has no edges.
#[test]
fn a_range_narrower_than_a_band_has_no_octave_edges() {
    assert!(
        octave_band_edges(Hz::new(100.0), Hz::new(150.0), 1)
            .unwrap()
            .is_empty()
    );
}
