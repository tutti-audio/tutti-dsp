use super::*;
use tutti_spectrum::{ColumnCount, Grid};

const PROFILES: [KeyProfile; 2] = [KeyProfile::Krumhansl, KeyProfile::Temperley];

fn key(tonic: usize, mode: Mode) -> Key {
    Key {
        tonic: PitchClass::from_semitones_above_c(tonic as u8),
        mode,
    }
}

/// The profile of `mode` rotated to `tonic`: the rating of the tonic sits at column `tonic`.
fn rotated(profile: KeyProfile, mode: Mode, tonic: usize) -> [f64; 12] {
    let p = profile.ratings(mode);
    core::array::from_fn(|i| p[(i + 12 - tonic) % 12])
}

fn estimate(profile: KeyProfile, chroma: &[f64; 12]) -> Result<KeyEstimate, KeyError> {
    estimate_key(profile, Spectrum::of_classes(chroma))
}

/// An independent Pearson correlation of two vectors.
fn pearson(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let (ma, mb) = (a.iter().sum::<f64>() / 12.0, b.iter().sum::<f64>() / 12.0);
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

/// The profile itself, rotated to any tonic, reads that key and correlates at exactly 1 (to
/// rounding): the invariant of Pearson correlation against the profile used.
#[test]
fn a_profile_rotated_to_a_tonic_reads_that_key_with_correlation_one() {
    for profile in PROFILES {
        for mode in [Mode::Major, Mode::Minor] {
            for tonic in 0..12 {
                let e = estimate(profile, &rotated(profile, mode, tonic)).unwrap();
                assert_eq!(e.key, key(tonic, mode), "{profile:?} {mode:?} {tonic}");
                assert!((e.correlation.get() - 1.0).abs() < 1e-12);
                assert!((e.confidence.get() - 1.0).abs() < 1e-9);
            }
        }
    }
}

/// Pearson correlation ignores scale and offset: `a * chroma + b` reads the same key, with the
/// same correlation, confidence and runner-up.
#[test]
fn scale_and_offset_do_not_move_the_reading() {
    let base: [f64; 12] = core::array::from_fn(|i| ((i * 7 + 3) % 11) as f64);
    let want = estimate(KeyProfile::Krumhansl, &base).unwrap();
    for (a, b) in [(3.0, 0.0), (0.5, 4.0), (1000.0, 2.0)] {
        let scaled = base.map(|v| a * v + b);
        let got = estimate(KeyProfile::Krumhansl, &scaled).unwrap();
        assert_eq!(got.key, want.key);
        assert_eq!(got.runner_up, want.runner_up);
        assert!((got.correlation.get() - want.correlation.get()).abs() < 1e-9);
        assert!((got.confidence.get() - want.confidence.get()).abs() < 1e-9);
    }
}

/// The notes of the C major scale read C major under both profiles, and those of A natural minor
/// (the same notes, from A) read A minor under Temperley's, which reads minor keys better.
#[test]
fn a_major_scale_reads_its_key() {
    let c_major = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    for profile in PROFILES {
        assert_eq!(
            estimate(profile, &c_major).unwrap().key,
            key(0, Mode::Major)
        );
    }
    // A harmonic minor scale from E: E F# G A B C D# (the raised seventh names a minor key).
    let mut e_minor = [0.0; 12];
    for n in [4, 6, 7, 9, 11, 0, 3] {
        e_minor[n] = 1.0;
    }
    assert_eq!(
        estimate(KeyProfile::Temperley, &e_minor).unwrap().key,
        key(4, Mode::Minor)
    );
}

/// The confidence is `(r1 - r2) / (1 - r2)` of the two best correlations, and the correlation and
/// runner-up are those of an independent 24-way Pearson search.
#[test]
fn the_confidence_is_the_gap_to_the_runner_up_over_the_distance_to_a_fit() {
    // C major with a half-weight G major on top: close keys, so the runner-up is near.
    let c = rotated(KeyProfile::Krumhansl, Mode::Major, 0);
    let g = rotated(KeyProfile::Krumhansl, Mode::Major, 7);
    let mixed: [f64; 12] = core::array::from_fn(|i| c[i] + 0.5 * g[i]);
    let mut scores: Vec<(f64, Key)> = Vec::new();
    for mode in [Mode::Major, Mode::Minor] {
        for tonic in 0..12 {
            scores.push((
                pearson(&mixed, &rotated(KeyProfile::Krumhansl, mode, tonic)),
                key(tonic, mode),
            ));
        }
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (r1, r2) = (scores[0].0, scores[1].0);

    let e = estimate(KeyProfile::Krumhansl, &mixed).unwrap();
    assert_eq!((e.key, e.runner_up), (scores[0].1, scores[1].1));
    assert!((e.correlation.get() - r1).abs() < 1e-12);
    assert!((e.confidence.get() - (r1 - r2) / (1.0 - r2)).abs() < 1e-12);
    assert!(e.confidence.get() < 1.0);
}

/// Two keys tied on the correlation are a confidence of zero: a chroma that fits a key and its
/// transposition by a tritone alike. The tie goes to the lower index (major, the lower tonic).
#[test]
fn a_tie_is_zero_confidence_and_goes_to_the_lower_key() {
    let c = rotated(KeyProfile::Temperley, Mode::Major, 0);
    let f_sharp = rotated(KeyProfile::Temperley, Mode::Major, 6);
    // The sum of C and F# is symmetric under a tritone, so C and F# major correlate alike.
    let both: [f64; 12] = core::array::from_fn(|i| c[i] + f_sharp[i]);
    let e = estimate(KeyProfile::Temperley, &both).unwrap();
    assert_eq!(e.key, key(0, Mode::Major));
    assert_eq!(e.runner_up, key(6, Mode::Major));
    assert!(e.confidence.get() < 1e-9);
}

/// A silent or flat chroma has no key; a NaN, an infinity or a negative column is named.
#[test]
fn a_chroma_with_no_spread_or_a_bad_value_is_refused_by_name() {
    for flat in [[0.0; 12], [1.0; 12], [1e-9; 12], [7.5; 12]] {
        assert_eq!(
            estimate(KeyProfile::Krumhansl, &flat).unwrap_err(),
            KeyError::NoTonalContent
        );
    }
    let mut bad = [1.0; 12];
    bad[3] = f64::NAN;
    assert_eq!(
        estimate(KeyProfile::Krumhansl, &bad).unwrap_err(),
        KeyError::NonFiniteInput
    );
    bad[3] = f64::INFINITY;
    assert_eq!(
        estimate(KeyProfile::Krumhansl, &bad).unwrap_err(),
        KeyError::NonFiniteInput
    );
    bad[3] = -0.1;
    assert_eq!(
        estimate(KeyProfile::Krumhansl, &bad).unwrap_err(),
        KeyError::NegativeInput
    );
}

/// The mean of the frames is per column, and zero for no frames.
#[test]
fn the_mean_chroma_is_the_column_mean() {
    let data: Vec<f32> = (0..36)
        .map(|i| (i % 12) as f32 + (i / 12) as f32 * 3.0)
        .collect();
    let grid = Grid::<f32, Class>::new(data, ColumnCount::TWELVE).unwrap();
    let mut out = [0.0f32; 12];
    mean_chroma(grid.as_view(), SpectrumMut::of_classes(&mut out));
    for (k, v) in out.iter().enumerate() {
        assert_eq!(*v, k as f32 + 3.0, "column {k}");
    }
    let empty = Grid::<f32, Class>::new(Vec::new(), ColumnCount::TWELVE).unwrap();
    mean_chroma(empty.as_view(), SpectrumMut::of_classes(&mut out));
    assert_eq!(out, [0.0; 12]);
}

/// The published ordering of the Krumhansl-Kessler major ratings: the tonic is rated highest,
/// then the dominant, the mediant and the subdominant, and the chromatic notes under the scale
/// tones around them.
#[test]
fn the_krumhansl_major_ratings_follow_the_published_ordering() {
    let r = KeyProfile::Krumhansl.ratings(Mode::Major);
    let (tonic, dominant, mediant, subdominant) = (r[0], r[7], r[4], r[5]);
    assert!(tonic > dominant && dominant > mediant && mediant > subdominant);
    let scale = [0, 2, 4, 5, 7, 9, 11];
    for chromatic in [1, 3, 6, 8, 10] {
        assert!(scale.iter().all(|&d| r[d] > r[chromatic]), "{chromatic}");
    }
}

/// The tables read as published: the sum of each profile and its third degree, summed by hand
/// from the source tables (Krumhansl 1990, p. 80; Temperley 1999, Figs. 1 and 4). The rotation tests above read the
/// same tables, so a wrong number would not show there.
#[test]
fn the_tables_hold_the_published_values() {
    // (profile, mode, sum of the twelve ratings, rating of the third above the tonic)
    let published = [
        (KeyProfile::Krumhansl, Mode::Major, 41.79, 4.38),
        (KeyProfile::Krumhansl, Mode::Minor, 44.51, 5.38),
        (KeyProfile::Temperley, Mode::Major, 38.5, 4.5),
        (KeyProfile::Temperley, Mode::Minor, 38.5, 4.5),
    ];
    for (profile, mode, sum, third) in published {
        let r = profile.ratings(mode);
        assert!(
            (r.iter().sum::<f64>() - sum).abs() < 1e-9,
            "{profile:?} {mode:?}"
        );
        let third_degree = if mode == Mode::Major { r[4] } else { r[3] };
        assert_eq!(third_degree, third, "{profile:?} {mode:?}");
    }
}
