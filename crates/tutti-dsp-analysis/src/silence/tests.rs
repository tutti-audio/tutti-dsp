use super::*;
use core::num::NonZeroUsize;
use tutti_dsp_fixtures::sine;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate};

fn regions(signal: &[f64], config: &SilenceConfig) -> Vec<(usize, usize)> {
    silence_regions(signal, config)
        .unwrap()
        .iter()
        .map(|r| (r.start.get(), r.end.get()))
        .collect()
}

/// A signal of `len` samples quiet but for loud runs `(start, end)`.
fn runs(len: usize, loud: &[(usize, usize)]) -> Vec<f64> {
    let mut v = vec![0.0; len];
    for &(a, b) in loud {
        v[a..b].fill(0.5);
    }
    v
}

fn level(db: f64) -> FiniteDb {
    FiniteDb::new(db).unwrap()
}

fn config(min_silence: usize) -> SilenceConfig {
    SilenceConfig::new(level(-20.0), NonZeroUsize::new(min_silence).unwrap())
}

/// The regions of a built signal are its loud runs, where a quiet gap of at least the minimum cuts
/// and a shorter one does not: gaps of 49 and 50 samples around a minimum of 50.
#[test]
fn a_gap_of_the_minimum_cuts_and_a_shorter_one_does_not() {
    let signal = runs(400, &[(10, 20), (69, 80), (130, 140)]);
    // Gaps: 20..69 is 49 quiet samples, 80..130 is 50.
    assert_eq!(regions(&signal, &config(50)), [(10, 80), (130, 140)]);
    assert_eq!(
        regions(&signal, &config(49)),
        [(10, 20), (69, 80), (130, 140)]
    );
    assert_eq!(regions(&signal, &config(51)), [(10, 140)]);
}

/// The padding widens a region before and after, clamps at the signal's ends, and joins regions
/// that touch: a pad of 5 on each side of runs 10 apart.
#[test]
fn padding_widens_clamps_and_joins() {
    let signal = runs(100, &[(3, 8), (30, 40), (50, 60)]);
    let padded = SilenceConfig {
        pre_padding: Samples::new(5),
        post_padding: Samples::new(5),
        ..config(5)
    };
    // 3..8 pads to 0..13 (clamped at 0), 30..40 to 25..45, and 50..60 to 45..65, which touches 45.
    assert_eq!(regions(&signal, &padded), [(0, 13), (25, 65)]);
    let late = runs(100, &[(90, 98)]);
    assert_eq!(regions(&late, &padded), [(85, 100)]);
    // The two sides are separate.
    let pre = SilenceConfig {
        pre_padding: Samples::new(2),
        ..config(5)
    };
    assert_eq!(regions(&signal, &pre), [(1, 8), (28, 40), (48, 60)]);
    let post = SilenceConfig {
        post_padding: Samples::new(2),
        ..config(5)
    };
    assert_eq!(regions(&signal, &post), [(3, 10), (30, 42), (50, 62)]);
}

/// A sample is loud at the threshold's amplitude: at 0 dB, a magnitude of exactly 1 counts and
/// 0.999 does not; a negative sample counts by its magnitude.
#[test]
fn a_sample_at_the_threshold_is_loud() {
    let unity = SilenceConfig::new(level(0.0), NonZeroUsize::new(1).unwrap());
    assert_eq!(
        regions(&[0.0, 0.999, 0.0, 1.0, 0.0, -1.0, 0.0], &unity),
        [(3, 4), (5, 6)]
    );
}

/// A 100 Hz sine at 48 kHz has a period of 480 samples and two zero crossings a period. At -20 dB
/// (amplitude 0.1) the samples with `|sin x| < 0.1`, `|x| < 0.10017` rad, are `0.2003 / (2 pi /
/// 480) = 15.3` of them around a crossing. A minimum of 30 quiet samples keeps the ten cycles in
/// one region, which starts at the first loud sample (8) and ends at the last (4792); a minimum of
/// 10 cuts at each of the 19 interior crossings, 20 regions.
#[test]
fn a_sines_zero_crossings_stay_inside_its_region() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let mut signal = sine(4800, Hz::new(100.0), rate);
    signal.extend(vec![0.0; 2000]);
    assert_eq!(regions(&signal, &config(30)), [(8, 4793)]);
    assert_eq!(regions(&signal, &config(10)).len(), 20);
}

/// Silence and nothing have no regions; a signal that is always loud is one region; a minimum of 1
/// cuts at every quiet sample.
#[test]
fn silence_loudness_and_a_minimum_of_one() {
    assert!(regions(&[0.0; 50], &config(10)).is_empty());
    assert!(regions(&[], &config(10)).is_empty());
    assert_eq!(regions(&[0.5; 50], &config(10)), [(0, 50)]);
    let signal = runs(20, &[(2, 4), (5, 7)]);
    assert_eq!(regions(&signal, &config(1)), [(2, 4), (5, 7)]);
}

/// The regions are ascending and disjoint, and each loud sample is in one (a property over a
/// seeded run of bursts and gaps).
#[test]
fn regions_are_ascending_disjoint_and_cover_every_loud_sample() {
    let draws = tutti_dsp_fixtures::noise(300, 3);
    let signal: Vec<f64> = draws
        .iter()
        .map(|&v| if v > 0.6 { 0.5 } else { 0.0 })
        .collect();
    for min in [1usize, 3, 8] {
        let padded = SilenceConfig {
            pre_padding: Samples::new(2),
            post_padding: Samples::new(1),
            ..config(min)
        };
        let found = silence_regions(&signal, &padded).unwrap();
        for pair in found.windows(2) {
            assert!(pair[0].end < pair[1].start, "{pair:?}");
        }
        for (i, &v) in signal.iter().enumerate() {
            if v != 0.0 {
                assert!(
                    found.iter().any(|r| r.start.get() <= i && i < r.end.get()),
                    "sample {i} is loud and in no region (min {min})"
                );
            }
        }
    }
}

/// An `f32` signal reads as the `f64` one.
#[test]
fn an_f32_signal_reads_as_the_f64_one() {
    let signal = runs(100, &[(10, 20), (60, 70)]);
    let narrow: Vec<f32> = signal.iter().map(|&v| v as f32).collect();
    let want = silence_regions(&signal, &config(10)).unwrap();
    assert_eq!(silence_regions(&narrow, &config(10)).unwrap(), want);
}

/// An offline scan names what it cannot read: the first non-finite sample.
#[test]
fn a_non_finite_sample_is_a_named_error() {
    let mut signal = runs(40, &[(5, 10)]);
    signal[12] = f64::NAN;
    signal[20] = f64::INFINITY;
    assert_eq!(
        silence_regions(&signal, &config(5)),
        Err(SilenceError::NonFinite { index: 12 })
    );
}

/// A threshold is a finite level; none clamps.
#[test]
fn a_threshold_is_a_finite_level() {
    check_range_contract(&RangeContract {
        new: FiniteDb::new,
        get: FiniteDb::get,
        valid: &[-120.0, -20.0, 0.0, 6.0, f64::MAX, -f64::MAX],
        invalid: &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
    assert_eq!(level(-20.0).db(), Db::new(-20.0));
}
