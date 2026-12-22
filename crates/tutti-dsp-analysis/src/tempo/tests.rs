use super::*;
use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn rate(hz: f64) -> SampleRate {
    SampleRate::new(hz).unwrap()
}

fn bpm(v: f64) -> Bpm {
    Bpm::new(v).unwrap()
}

/// `count` pulses `period` frames apart from frame 0, on `count * period` frames.
fn train(count: usize, period: usize) -> Vec<f64> {
    let mut v = vec![0.0; count * period];
    for k in 0..count {
        v[k * period] = 1.0;
    }
    v
}

fn estimate(curve: &[f64], frame_rate: f64, config: &TempoConfig) -> TempoEstimate {
    estimate_tempo(Series::new(curve), rate(frame_rate), config).unwrap()
}

/// The prior is 1 at its centre and `exp(-1/2)` one spread away, up or down: `log2(tempo / centre)
/// / spread` is `+-1` there. A wider spread weights the same tempo more.
#[test]
fn the_prior_is_one_at_the_centre_and_exp_minus_a_half_a_spread_away() {
    let centre = bpm(120.0);
    let half = (-0.5f64).exp();
    for spread in [0.5, 1.0, 2.0] {
        assert_eq!(prior_weight(120.0, centre, spread), 1.0);
        let up = 120.0 * 2f64.powf(spread);
        let down = 120.0 / 2f64.powf(spread);
        assert!((prior_weight(up, centre, spread) - half).abs() < 1e-12);
        assert!((prior_weight(down, centre, spread) - half).abs() < 1e-12);
    }
    assert!(prior_weight(60.0, centre, 2.0) > prior_weight(60.0, centre, 1.0));
}

/// The mean-removed autocorrelation of `K` pulses `P` frames apart on `K * P` frames, over its
/// value at lag 0, is exactly `(K - 1) / K` at lag `P`: with `m = 1/P`, the sum at lag `P` is
/// `(K - 1)(1 - 1/P)` and the power is `K (1 - 1/P)`. It peaks at `P` over every searched lag.
#[test]
fn a_pulse_train_peaks_at_its_period_with_coefficient_k_minus_one_over_k() {
    for (count, period) in [(16usize, 25usize), (12, 20), (10, 30)] {
        let curve = train(count, period);
        let config = TempoConfig::new();
        let periodicity = Periodicity::new(Series::new(&curve), rate(50.0), &config).unwrap();
        let want = (count - 1) as f64 / count as f64;
        assert!(
            (periodicity.coefficient(period) - want).abs() < 1e-12,
            "{count}x{period}"
        );
        let best = (periodicity.first_lag..=periodicity.last_lag)
            .max_by(|&a, &b| {
                periodicity
                    .coefficient(a)
                    .total_cmp(&periodicity.coefficient(b))
            })
            .unwrap();
        assert_eq!(best, period);
    }
}

/// The reported tempo is `60 rate / P` and the confidence is the coefficient at `P`. The frame
/// grid resolves a tempo to a fraction of a frame: the lag is within 0.15 frames of `P`.
#[test]
fn a_pulse_train_reads_its_tempo_and_confidence() {
    for (count, period) in [(16usize, 25usize), (12, 20), (10, 30)] {
        let estimate = estimate(&train(count, period), 50.0, &TempoConfig::new());
        let lag = 60.0 * 50.0 / estimate.tempo.get();
        assert!((lag - period as f64).abs() < 0.15, "{period}: lag {lag}");
        let want = (count - 1) as f64 / count as f64;
        assert!((estimate.confidence.get() - want).abs() < 1e-12);
    }
}

/// A pulse every 50 frames at 50 frames a second is 60 BPM, a half-strength pulse between each
/// pair reads 120 BPM (the autocorrelation at half the period is `2ab / (a^2 + b^2) = 0.8`, over
/// the prior's `exp(-1/2) = 0.607` at 60) with 60 among the alternatives, and a pulse of 0.1 is
/// too weak (`0.2 / 1.01 = 0.198`) to pay for the prior's weight and leaves 60.
#[test]
fn the_prior_picks_the_octave() {
    let pulses = |soft: f64| {
        let mut v = train(20, 50);
        for k in 0..19 {
            v[k * 50 + 25] = soft;
        }
        v
    };
    let near = |got: Bpm, want: f64| (got.get() - want).abs() < 1.5;

    let half = estimate(&pulses(0.5), 50.0, &TempoConfig::new());
    assert!(near(half.tempo, 120.0), "{:?}", half.tempo);
    assert!(
        half.alternatives.iter().any(|a| near(a.tempo, 60.0)),
        "{:?}",
        half.alternatives
    );

    let weak = estimate(&pulses(0.1), 50.0, &TempoConfig::new());
    assert!(near(weak.tempo, 60.0), "{:?}", weak.tempo);

    let centred = TempoConfig {
        centre: bpm(60.0),
        ..TempoConfig::new()
    };
    assert!(near(estimate(&pulses(0.5), 50.0, &centred).tempo, 60.0));

    let narrow = TempoConfig {
        spread: PriorSpread::new(0.1).unwrap(),
        ..TempoConfig::new()
    };
    assert!(near(estimate(&pulses(0.1), 50.0, &narrow).tempo, 120.0));

    let bare = TempoConfig {
        alternatives: 0,
        ..TempoConfig::new()
    };
    assert!(estimate(&pulses(0.5), 50.0, &bare).alternatives.is_empty());
}

/// The alternatives are ranked best first by the prior-weighted score, and the first is the
/// estimate's own runner-up: the weighted score at the winner is at least theirs.
#[test]
fn the_alternatives_are_ranked_and_bounded() {
    let mut v = train(20, 50);
    for k in 0..19 {
        v[k * 50 + 25] = 0.5;
    }
    let config = TempoConfig {
        alternatives: 1,
        ..TempoConfig::new()
    };
    let one = estimate(&v, 50.0, &config);
    assert_eq!(one.alternatives.len(), 1);
    let all = estimate(
        &v,
        50.0,
        &TempoConfig {
            alternatives: 16,
            ..TempoConfig::new()
        },
    );
    assert_eq!(all.alternatives.first(), one.alternatives.first());
    let weighted =
        |c: &TempoCandidate| c.strength.get() * prior_weight(c.tempo.get(), bpm(120.0), 1.0);
    // The refinement moves a tempo off its lag by under half a frame, which moves the weight by
    // less than the margin between ranks here.
    let scores: Vec<f64> = all.alternatives.iter().map(weighted).collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1] - 0.05), "{scores:?}");
}

/// Pulses 90 BPM apart, searched in 40..80 BPM, read 45: the period doubled, the nearest multiple
/// the range holds. The estimate and every alternative stay inside the range.
#[test]
fn the_estimate_stays_inside_the_range() {
    let config = TempoConfig {
        min: bpm(40.0),
        max: bpm(80.0),
        alternatives: 8,
        ..TempoConfig::new()
    };
    // 90 BPM at 60 frames a second is a pulse every 40 frames.
    let result = estimate(&train(20, 40), 60.0, &config);
    assert!(
        (result.tempo.get() - 45.0).abs() < 1.0,
        "{:?}",
        result.tempo
    );
    for tempo in core::iter::once(result.tempo).chain(result.alternatives.iter().map(|a| a.tempo)) {
        assert!((40.0..=80.0).contains(&tempo.get()), "{tempo:?} is outside");
    }
}

/// Pulses 24.8 frames apart at 100 frames a second repeat every 49.6 frames, 120.97 BPM: the
/// search stops at 120 and a refined tempo past it is limited to the edge.
#[test]
fn a_refined_tempo_is_clamped_to_the_range() {
    let mut curve = vec![0.0f64; 1500];
    let mut at = 3.0;
    while (at as usize) < curve.len() {
        curve[at as usize] = 1.0;
        at += 24.8;
    }
    let config = TempoConfig {
        min: bpm(60.0),
        max: bpm(120.0),
        ..TempoConfig::new()
    };
    assert_eq!(estimate(&curve, 100.0, &config).tempo, bpm(120.0));
}

/// A constant offset and a gain change neither the tempo nor the confidence: the mean is removed
/// and the power divides out. A power of two is exact in floating point.
#[test]
fn the_estimate_ignores_the_curves_level_and_gain() {
    let base = train(16, 25);
    let want = estimate(&base, 50.0, &TempoConfig::new());
    let scaled: Vec<f64> = base.iter().map(|v| v * 1024.0).collect();
    assert_eq!(estimate(&scaled, 50.0, &TempoConfig::new()), want);
    let lifted: Vec<f64> = base.iter().map(|v| v + 5.0).collect();
    let got = estimate(&lifted, 50.0, &TempoConfig::new());
    assert!((got.tempo.get() - want.tempo.get()).abs() < 1e-9);
    assert!((got.confidence.get() - want.confidence.get()).abs() < 1e-9);
}

/// Seeded noise has a low confidence: its autocorrelation at each lag past the first is a
/// zero-mean figure of standard deviation `1 / sqrt(n)`, `0.034` over 860 frames, and the
/// strongest of the 70 searched lags is under four deviations, `0.14`; the bound is `0.3`.
#[test]
fn noise_has_a_low_confidence() {
    let curve = noise(860, 7);
    assert!(
        estimate(&curve, 100.0, &TempoConfig::new())
            .confidence
            .get()
            < 0.3
    );
}

/// An `f32` curve reads the same figures as the `f64` one.
#[test]
fn an_f32_curve_reads_as_the_f64_one() {
    let curve = train(16, 25);
    let narrow: Vec<f32> = curve.iter().map(|&v| v as f32).collect();
    let got = estimate_tempo(Series::new(&narrow), rate(50.0), &TempoConfig::new()).unwrap();
    assert_eq!(got, estimate(&curve, 50.0, &TempoConfig::new()));
}

/// An offline decode refuses what it cannot read, by name, and computes nothing.
#[test]
fn bad_settings_and_curves_are_named_errors() {
    let curve = train(16, 25);
    let run = |curve: &[f64], hz: f64, config: &TempoConfig| {
        estimate_tempo(Series::new(curve), rate(hz), config)
    };
    let config = TempoConfig::new();
    // The range is not ordered, or holds no whole lag: 120..121 BPM at 1 frame a second.
    let inverted = TempoConfig {
        min: bpm(200.0),
        max: bpm(60.0),
        ..config
    };
    assert!(matches!(
        run(&curve, 50.0, &inverted),
        Err(TempoError::EmptyRange { .. })
    ));
    let narrow = TempoConfig {
        min: bpm(120.0),
        max: bpm(121.0),
        ..config
    };
    assert!(matches!(
        run(&curve, 1.0, &narrow),
        Err(TempoError::EmptyRange { .. })
    ));
    // 60 BPM at 50 frames a second needs two periods and two frames: 104.
    assert_eq!(
        run(&curve[..103], 50.0, &config),
        Err(TempoError::TooShort {
            needed: FrameCount::new(104),
            got: FrameCount::new(103)
        })
    );
    assert!(run(&curve[..104], 50.0, &config).is_ok());
    let mut poisoned = curve.clone();
    poisoned[200] = f64::NAN;
    poisoned[300] = f64::INFINITY;
    assert_eq!(
        run(&poisoned, 50.0, &config),
        Err(TempoError::NonFinite {
            frame: FrameIndex::new(200)
        })
    );
    assert_eq!(run(&[0.3; 400], 50.0, &config), Err(TempoError::NoSignal));
    assert_eq!(run(&[0.0; 400], 50.0, &config), Err(TempoError::NoSignal));
}

/// A pulse train 24.6 frames apart, rounded to whole frames, at 50 frames a second: the integer
/// lag is 25 (a tempo 0.4 frames off), and the parabola through the peak and its neighbours puts
/// the lag within 0.15 frames of 24.6.
#[test]
fn the_parabola_refines_the_lag_to_a_fraction_of_a_frame() {
    let mut curve = vec![0.0f64; 1600];
    let mut k = 0.0f64;
    loop {
        let at = (3.0 + 24.6 * k).round() as usize;
        if at >= curve.len() {
            break;
        }
        curve[at] = 1.0;
        k += 1.0;
    }
    let got = estimate(&curve, 50.0, &TempoConfig::new());
    let lag = 60.0 * 50.0 / got.tempo.get();
    assert!((lag - 24.6).abs() < 0.15, "lag {lag}");
}

/// A curve with no positive periodicity in the range (a pulse every 100 frames, searched over lags
/// 15..=50) has confidence 0, no alternatives, and reads the highest tempo: its scores are all zero
/// and the first lag is the best of a tie.
#[test]
fn a_curve_with_no_periodicity_in_range_reads_zero_confidence_at_the_highest_tempo() {
    let got = estimate(&train(16, 100), 50.0, &TempoConfig::new());
    assert_eq!(got.confidence.get(), 0.0);
    assert!(got.alternatives.is_empty());
    assert_eq!(got.tempo, bpm(200.0));
}

/// Peaks are best first and a tie goes to the lower index; a plateau is one peak at its start and
/// an edge that the score rises towards is a peak.
#[test]
fn peaks_are_ranked_best_first_and_a_tie_goes_to_the_lower_index() {
    assert_eq!(
        ranked_peaks(&[1.0, 0.0, 3.0, 0.0, 3.0, 0.0, 2.0]),
        [2, 4, 6, 0]
    );
    assert_eq!(ranked_peaks(&[0.0, 2.0, 2.0, 0.0, 5.0]), [4, 1]);
    assert_eq!(ranked_peaks(&[0.0, 0.0, 0.0]), [0]);
}

/// The first lag searched is 2, so the refinement has a neighbour below it, whatever the
/// frame rate and the fastest tempo ask: 3000 BPM at 50 frames a second is a lag of 1.
#[test]
fn the_first_lag_is_two_at_least() {
    let config = TempoConfig {
        max: bpm(3000.0),
        ..TempoConfig::new()
    };
    let periodicity = Periodicity::new(Series::new(&train(16, 25)), rate(50.0), &config).unwrap();
    assert_eq!(periodicity.first_lag, 2);
    assert_eq!(
        periodicity.values.len(),
        periodicity.last_lag - periodicity.first_lag + 3
    );
}

/// A range of one tempo is empty, though it holds a lag: `min` must be below `max`.
#[test]
fn a_range_of_one_tempo_is_empty() {
    let config = TempoConfig {
        min: bpm(120.0),
        max: bpm(120.0),
        ..TempoConfig::new()
    };
    assert!(matches!(
        estimate_tempo(Series::new(&train(16, 25)), rate(50.0), &config),
        Err(TempoError::EmptyRange { .. })
    ));
}

/// The score is the coefficient times the prior's weight, and a negative coefficient scores zero
/// at every tempo, where its product with the prior would rise towards zero away from the centre.
#[test]
fn a_negative_coefficient_scores_zero() {
    let config = TempoConfig::new();
    assert_eq!(score(-0.4, 60.0, &config), 0.0);
    assert_eq!(score(-0.4, 120.0, &config), 0.0);
    let half = (-0.5f64).exp();
    assert!((score(0.5, 60.0, &config) - 0.5 * half).abs() < 1e-12);
    assert_eq!(score(0.5, 120.0, &config), 0.5);
}

/// An alternative is a peak with a score: a plateau of zero scores is not listed.
#[test]
fn an_alternative_has_a_positive_strength() {
    let config = TempoConfig {
        alternatives: 16,
        ..TempoConfig::new()
    };
    let got = estimate(&train(16, 25), 50.0, &config);
    assert!(
        got.alternatives.iter().all(|a| a.strength.get() > 0.0),
        "{:?}",
        got.alternatives
    );
}

/// A spread is finite and above zero; none clamps, and the default is one octave.
#[test]
fn a_spread_is_finite_and_above_zero() {
    check_range_contract(&RangeContract {
        new: PriorSpread::new,
        get: PriorSpread::get,
        valid: &[f64::MIN_POSITIVE, 0.1, 1.0, 2.0, f64::MAX],
        invalid: &[0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
    assert_eq!(PriorSpread::default().get(), 1.0);
}
