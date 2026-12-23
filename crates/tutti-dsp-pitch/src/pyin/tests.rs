use super::*;
use core::f64::consts::TAU;
use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

const RATE: f64 = 16_000.0;
/// A 10 ms hop at 16 kHz.
const HOP: usize = 160;
/// The frame of the default band at 16 kHz: twice the longest period, `16000 / 55 = 290`.
const FRAME: usize = 580;

fn positive(hz: f64) -> PositiveHz {
    PositiveHz::new(hz).unwrap()
}

fn rate() -> SampleRate {
    SampleRate::new(RATE).unwrap()
}

fn tracker() -> Pyin {
    Pyin::new(PyinConfig::new(rate())).unwrap()
}

fn track(x: &[f32]) -> Vec<PitchReading> {
    tracker().track(x.windows(FRAME).step_by(HOP)).unwrap()
}

fn cents(a: f64, b: f64) -> f64 {
    1200.0 * (a / b).log2()
}

/// The frames whose whole buffer lies in samples `from..to`.
fn frames_within(from: usize, to: usize, frames: usize) -> impl Iterator<Item = usize> {
    (0..frames).filter(move |i| i * HOP >= from && i * HOP + FRAME <= to)
}

/// `len` samples of a 0.5-amplitude sine at `frequency`.
fn tone(frequency: f64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|n| (0.5 * (TAU * frequency * n as f64 / RATE).sin()) as f32)
        .collect()
}

/// `a1 cos(w n) + cos(2 w n)` scaled to peak under 1, with `a1` per sample.
fn two_harmonics(f0: f64, a1: impl Fn(usize) -> f64, len: usize) -> Vec<f32> {
    let w = TAU * f0 / RATE;
    (0..len)
        .map(|n| {
            let t = n as f64 * w;
            (0.4 * (a1(n) * t.cos() + (2.0 * t).cos())) as f32
        })
        .collect()
}

/// The weights of the prior are the Beta density at `s = i / 100`, `s^(alpha-1) (1-s)^(beta-1)`,
/// normalized to a distribution: their ratio is the density's, they sum to 1, they peak at the
/// mode `(alpha - 1) / (alpha + beta - 2)` and their mean is the configured mean (the continuous
/// mean is `alpha / (alpha + beta) = m`; the grid puts each cell's mass at its upper edge, which
/// raises it by at most the step 0.01). The paper's three means.
#[test]
fn the_threshold_weights_are_the_beta_prior() {
    for mean in [0.1, 0.15, 0.2] {
        let beta = 2.0 * (1.0 - mean) / mean;
        assert!((2.0 / (2.0 + beta) - mean).abs() < 1e-12);
        let weights = threshold_weights(mean);
        let total: f64 = weights.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "mean {mean}: {total}");
        for i in 0..THRESHOLDS - 1 {
            let (s, t) = ((i + 1) as f64 / 100.0, (i + 2) as f64 / 100.0);
            let density = (t / s) * ((1.0 - t) / (1.0 - s)).powf(beta - 1.0);
            assert!(
                (weights[i + 1] / weights[i] - density).abs() < 1e-9 * density.max(1.0),
                "mean {mean}, step {i}"
            );
        }
        let mode = (2.0 - 1.0) / (2.0 + beta - 2.0);
        let peak = (0..THRESHOLDS)
            .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
            .unwrap();
        assert!(
            ((peak + 1) as f64 / 100.0 - mode).abs() <= 0.005 + 1e-12,
            "mean {mean}: peak at {}, mode {mode}",
            (peak + 1) as f64 / 100.0
        );
        let got: f64 = weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * (i + 1) as f64 / 100.0)
            .sum();
        assert!(got >= mean && got - mean <= 0.01, "mean {mean}: {got}");
    }
}

/// Every row of the decoder's transition matrix, at the default grid, sums to 1: the moves out of
/// any state, edge bins included, are a distribution.
#[test]
fn every_row_of_the_transition_matrix_sums_to_one() {
    let pyin = tracker();
    // 55 to 880 Hz is four octaves: 4800 cents, 481 bins.
    assert_eq!(pyin.bins, 481);
    let states = (pyin.bins * 2) as u16;
    for from in 0..states {
        let sum: f64 = (0..states)
            .filter_map(|to| pyin.transition.log_probability(from, to))
            .map(f64::exp)
            .sum();
        assert!((sum - 1.0).abs() < 1e-12, "row {from}: {sum}");
    }
}

/// A steady sine is voiced at its frequency on every frame. The bound is the grid's half step (5
/// cents) plus the parabola's error on `d'`: the weight `1 / tau` of the cumulative mean tilts the
/// dip by at most half a sample over `tau`, `1731 * 0.5 / tau^2` cents.
#[test]
fn a_steady_sine_is_its_frequency_within_half_a_grid_step() {
    for frequency in [110.0, 300.0, 440.0, 700.0] {
        let tau = RATE / frequency;
        let bound = 5.0 + 1731.2 * 0.5 / (tau * tau);
        let frames = track(&tone(frequency, 16_000));
        assert_eq!(frames.len(), (16_000 - FRAME) / HOP + 1);
        for (i, reading) in frames.iter().enumerate() {
            let PitchReading::Voiced {
                frequency: got,
                certainty,
            } = *reading
            else {
                panic!("{frequency} Hz frame {i} unvoiced");
            };
            let off = cents(got.get(), frequency).abs();
            assert!(off <= bound, "{frequency} Hz frame {i}: {off} cents");
            assert!(
                certainty.get() > 0.99,
                "{frequency} Hz frame {i}: {certainty}"
            );
        }
    }
}

/// Silence and white noise have no dip under the prior's mass: every frame is unvoiced.
#[test]
fn silence_and_white_noise_are_unvoiced() {
    let hiss: Vec<f32> = noise(16_000, 3).iter().map(|&v| (0.5 * v) as f32).collect();
    for (name, x) in [("silence", vec![0.0f32; 16_000]), ("noise", hiss)] {
        for (i, reading) in track(&x).iter().enumerate() {
            assert_eq!(*reading, PitchReading::Unvoiced, "{name} frame {i}");
        }
    }
}

/// A tone, a gap, a tone: frames whose buffer is wholly in a part take its state, and the track
/// changes state exactly twice, each change within `ceil(FRAME / HOP) = 4` frames of the gap's edge.
#[test]
fn a_gap_is_unvoiced_between_voiced_tones() {
    let (gap_from, gap_to, len) = (6400, 11_200, 19_200);
    let mut x = tone(440.0, len);
    x[gap_from..gap_to].fill(0.0);
    let frames = track(&x);
    for i in frames_within(0, gap_from, frames.len()) {
        assert!(frames[i].is_voiced(), "tone frame {i}");
    }
    for i in frames_within(gap_from, gap_to, frames.len()) {
        assert!(!frames[i].is_voiced(), "gap frame {i}");
    }
    for i in frames_within(gap_to, len, frames.len()) {
        assert!(frames[i].is_voiced(), "tone frame {i}");
    }
    let changes: Vec<usize> = (1..frames.len())
        .filter(|&i| frames[i].is_voiced() != frames[i - 1].is_voiced())
        .collect();
    assert_eq!(changes.len(), 2, "{changes:?}");
    assert!(changes[0].abs_diff(gap_from / HOP) <= 4, "{changes:?}");
    assert!(changes[1].abs_diff(gap_to / HOP) <= 4, "{changes:?}");
}

/// A tone at 220 Hz whose second harmonic is the strong partial: `d'` at half the period is
/// `2 a1^2 / (1 + a1^2)` for a fundamental of amplitude `a1` against a unit second harmonic, 0.077
/// at `a1 = 0.2`, under YIN's 0.1. Plain YIN at 0.1 reports the octave on every such frame. A
/// strong fundamental comes first, and pYIN keeps it through the weak stretch: there the
/// thresholds under 0.077 (about 0.4 of the prior) still select the fundamental, and the octave is
/// 1200 cents away, five transition widths.
#[test]
fn the_track_holds_the_fundamental_where_plain_yin_reports_the_octave() {
    let switch_at = 6400;
    let len = 16_000;
    let x = two_harmonics(220.0, |n| if n < switch_at { 1.0 } else { 0.2 }, len);
    let mut config = YinConfig::new(rate());
    (config.lowest, config.highest) = (positive(55.0), positive(880.0));
    let mut plain = Yin::new(config).unwrap();
    let frames = track(&x);
    let weak: Vec<usize> = frames_within(switch_at, len, frames.len()).collect();
    assert!(weak.len() > 50);
    for &i in &weak {
        let reading = plain.process(&x[i * HOP..i * HOP + FRAME]).unwrap();
        let hz = reading.frequency().expect("plain frame voiced").get();
        assert!(cents(hz, 440.0).abs() < 30.0, "plain YIN frame {i}: {hz}");
    }
    for (i, reading) in frames.iter().enumerate() {
        if i * HOP + FRAME <= switch_at || i * HOP >= switch_at {
            let hz = reading
                .frequency()
                .unwrap_or_else(|| panic!("frame {i} unvoiced"));
            assert!(cents(hz.get(), 220.0).abs() <= 6.0, "frame {i}: {hz}");
        }
    }
}

/// A chirp from 200 Hz at 100 Hz/s: the instantaneous frequency is `200 + 100 t`, which moves at
/// most `1731 * 100 / 200 = 866` cents a second. A frame reads `FRAME` samples (36.25 ms) whose
/// estimate is the frequency at the middle of them within the drift over half that span, 15.7
/// cents, plus the grid and the parabola (6 cents). Between frames the track moves by less than
/// the transition width.
#[test]
fn a_glide_is_followed_within_the_transition_band() {
    let x: Vec<f32> = (0..16_000)
        .map(|n| {
            let t = n as f64 / RATE;
            (0.5 * (TAU * (200.0 * t + 50.0 * t * t)).sin()) as f32
        })
        .collect();
    let frames = track(&x);
    let mut last: Option<f64> = None;
    for (i, reading) in frames.iter().enumerate() {
        let got = reading
            .frequency()
            .unwrap_or_else(|| panic!("frame {i} unvoiced"))
            .get();
        let centre = (i * HOP + FRAME / 2) as f64 / RATE;
        let want = 200.0 + 100.0 * centre;
        assert!(
            cents(got, want).abs() <= 15.7 + 6.0,
            "frame {i}: {got} against {want}"
        );
        if let Some(previous) = last {
            assert!(cents(got, previous).abs() <= 250.0, "frame {i}");
        }
        last = Some(got);
    }
}

/// A small model: 100 to 102 Hz is 34 cents, 4 bins of 10 cents, 8 states, so every path of five
/// frames (8^5) can be scored.
fn small() -> Pyin {
    let mut config = PyinConfig::new(rate());
    (config.lowest, config.highest) = (positive(100.0), positive(102.0));
    config.transition_width = PitchTransitionWidth::new(20.0).unwrap();
    Pyin::new(config).unwrap()
}

/// The decoded path scores as high as the best of all paths, written out: the sum of the emission
/// and the transition log probabilities of each step.
#[test]
fn the_decoded_path_is_the_best_of_all_paths() {
    let pyin = small();
    assert_eq!(pyin.bins, 4);
    let frames = 5;
    // Weights on bins that disagree between frames, and one frame with little on the grid.
    let observed: [[f64; 4]; 5] = [
        [0.6, 0.1, 0.0, 0.2],
        [0.0, 0.5, 0.3, 0.0],
        [0.3, 0.0, 0.0, 0.6],
        [0.01, 0.0, 0.02, 0.0],
        [0.0, 0.2, 0.7, 0.05],
    ];
    let observe = |t: usize, into: &mut [f64]| {
        into.copy_from_slice(&observed[t]);
        Ok(observed[t].iter().sum())
    };
    let (path, _) = Pyin::decode(pyin.transition.clone(), pyin.bins, frames, observe).unwrap();
    let emission = |t: usize, state: u16| {
        let (layer, bin) = (usize::from(state) / 4, usize::from(state) % 4);
        let placed: f64 = observed[t].iter().sum();
        let weight = if layer == 0 {
            observed[t][bin]
        } else {
            (1.0 - placed) / 4.0
        };
        weight.max(EMISSION_FLOOR).ln()
    };
    let score = |states: &[u16]| -> f64 {
        let mut total = emission(0, states[0]);
        for t in 1..frames {
            let Some(step) = pyin.transition.log_probability(states[t - 1], states[t]) else {
                return f64::NEG_INFINITY;
            };
            total += step + emission(t, states[t]);
        }
        total
    };
    let mut best = f64::NEG_INFINITY;
    let mut states = [0u16; 5];
    for code in 0..8usize.pow(5) {
        for (t, s) in states.iter_mut().enumerate() {
            *s = (code / 8usize.pow(t as u32) % 8) as u16;
        }
        best = best.max(score(&states));
    }
    assert!(best.is_finite());
    assert!(
        (score(&path) - best).abs() < 1e-9,
        "decoded {path:?} scores {}, best {best}",
        score(&path)
    );
}

/// A glide whose one frame favours the octave: per-frame the octave bin wins (0.6 against 0.4),
/// the decoded track stays on the glide, because the octave is 120 bins from its neighbours.
#[test]
fn a_frame_that_favours_the_octave_follows_its_neighbours() {
    let pyin = tracker();
    let frames = 20;
    let bin_at = |t: usize| 200 + 2 * t;
    let (path, _) = Pyin::decode(pyin.transition.clone(), pyin.bins, frames, |t, into| {
        if t == 9 {
            into[bin_at(t) + 120] = 0.6;
            into[bin_at(t)] = 0.4;
        } else {
            into[bin_at(t)] = 1.0;
        }
        Ok(1.0)
    })
    .unwrap();
    for (t, &state) in path.iter().enumerate() {
        assert_eq!(usize::from(state), bin_at(t), "frame {t}");
    }
}

/// A flicker of evidence for "unvoiced" is smoothed away unless it lasts. With weight `w` on the
/// fixed bin, a frame prefers the unvoiced layer when `w < (1 - w) / bins`; a run of `n` such frames
/// between voiced ones takes the unvoiced layer when its gain `n ln(u / w)` pays for the two
/// switches, `2 ln((1 - switch) / switch)` (the pitch terms are the same on both paths).
#[test]
fn an_unvoiced_stretch_must_pay_for_its_two_switches() {
    let pyin = tracker();
    let (w, switch) = (0.0015, 0.01);
    let unvoiced = (1.0 - w) / pyin.bins as f64;
    assert!(unvoiced > w);
    let per_frame = (unvoiced / w).ln();
    let cost = 2.0 * ((1.0 - switch) / switch).ln();
    let flips_at = (cost / per_frame).ceil() as usize;
    assert!(flips_at > 10 && flips_at < 60, "{flips_at}");
    for run in [1, flips_at - 1, flips_at, flips_at + 1] {
        let frames = run + 20;
        let (path, _) = Pyin::decode(pyin.transition.clone(), pyin.bins, frames, |t, into| {
            if (10..10 + run).contains(&t) {
                into[240] = w;
                Ok(w)
            } else {
                into[240] = 1.0;
                Ok(1.0)
            }
        })
        .unwrap();
        let unvoiced_frames = path
            .iter()
            .filter(|&&s| usize::from(s) >= pyin.bins)
            .count();
        let want = if run >= flips_at { run } else { 0 };
        assert_eq!(unvoiced_frames, want, "a run of {run}, flips at {flips_at}");
    }
}

/// A tracker reused gives what a fresh one gives.
#[test]
fn a_reused_tracker_equals_a_fresh_one() {
    let x = tone(300.0, 8_000);
    let mut reused = tracker();
    let first = reused.track(x.windows(FRAME).step_by(HOP)).unwrap();
    let mut noisy = tone(150.0, 4_000);
    noisy[1000] = f32::NAN;
    assert!(reused.track(noisy.windows(FRAME).step_by(HOP)).is_err());
    assert_eq!(reused.track(x.windows(FRAME).step_by(HOP)).unwrap(), first);
    assert_eq!(
        tracker().track(x.windows(FRAME).step_by(HOP)).unwrap(),
        first
    );
}

/// An offline decode refuses a non-finite sample, naming the first frame and sample, wherever
/// it is; and a frame of the wrong length, naming the frame.
#[test]
fn a_non_finite_sample_and_a_wrong_frame_are_named() {
    let clean = tone(300.0, 5_000);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = clean.clone();
        x[1100] = bad;
        // The first frame that reaches sample 1100 names it, at its own offset.
        let first = (0..).find(|f| f * HOP + FRAME > 1100).unwrap();
        assert_eq!(
            tracker().track(x.windows(FRAME).step_by(HOP)),
            Err(PyinError::NonFinite {
                frame: FrameIndex::new(first),
                sample: 1100 - first * HOP,
            })
        );
    }
    let short = [&clean[..FRAME], &clean[..100], &clean[..FRAME]];
    assert_eq!(
        tracker().track(short.into_iter()),
        Err(PyinError::Frame {
            frame: FrameIndex::new(1),
            error: YinError::FrameLength {
                expected: FRAME,
                got: 100
            }
        })
    );
}

#[test]
fn no_frames_is_an_empty_track_and_too_many_are_refused() {
    let none: [&[f32]; 0] = [];
    assert_eq!(tracker().track(none.into_iter()), Ok(vec![]));
    let frame = vec![0.0f32; FRAME];
    let many = core::iter::repeat_n(frame.as_slice(), MAX_FRAMES + 1);
    assert_eq!(
        tracker().track(many),
        Err(PyinError::TooManyFrames {
            frames: MAX_FRAMES + 1
        })
    );
}

/// A band of 20 Hz to 8 kHz at 16 kHz has `1037` bins and so `2074` states, which over the most
/// frames a track takes is more than the `2^27` back pointers a decode keeps; it is refused
/// before a frame is read. The default band at the same frame count is within the cap.
#[test]
fn a_track_whose_back_pointers_pass_the_cap_is_refused_before_reading() {
    let mut config = PyinConfig::new(rate());
    config.lowest = positive(20.0);
    config.highest = positive(8000.0);
    let mut wide = Pyin::new(config).unwrap();
    let read = core::cell::Cell::new(0usize);
    let frame = vec![0.0f32; wide.frame_len().get()];
    let frames = (0..MAX_FRAMES).map(|_| {
        read.set(read.get() + 1);
        frame.as_slice()
    });
    let error = wide.track(frames).unwrap_err();
    let PyinError::TooLarge { frames, states } = error else {
        panic!("{error:?}");
    };
    assert_eq!(frames, MAX_FRAMES);
    assert!(frames * states > tutti_dsp_analysis::MAX_BACK_POINTERS);
    assert_eq!(read.get(), 0);
    // The default band's states are within it at the same count.
    assert!(2 * tracker().bins * MAX_FRAMES <= tutti_dsp_analysis::MAX_BACK_POINTERS);
}

/// A bad frame ends the track at it: no frame after it is read, however many were asked for.
#[test]
fn a_bad_frame_stops_the_track_without_reading_the_rest() {
    let read = core::cell::Cell::new(0usize);
    let good = vec![0.0f32; FRAME];
    let mut bad = good.clone();
    bad[7] = f32::NAN;
    let frames = (0..1000).map(|i| {
        read.set(read.get() + 1);
        if i == 2 {
            bad.as_slice()
        } else {
            good.as_slice()
        }
    });
    assert_eq!(
        tracker().track(frames),
        Err(PyinError::NonFinite {
            frame: FrameIndex::new(2),
            sample: 7
        })
    );
    assert_eq!(read.get(), 3);
}

#[test]
fn a_config_that_cannot_be_a_tracker_is_refused() {
    let base = PyinConfig::new(rate());
    let with = |edit: &dyn Fn(&mut PyinConfig)| {
        let mut config = base;
        edit(&mut config);
        Pyin::new(config).unwrap_err()
    };
    assert!(matches!(
        with(&|c| c.highest = positive(9000.0)),
        PyinError::Band(YinError::AboveNyquist { .. })
    ));
    assert!(matches!(
        with(&|c| c.lowest = positive(1e-100)),
        PyinError::Band(YinError::Period { .. })
    ));
    // The ends of the ranges are taken.
    for edit in [
        (|c: &mut PyinConfig| c.threshold_mean = ThresholdMean::new(0.02).unwrap()) as fn(&mut _),
        |c| c.threshold_mean = ThresholdMean::new(0.5).unwrap(),
        |c| c.switch = SwitchProbability::new(0.5).unwrap(),
        |c| c.transition_width = PitchTransitionWidth::new(10.0).unwrap(),
        |c| c.transition_width = PitchTransitionWidth::new(1200.0).unwrap(),
    ] {
        let mut config = base;
        edit(&mut config);
        assert!(Pyin::new(config).is_ok());
    }
}

/// The certainty of a voiced frame is the prior's mass on the thresholds that find a dip: threshold
/// `s` finds one exactly when some lag from the shortest to the longest period has `d' < s`, so
/// the mass is the sum of the weights over the thresholds above the minimum of `d'` there, with
/// `d'` from its definition. A sine in noise has a minimum of about 0.33, so the certainty is well
/// under 1, and a prior of mean 0.5 (a Beta(2, 2), the density `s (1 - s)`) puts weight above it.
#[test]
fn a_noisy_frame_is_voiced_with_the_mass_of_the_thresholds_above_its_deepest_dip() {
    let len = 8_000;
    let hiss = noise(len, 11);
    let x: Vec<f32> = (0..len)
        .map(|n| (0.5 * (TAU * n as f64 / 40.0).sin() + 0.45 * hiss[n]) as f32)
        .collect();
    let mut config = PyinConfig::new(rate());
    config.threshold_mean = ThresholdMean::new(0.5).unwrap();
    let mut pyin = Pyin::new(config).unwrap();
    let readings = pyin.track(x.windows(FRAME).step_by(HOP)).unwrap();
    let weights = threshold_weights(0.5);
    // The lags from 16000 / 880 to 16000 / 55.
    let (min_lag, max_lag) = (18, FRAME / 2);
    let mut voiced = 0;
    for (i, frame) in x.windows(FRAME).step_by(HOP).enumerate() {
        let window = FRAME / 2;
        let d = |tau: usize| -> f64 {
            (0..window)
                .map(|j| {
                    let v = f64::from(frame[j]) - f64::from(frame[j + tau]);
                    v * v
                })
                .sum()
        };
        let mut running = 0.0;
        let mut deepest = f64::INFINITY;
        for tau in 1..max_lag {
            running += d(tau);
            if tau >= min_lag {
                deepest = deepest.min(d(tau) * tau as f64 / running);
            }
        }
        let want: f64 = (0..THRESHOLDS)
            .filter(|&k| deepest < (k + 1) as f64 / 100.0)
            .map(|k| weights[k])
            .sum();
        assert!(
            want > 0.5 && want < 0.9,
            "frame {i}: deepest {deepest}, mass {want}"
        );
        if let PitchReading::Voiced { certainty, .. } = readings[i] {
            voiced += 1;
            assert!(
                (certainty.get() - want).abs() < 1e-9,
                "frame {i}: certainty {}, deepest dip {deepest}, mass {want}",
                certainty.get()
            );
        }
    }
    assert!(voiced > 30, "{voiced}");
}

/// A move changes the pitch by at most the transition width, 25 bins at the default 250 cents: a
/// line that rises 20 bins a frame is followed exactly; one that rises 40 cannot be, and the path
/// leaves its bins (it passes through the unvoiced layer, where pitch is free).
#[test]
fn a_rise_within_the_transition_width_is_followed_and_one_beyond_it_is_not() {
    let pyin = tracker();
    let frames = 8;
    let follow = |step: usize| {
        let (path, _) = Pyin::decode(pyin.transition.clone(), pyin.bins, frames, |t, into| {
            into[20 + step * t] = 1.0;
            Ok(1.0)
        })
        .unwrap();
        path
    };
    for (t, &state) in follow(20).iter().enumerate() {
        assert_eq!(usize::from(state), 20 + 20 * t, "frame {t}");
    }
    let too_fast = follow(40);
    let followed = too_fast
        .iter()
        .enumerate()
        .filter(|&(t, &s)| usize::from(s) == 20 + 40 * t)
        .count();
    assert!(followed < frames, "{too_fast:?}");
}

/// A bin no candidate reaches costs `ln(1e-12)`, about -27.6, to cross. Two empty frames between
/// two voiced ones, at bins 100 and 150 (a move of 25 bins each), would cross two such bins; the
/// path takes the unvoiced layer instead, which costs two switches and two spread emissions
/// (about -21), and the frames in between read unvoiced.
#[test]
fn a_path_never_crosses_unreached_bins_when_the_unvoiced_layer_is_cheaper() {
    let pyin = tracker();
    let (path, voiced) = Pyin::decode(pyin.transition.clone(), pyin.bins, 4, |t, into| match t {
        0 => {
            into[100] = 1.0;
            Ok(1.0)
        }
        3 => {
            into[150] = 1.0;
            Ok(1.0)
        }
        _ => Ok(0.0),
    })
    .unwrap();
    assert_eq!(voiced, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(usize::from(path[0]), 100);
    assert!(
        usize::from(path[1]) >= pyin.bins && usize::from(path[2]) >= pyin.bins,
        "{path:?}"
    );
    assert_eq!(usize::from(path[3]), 150);
}

/// The three settings of the decoding are refused out of range, not clamped.
#[test]
fn the_decoding_settings_refuse_what_they_cannot_hold() {
    check_range_contract(&RangeContract {
        new: ThresholdMean::new,
        get: ThresholdMean::get,
        valid: &[0.02, 0.1, 0.5],
        invalid: &[0.0, 0.019, 0.51, 1.0, -0.1, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: SwitchProbability::new,
        get: SwitchProbability::get,
        valid: &[f64::MIN_POSITIVE, 0.01, 0.5],
        invalid: &[0.0, -0.01, 0.51, 1.0, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: PitchTransitionWidth::new,
        get: PitchTransitionWidth::get,
        valid: &[BIN_CENTS, 250.0, 1200.0],
        invalid: &[0.0, 9.99, 1200.01, 1300.0, -10.0, f64::NAN, f64::INFINITY],
    });
    assert_eq!(
        PitchTransitionWidth::new(250.0).unwrap().cents(),
        Cents::new(250.0)
    );
}
