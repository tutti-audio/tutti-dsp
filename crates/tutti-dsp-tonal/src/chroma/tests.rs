use super::*;
use realfft::RealFftPlanner;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

const N: usize = 8192;
const RATE: f64 = 44100.0;

fn hz(frequency: f64) -> PositiveHz {
    PositiveHz::new(frequency).unwrap()
}

fn folder(config: ChromaConfig, bins: usize, width: f64) -> ChromaFolder {
    ChromaFolder::new(config, ColumnCount::<Bin>::new(bins), hz(width)).unwrap()
}

/// The default config with `edit` applied.
fn edited(edit: impl FnOnce(&mut ChromaConfig)) -> ChromaConfig {
    let mut c = ChromaConfig::default();
    edit(&mut c);
    c
}

fn config(harmonics: u8) -> ChromaConfig {
    ChromaConfig {
        harmonics: HarmonicCount::new(harmonics).unwrap(),
        ..ChromaConfig::default()
    }
}

/// The magnitudes of a Hann-windowed sine of `frequency` and unit amplitude, scaled so that a
/// sine peaks at its amplitude (`2 / sum(window)`).
fn sine_magnitudes(frequency: f64) -> Vec<f64> {
    let window: Vec<f64> = (0..N)
        .map(|n| 0.5 - 0.5 * (core::f64::consts::TAU * n as f64 / N as f64).cos())
        .collect();
    let mut x: Vec<f64> = (0..N)
        .map(|n| (core::f64::consts::TAU * frequency * n as f64 / RATE).sin())
        .zip(&window)
        .map(|(s, w)| s * w)
        .collect();
    let mut spectrum = RealFftPlanner::<f64>::new()
        .plan_fft_forward(N)
        .make_output_vec();
    RealFftPlanner::<f64>::new()
        .plan_fft_forward(N)
        .process(&mut x, &mut spectrum)
        .unwrap();
    let gain = 2.0 / window.iter().sum::<f64>();
    spectrum.iter().map(|c| c.norm() * gain).collect()
}

fn bin_width() -> f64 {
    RATE / N as f64
}

fn fold(f: &ChromaFolder, magnitudes: &[f64], tuning: f64) -> [f64; 12] {
    let mut out = [0.0; 12];
    f.fold(
        Spectrum::new(magnitudes),
        Cents::new(tuning),
        SpectrumMut::<f64, PitchClass>::of_classes(&mut out),
    )
    .unwrap();
    out
}

/// A synthetic spectrum with one bin set: the interpolated peak is that bin exactly, because both
/// neighbours are equal.
fn single_peak(bins: usize, bin: usize, magnitude: f64) -> Vec<f64> {
    let mut m = vec![0.0; bins];
    m[bin] = magnitude;
    m
}

/// A sine at 440 Hz puts its energy in class A and the frame's maximum is exactly 1.
#[test]
fn a_440_hz_sine_is_class_a_with_a_maximum_of_one() {
    let f = folder(config(1), N / 2 + 1, bin_width());
    let chroma = fold(&f, &sine_magnitudes(440.0), 0.0);
    assert_eq!(chroma[9], 1.0);
    for (k, v) in chroma.iter().enumerate().filter(|&(k, _)| k != 9) {
        assert!(*v < 1e-3, "class {k} reads {v}");
    }
}

/// A sine 30 cents above 440 Hz reads a tuning of +30 cents, as constructed.
#[test]
fn a_sine_thirty_cents_sharp_reads_that_tuning() {
    let f = folder(config(1), N / 2 + 1, bin_width());
    let mut estimate = TuningEstimate::new();
    let sine = sine_magnitudes(440.0 * 2f64.powf(30.0 / 1200.0));
    f.observe(Spectrum::new(&sine), &mut estimate).unwrap();
    let cents = estimate.cents().get();
    assert!((cents - 30.0).abs() < 1.0, "{cents}");
}

/// A sine in tune reads 0 cents, and a sine 30 cents flat reads -30.
#[test]
fn the_tuning_has_the_sign_of_the_offset() {
    let f = folder(config(1), N / 2 + 1, bin_width());
    for cents in [0.0, -30.0, 45.0] {
        let mut estimate = TuningEstimate::new();
        let sine = sine_magnitudes(440.0 * 2f64.powf(cents / 1200.0));
        f.observe(Spectrum::new(&sine), &mut estimate).unwrap();
        assert!((estimate.cents().get() - cents).abs() < 1.0, "{cents}");
    }
}

/// Folding takes the tuning out: a sine 70 cents above A is nearest A# untuned, A# again when
/// the tuning is -30 (it sits 30 cents under A#), and A when the tuning is +70.
#[test]
fn folding_with_the_tuning_takes_a_sharp_recording_back_to_its_class() {
    let f = folder(config(1), N / 2 + 1, bin_width());
    let sine = sine_magnitudes(440.0 * 2f64.powf(70.0 / 1200.0));
    assert_eq!(fold(&f, &sine, 0.0)[10], 1.0);
    assert_eq!(fold(&f, &sine, -30.0)[10], 1.0);
    assert_eq!(fold(&f, &sine, 70.0)[9], 1.0);
}

/// One peak at 330 Hz with three partials: the class of the peak (E) takes the peak and its
/// octave `f/2` (weight `d`), and A takes `f/3` at `d^2`, so A reads `d^2 / (1 + d)` of E.
#[test]
fn subharmonics_fold_with_the_decay_to_the_order_less_one() {
    let f = folder(config(3), 1024, 10.0);
    let chroma = fold(&f, &single_peak(1024, 33, 0.5), 0.0);
    let d = 0.6;
    assert_eq!(chroma[4], 1.0);
    assert!(
        (chroma[9] - d * d / (1.0 + d)).abs() < 1e-12,
        "{}",
        chroma[9]
    );
    for (k, v) in chroma.iter().enumerate().filter(|&(k, _)| k != 4 && k != 9) {
        assert_eq!(*v, 0.0, "class {k}");
    }
}

/// A subharmonic under the band's lower edge is not a candidate fundamental and does not vote.
#[test]
fn a_subharmonic_below_the_band_does_not_vote() {
    // The band starts above the 110 Hz of f/3.
    let c = ChromaConfig {
        band_min: hz(120.0),
        ..config(3)
    };
    let f = folder(c, 1024, 10.0);
    let chroma = fold(&f, &single_peak(1024, 33, 0.5), 0.0);
    assert_eq!(chroma[9], 0.0);
    assert_eq!(chroma[4], 1.0);
}

/// A peak under the peak floor of the strongest is ignored.
#[test]
fn a_peak_under_the_floor_is_ignored() {
    let f = folder(config(1), 1024, 10.0);
    let mut m = single_peak(1024, 44, 1.0); // A
    m[50] = 0.001; // 500 Hz is class B, 60 dB down
    assert_eq!(fold(&f, &m, 0.0)[11], 0.0);
    m[50] = 0.1; // 20 dB down: counts
    assert!(fold(&f, &m, 0.0)[11] > 0.0);
}

/// A frame below the silence floor is all zero, and so is a frame with a NaN.
#[test]
fn a_silent_frame_reads_zero_never_nan() {
    let f = folder(config(4), 1024, 10.0);
    let floor = ChromaConfig::default().silence.get();
    assert_eq!(
        fold(&f, &single_peak(1024, 44, floor * 0.5), 0.0),
        [0.0; 12]
    );
    assert_eq!(fold(&f, &vec![0.0; 1024], 0.0), [0.0; 12]);
    assert!(fold(&f, &single_peak(1024, 44, floor * 2.0), 0.0)[9] == 1.0);
}

/// A non-finite frame reads zero and resets a tuning estimate, which then starts again.
#[test]
fn a_non_finite_frame_reads_zero_and_resets_the_estimate() {
    let f = folder(config(1), N / 2 + 1, bin_width());
    let sharp = sine_magnitudes(440.0 * 2f64.powf(30.0 / 1200.0));
    let mut estimate = TuningEstimate::new();
    f.observe(Spectrum::new(&sharp), &mut estimate).unwrap();
    assert!(estimate.cents().get() > 20.0);

    for bad in [f64::NAN, f64::INFINITY] {
        let mut m = sharp.clone();
        m[100] = bad;
        assert_eq!(fold(&f, &m, 0.0), [0.0; 12]);
        f.observe(Spectrum::new(&m), &mut estimate).unwrap();
        assert_eq!(estimate, TuningEstimate::new());
        f.observe(Spectrum::new(&sharp), &mut estimate).unwrap();
    }
    // After the reset the estimate carries only the frame since.
    let flat = sine_magnitudes(440.0 * 2f64.powf(-20.0 / 1200.0));
    let mut m = sharp.clone();
    m[7] = f64::NAN;
    f.observe(Spectrum::new(&m), &mut estimate).unwrap();
    f.observe(Spectrum::new(&flat), &mut estimate).unwrap();
    assert!((estimate.cents().get() + 20.0).abs() < 1.0);
}

/// The estimate is energy weighted: a loud peak at +20 and a quiet one at -20 read positive, and
/// by the circular mean of the two phases.
#[test]
fn the_estimate_weights_a_peak_by_its_energy() {
    let f = folder(config(1), 1024, 10.0);
    // Bins are 10 Hz: 440 Hz is exactly in tune, so use two estimates over exact peaks.
    let mut estimate = TuningEstimate::new();
    let loud = single_peak(1024, 44, 1.0);
    f.observe(Spectrum::new(&loud), &mut estimate).unwrap();
    assert!(estimate.cents().get().abs() < 1e-9);
    // 450 Hz is 39.1 cents sharp of A4: a quiet peak there pulls the mean up, by less than itself.
    let off =
        1200.0 * (450.0f64 / 440.0).log2() - 100.0 * (12.0 * (450.0f64 / 440.0).log2()).round();
    let quiet = single_peak(1024, 45, 0.5);
    f.observe(Spectrum::new(&quiet), &mut estimate).unwrap();
    // The mean of phases 0 (weight 1) and `off` (weight 1/4).
    let turn = off / 100.0 * core::f64::consts::TAU;
    let want = (0.25 * turn.sin()).atan2(1.0 + 0.25 * turn.cos()) / core::f64::consts::TAU * 100.0;
    assert!(
        (estimate.cents().get() - want).abs() < 1e-6,
        "{} vs {want}",
        estimate.cents().get()
    );
}

/// A wrong width is a named error, and a bad config is refused by name.
#[test]
fn shapes_and_configs_are_checked() {
    let f = folder(config(1), 1024, 10.0);
    let mut out = [0.0f64; 12];
    let err = f
        .fold(
            Spectrum::new(&[0.0f64; 10]),
            Cents::new(0.0),
            SpectrumMut::<f64, PitchClass>::of_classes(&mut out),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        GridError::Width {
            expected: 1024,
            found: 10,
            ..
        }
    ));

    let bins = ColumnCount::<Bin>::new(1024);
    let new = |c: ChromaConfig, w: f64| ChromaFolder::new(c, bins, hz(w));
    let default = ChromaConfig::default();
    assert!(new(default, 10.0).is_ok());
    assert!(matches!(
        new(default, 3.0),
        Err(ChromaError::AboveNyquist { .. })
    ));
    let band = |min: f64, max: f64| edited(|c| (c.band_min, c.band_max) = (hz(min), hz(max)));
    assert!(matches!(
        new(band(6000.0, 5000.0), 10.0),
        Err(ChromaError::EmptyBand { .. })
    ));
    // Between bins 10 and 11 of a 100 Hz grid: no bin lies in the band.
    assert!(matches!(
        new(band(1010.0, 1090.0), 100.0),
        Err(ChromaError::NarrowBand)
    ));
}

/// The settings refuse what they cannot hold, and none clamps.
#[test]
fn the_settings_refuse_what_they_cannot_hold() {
    check_range_contract(&RangeContract {
        new: PositiveHz::new,
        get: PositiveHz::get,
        valid: &[1e-3, 1.0, 440.0, 1e12],
        invalid: &[0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
    check_range_contract(&RangeContract {
        new: HarmonicCount::new,
        get: HarmonicCount::get,
        valid: &[1, 4, 16],
        invalid: &[0, 17, 255],
    });
    check_range_contract(&RangeContract {
        new: HarmonicDecay::new,
        get: HarmonicDecay::get,
        valid: &[0.01, 0.6, 1.0],
        invalid: &[0.0, 0.009, 1.001, -0.5, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: PeakFloor::new,
        get: PeakFloor::get,
        valid: &[-120.0, -40.0, 0.0],
        invalid: &[-120.5, 0.5, f64::NAN, f64::NEG_INFINITY, f64::INFINITY],
    });
}

/// A class below C wraps: a peak at 62 Hz (B1) folds to class B.
#[test]
fn a_class_below_c_wraps_to_b() {
    let c = ChromaConfig {
        band_min: hz(50.0),
        band_max: hz(1000.0),
        ..config(1)
    };
    let f = folder(c, 1024, 1.0);
    // B1 = 61.735 Hz; bin 62 is the nearest on a 1 Hz grid, 0.4 cents from... within the class.
    assert_eq!(fold(&f, &single_peak(1024, 62, 0.5), 0.0)[11], 1.0);
}

/// A peak on the band's last bin whose interpolated frequency leans past the edge is outside the
/// band and does not vote.
#[test]
fn a_peak_interpolated_past_the_band_edge_is_outside() {
    let c = ChromaConfig {
        band_max: hz(500.0),
        ..config(1)
    };
    let f = folder(c, 1024, 10.0);
    let mut m = single_peak(1024, 50, 1.0);
    m[51] = 0.9; // the vertex is above 500 Hz
    assert_eq!(fold(&f, &m, 0.0), [0.0; 12]);
    m[51] = 0.0;
    m[49] = 0.9; // the vertex is below 500 Hz
    assert!((fold(&f, &m, 0.0)[11] - 1.0).abs() < 1e-12);
}
