use super::*;
use realfft::RealFftPlanner;
use tutti_dsp_fixtures::{dtft_magnitude, noise};
use tutti_dsp_window::CosineWindow;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

const RATE: f64 = 16_000.0;
const FRAME: usize = 4096;

/// 12 to the octave over `bands` bins from `lowest`, on a frame of `FRAME` samples at `RATE`.
fn config(bands: usize, per_octave: usize, lowest: f64) -> CqtConfig {
    let positive = |hz: f64| PositiveHz::new(hz).unwrap();
    CqtConfig::new(
        ColumnCount::new(bands),
        NonZeroUsize::new(per_octave).unwrap(),
        positive(lowest),
        ColumnCount::new(FRAME / 2 + 1),
        positive(RATE / FRAME as f64),
    )
}

/// The half spectrum of an unwindowed frame.
fn spectrum_of(frame: &[f64]) -> Vec<Complex<f64>> {
    let mut planner = RealFftPlanner::<f64>::new();
    let plan = planner.plan_fft_forward(frame.len());
    let mut input = frame.to_vec();
    let mut out = plan.make_output_vec();
    plan.process(&mut input, &mut out).unwrap();
    out
}

fn tone(frequency: f64, amplitude: f64, phase: f64) -> Vec<f64> {
    (0..FRAME)
        .map(|n| amplitude * (core::f64::consts::TAU * frequency * n as f64 / RATE + phase).cos())
        .collect()
}

fn transform(cqt: &Cqt, frame: &[f64]) -> Vec<Complex<f64>> {
    let mut out = vec![Complex::new(0.0, 0.0); cqt.bands().get()];
    cqt.process(
        Spectrum::new(&spectrum_of(frame)),
        SpectrumMut::new(&mut out),
    )
    .unwrap();
    out
}

fn magnitudes(out: &[Complex<f64>]) -> Vec<f64> {
    out.iter().map(|c| c.norm()).collect()
}

fn hann() -> CosineWindow {
    CosineWindow::HANN
}

/// The bin centres are `f_min 2^(k / B)`, `Q = 1 / (2^(1/B) - 1)` and each atom is
/// `ceil(Q rate / f_k)` samples (Brown's definitions).
#[test]
fn the_centres_and_atom_lengths_follow_the_definitions() {
    let cfg = config(48, 12, 200.0);
    let cqt = Cqt::new(cfg, &hann()).unwrap();
    let q = 1.0 / (2f64.powf(1.0 / 12.0) - 1.0);
    assert!((cfg.quality() - q).abs() < 1e-12);
    assert!((q - 16.817).abs() < 1e-3);
    for k in 0..48 {
        let f = 200.0 * 2f64.powf(k as f64 / 12.0);
        assert!((cqt.centre(k).unwrap().get() - f).abs() < 1e-9 * f);
        assert_eq!(
            cqt.atom_length(k).unwrap(),
            (q * RATE / f).ceil() as usize,
            "bin {k}"
        );
    }
    assert_eq!(cqt.centre(48), None);
    assert_eq!(cqt.atom_length(48), None);
}

/// A sine at a bin's centre peaks at that bin, with magnitude `A sum(w) / (2 N_k)`: the
/// window's transform at 0, halved for the real signal's negative frequency. That is
/// `A / 4` for the periodic Hann window, whose mean is exactly a half.
#[test]
fn a_tone_at_a_centre_lands_in_its_bin_at_the_window_gain() {
    let cqt = Cqt::new(config(48, 12, 200.0), &hann()).unwrap();
    for k in [0, 5, 12, 30, 47] {
        for (amplitude, phase) in [(1.0, 0.0), (0.37, 1.1)] {
            let out = transform(&cqt, &tone(cqt.centre(k).unwrap().get(), amplitude, phase));
            let mags = magnitudes(&out);
            let peak = (0..48)
                .max_by(|&i, &j| mags[i].total_cmp(&mags[j]))
                .unwrap();
            assert_eq!(peak, k);
            let want = amplitude / 4.0;
            assert!(
                (mags[k] - want).abs() < 2e-3 * want,
                "bin {k}: {} vs {want}",
                mags[k]
            );
        }
    }
}

/// The atoms' phase is the phase at the frame's centre sample: a cosine at a bin's centre with
/// phase `p` at that sample has argument `p`.
#[test]
fn the_argument_is_the_phase_at_the_frame_centre() {
    let cqt = Cqt::new(config(24, 12, 200.0), &hann()).unwrap();
    let f = cqt.centre(12).unwrap().get();
    for p in [0.0, 0.7, -2.0] {
        // `cos(2 pi f (n - N/2) / rate + p)`, a phase of `p` at n = N / 2.
        let frame: Vec<f64> = (0..FRAME)
            .map(|n| {
                (core::f64::consts::TAU * f * (n as f64 - FRAME as f64 / 2.0) / RATE + p).cos()
            })
            .collect();
        let arg = transform(&cqt, &frame)[12].arg();
        let diff = (arg - p + 3.0 * core::f64::consts::PI).rem_euclid(core::f64::consts::TAU)
            - core::f64::consts::PI;
        assert!(diff.abs() < 5e-3, "phase {p}: {arg}");
    }
}

/// The neighbouring bins read the window's response at the offset: atom `k + 1` against a tone at
/// `f_k` is `A/2` times the sampled window's transform at `2^(-1/B)` of its main lobe (the offset
/// `(f_{k+1} - f_k) N_{k+1} / rate`, which is that for every bin), as an independent DTFT of the
/// window gives it.
#[test]
fn the_neighbours_read_the_windows_response_at_the_offset() {
    let cqt = Cqt::new(config(48, 12, 200.0), &hann()).unwrap();
    let k = 20;
    let out = magnitudes(&transform(
        &cqt,
        &tone(cqt.centre(k).unwrap().get(), 1.0, 0.3),
    ));
    for neighbour in [k + 1, k - 1] {
        let length = cqt.atom_length(neighbour).unwrap();
        let window: Vec<f64> = hann().coefficients(length);
        let delta = cqt.centre(k).unwrap().get() - cqt.centre(neighbour).unwrap().get();
        let w = core::f64::consts::TAU * delta / RATE;
        let want = 0.5 * dtft_magnitude(&window, w) / length as f64;
        assert!(
            (out[neighbour] - want).abs() < 2e-3 * out[k] + 1e-4 * want,
            "bin {neighbour}: {} vs {want}",
            out[neighbour]
        );
    }
}

/// Constant Q: the same tone an octave up reads the same magnitude `B` bins higher.
#[test]
fn an_octave_up_moves_the_tone_by_the_bins_to_the_octave() {
    let cqt = Cqt::new(config(48, 12, 200.0), &hann()).unwrap();
    let low = magnitudes(&transform(
        &cqt,
        &tone(cqt.centre(7).unwrap().get(), 1.0, 0.0),
    ));
    let high = magnitudes(&transform(
        &cqt,
        &tone(cqt.centre(19).unwrap().get(), 1.0, 0.0),
    ));
    for k in 0..30 {
        assert!((low[k] - high[k + 12]).abs() < 2e-3 * low[7], "bin {k}");
    }
}

/// A tone midway between two centres (their geometric mean) splits between those two bins, equally.
#[test]
fn a_tone_between_two_centres_splits_between_them() {
    let cqt = Cqt::new(config(48, 12, 200.0), &hann()).unwrap();
    let mid = (cqt.centre(20).unwrap().get() * cqt.centre(21).unwrap().get()).sqrt();
    let mags = magnitudes(&transform(&cqt, &tone(mid, 1.0, 0.0)));
    let mut order: Vec<usize> = (0..48).collect();
    order.sort_by(|&i, &j| mags[j].total_cmp(&mags[i]));
    let mut two = [order[0], order[1]];
    two.sort_unstable();
    assert_eq!(two, [20, 21]);
    // Equal up to the difference of the two atoms' lengths, which a constant Q keeps in ratio.
    assert!(
        (mags[20] - mags[21]).abs() < 0.1 * mags[20],
        "{} {}",
        mags[20],
        mags[21]
    );
    assert!(mags[20] > 0.2 && mags[19] < 0.5 * mags[20] && mags[22] < 0.5 * mags[20]);
}

/// The transform is linear in the frame.
#[test]
fn the_transform_is_linear() {
    let cqt = Cqt::new(config(36, 12, 200.0), &hann()).unwrap();
    let (x, y) = (noise(FRAME, 1), noise(FRAME, 2));
    let mix: Vec<f64> = x.iter().zip(&y).map(|(a, b)| 2.0 * a - 0.5 * b).collect();
    let (cx, cy, cm) = (
        transform(&cqt, &x),
        transform(&cqt, &y),
        transform(&cqt, &mix),
    );
    for k in 0..36 {
        let want = cx[k] * 2.0 - cy[k] * 0.5;
        assert!((cm[k] - want).norm() < 1e-9, "bin {k}");
    }
}

/// The kernel is sparse: it holds under a third of the dense `bands x bins` matrix, and a
/// tighter threshold keeps more of it.
#[test]
fn the_kernel_is_sparse_and_the_threshold_sets_its_size() {
    let loose = {
        let mut c = config(48, 12, 200.0);
        c.threshold = Normalized::new(1e-2).unwrap();
        Cqt::new(c, &hann()).unwrap()
    };
    let tight = Cqt::new(config(48, 12, 200.0), &hann()).unwrap();
    let dense = 48 * (FRAME / 2 + 1);
    assert!(
        tight.nonzeros() * 3 < dense,
        "{} of {dense}",
        tight.nonzeros()
    );
    assert!(loose.nonzeros() < tight.nonzeros());
}

/// The lowest usable frequency is `Q` spectrum bins: a config at it builds, one under it is
/// refused with the figure.
#[test]
fn the_lowest_usable_bin_is_q_bins_of_the_spectrum() {
    let cfg = config(12, 12, 200.0);
    let usable = cfg.lowest_usable().get();
    assert!((usable - cfg.quality() * RATE / FRAME as f64).abs() < 1e-12);
    // Q = 16.8 at 3.9 Hz a bin.
    assert!((usable - 65.7).abs() < 0.1, "{usable}");
    let at = Cqt::new(config(12, 12, usable * (1.0 + 1e-9)), &hann()).unwrap();
    assert!(at.atom_length(0).unwrap() <= FRAME);
    assert!(at.atom_length(0).unwrap() >= FRAME - 1);
    let err = Cqt::new(config(12, 12, usable * 0.99), &hann()).unwrap_err();
    assert_eq!(
        err,
        CqtError::LowestBinTooLow {
            lowest: Hz::new(usable * 0.99),
            usable: Hz::new(usable)
        }
    );
    // More bins to the octave want a longer frame: 24 to the octave needs twice the lowest bin.
    assert!((config(12, 24, 200.0).lowest_usable().get() / usable - 2.0).abs() < 0.05);
}

/// A silent frame, and a spectrum with a NaN or an infinity, read zero in every bin, and the
/// next frame is the one of a fresh transform.
#[test]
fn a_bad_frame_reads_zero() {
    let cqt = Cqt::new(config(24, 12, 200.0), &hann()).unwrap();
    let zero = Complex::new(0.0, 0.0);
    assert!(
        transform(&cqt, &vec![0.0; FRAME])
            .iter()
            .all(|&c| c == zero)
    );
    let mut spectrum = spectrum_of(&tone(400.0, 1.0, 0.0));
    let clean = spectrum.clone();
    for bad in [f64::NAN, f64::INFINITY] {
        spectrum[100] = Complex::new(bad, 0.0);
        let mut out = vec![Complex::new(1.0, 1.0); 24];
        cqt.process(Spectrum::new(&spectrum), SpectrumMut::new(&mut out))
            .unwrap();
        assert!(out.iter().all(|&c| c == zero));
        spectrum[100] = Complex::new(0.0, bad);
        cqt.process(Spectrum::new(&spectrum), SpectrumMut::new(&mut out))
            .unwrap();
        assert!(out.iter().all(|&c| c == zero));
    }
    let mut out = vec![zero; 24];
    cqt.process(Spectrum::new(&clean), SpectrumMut::new(&mut out))
        .unwrap();
    assert_eq!(out, transform(&cqt, &tone(400.0, 1.0, 0.0)));
    assert!(out.iter().any(|&c| c != zero));
}

#[test]
fn the_f32_spectrum_reads_as_the_f64_one() {
    let cqt = Cqt::new(config(24, 12, 200.0), &hann()).unwrap();
    let wide = spectrum_of(&tone(400.0, 1.0, 0.0));
    let narrow: Vec<Complex<f32>> = wide
        .iter()
        .map(|c| Complex::new(c.re as f32, c.im as f32))
        .collect();
    let mut out = vec![Complex::new(0.0f32, 0.0); 24];
    cqt.process(Spectrum::new(&narrow), SpectrumMut::new(&mut out))
        .unwrap();
    let want = transform(&cqt, &tone(400.0, 1.0, 0.0));
    for (g, w) in out.iter().zip(&want) {
        assert!((f64::from(g.re) - w.re).abs() < 1e-3 && (f64::from(g.im) - w.im).abs() < 1e-3);
    }
}

#[test]
fn a_wrong_config_or_shape_is_refused_by_name() {
    let ok = config(12, 12, 200.0);
    let build = |c: CqtConfig| Cqt::new(c, &hann()).unwrap_err();
    assert_eq!(
        build(CqtConfig {
            bands: ColumnCount::new(0),
            ..ok
        }),
        CqtError::NoBands
    );
    assert_eq!(
        build(CqtConfig {
            bins: ColumnCount::new(1),
            ..ok
        }),
        CqtError::TooFewSpectrumBins(1)
    );
    // The band of bin 63 reaches 200 * 2^(64/12) = 8063 Hz, past Nyquist (8 kHz).
    let err = build(config(80, 12, 200.0));
    assert!(
        matches!(err, CqtError::AboveNyquist { band: 63, .. }),
        "{err:?}"
    );

    let cqt = Cqt::new(ok, &hann()).unwrap();
    let mut out = vec![Complex::new(0.0, 0.0); 12];
    assert_eq!(
        cqt.process(
            Spectrum::new(&vec![Complex::new(0.0, 0.0); 100]),
            SpectrumMut::new(&mut out)
        )
        .unwrap_err(),
        GridError::Width {
            axis: "bin",
            expected: FRAME / 2 + 1,
            found: 100
        }
    );
    let spectrum = vec![Complex::new(0.0, 0.0); FRAME / 2 + 1];
    assert_eq!(
        cqt.process(Spectrum::new(&spectrum), SpectrumMut::new(&mut out[..5]))
            .unwrap_err(),
        GridError::Width {
            axis: "band",
            expected: 12,
            found: 5
        }
    );
}

/// An impulse at the frame's centre reads `w(peak) / N_k` in every bin (the atom's own length
/// is the figure of a bin, so the magnitudes fall as the bins rise): the atoms are centred in
/// the frame. The same impulse at the frame's start is under every atom.
#[test]
fn the_atoms_are_centred_in_the_frame() {
    let cqt = Cqt::new(config(36, 12, 200.0), &hann()).unwrap();
    let at = |n: usize| {
        let mut frame = vec![0.0; FRAME];
        frame[n] = 1.0;
        magnitudes(&transform(&cqt, &frame))
    };
    let centre = at(FRAME / 2);
    let start = at(0);
    for k in 0..36 {
        let want = 1.0 / cqt.atom_length(k).unwrap() as f64;
        assert!(
            (centre[k] - want).abs() < 1e-2 * want,
            "bin {k}: {} vs {want}",
            centre[k]
        );
        assert!(start[k] < 1e-2 * want, "bin {k}: {}", start[k]);
    }
}

/// A window with no symmetry: the ramp `w(t) = t`, whose mean is a half. A sine at a centre still
/// reads `A / 4`, and an impulse `d` samples after the frame's centre reads the window where it
/// sits in the atom, `(1/2 + d / N_k) / N_k` (an atom is the window and not its reverse, which only
/// the conjugate of the atom's spectrum gives).
#[test]
fn an_asymmetric_window_is_read_the_right_way_round() {
    struct Ramp;
    impl Window for Ramp {
        fn at(&self, t: f64) -> f64 {
            t
        }
    }
    let mut cfg = config(24, 12, 200.0);
    cfg.threshold = Normalized::new(1e-3).unwrap();
    let cqt = Cqt::new(cfg, &Ramp).unwrap();
    let f = cqt.centre(12).unwrap().get();
    let p = 0.9;
    let frame: Vec<f64> = (0..FRAME)
        .map(|n| (core::f64::consts::TAU * f * (n as f64 - FRAME as f64 / 2.0) / RATE + p).cos())
        .collect();
    let out = transform(&cqt, &frame)[12];
    assert!((out.norm() - 0.25).abs() < 1e-2, "{}", out.norm());
    assert!((out.arg() - p).abs() < 2e-2, "{}", out.arg());

    let d = 100;
    let mut impulse = vec![0.0; FRAME];
    impulse[FRAME / 2 + d] = 1.0;
    let mags = magnitudes(&transform(&cqt, &impulse));
    for k in (0..24).filter(|&k| cqt.atom_length(k).unwrap() > 4 * d) {
        let length = cqt.atom_length(k).unwrap() as f64;
        let want = (0.5 + d as f64 / length) / length;
        assert!(
            (mags[k] - want).abs() < 3e-2 * want,
            "bin {k}: {} vs {want}",
            mags[k]
        );
    }
}

/// A frequency is above zero and finite; none clamps.
#[test]
fn a_positive_frequency_is_above_zero() {
    check_range_contract(&RangeContract {
        new: PositiveHz::new,
        get: PositiveHz::get,
        valid: &[f64::MIN_POSITIVE, 0.5, 440.0, f64::MAX],
        invalid: &[0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}
