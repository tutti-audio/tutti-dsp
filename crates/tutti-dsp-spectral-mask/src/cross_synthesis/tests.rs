use std::f64::consts::TAU;

use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength, analyze};
use tutti_dsp_window::CosineWindow;
use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{SampleRate, Samples};

use super::*;
use crate::hpss::MaskError;

const WINDOW: usize = 512;
const HOP: usize = 128;
/// The bins of a 512-point frame.
const BINS: usize = WINDOW / 2 + 1;

fn stft_geometry() -> StftGeometry {
    StftGeometry::new(
        SampleRate::new(48_000.0).unwrap(),
        WindowLength::new(Samples::new(WINDOW)).unwrap(),
        HopSize::new(Samples::new(HOP)).unwrap(),
    )
    .with_window(CosineWindow::HANN)
}

fn geometry() -> ColaGeometry {
    ColaGeometry::try_from(stft_geometry()).unwrap()
}

fn synthesizer(lifter: usize) -> CrossSynthesizer<f64> {
    CrossSynthesizer::new(geometry(), Lifter::new(lifter).unwrap()).unwrap()
}

fn transfer(lifter: usize) -> EnvelopeTransfer<f64> {
    EnvelopeTransfer::new(ColumnCount::<Bin>::new(BINS), Lifter::new(lifter).unwrap()).unwrap()
}

/// `exp` of a sum of cosines over the bins of a 512-point frame: each `(line, amplitude)` is a
/// quefrency of the log magnitude, and `level` its mean. The real cepstrum of such a frame has
/// exactly those lines (`amplitude / 2` at `+-line`, `level` at 0).
fn spectrum_of_lines(level: f64, lines: &[(usize, f64)]) -> Vec<f64> {
    (0..BINS)
        .map(|k| {
            let log: f64 = lines
                .iter()
                .map(|&(n, a)| a * (TAU * (n * k) as f64 / WINDOW as f64).cos())
                .sum();
            (level + log).exp()
        })
        .collect()
}

fn assert_close(got: &[f64], want: &[f64], relative: f64) {
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= relative * w.abs(),
            "bin {k}: {g} against {w}"
        );
    }
}

fn gains_of(t: &mut EnvelopeTransfer<f64>, carrier: &[f64], modulator: &[f64]) -> Vec<f64> {
    let mut gains = vec![f64::NAN; BINS];
    t.gains(
        Spectrum::new(carrier),
        Spectrum::new(modulator),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    gains
}

/// A magnitude whose log is a few lines under the cutoff is its own envelope: the envelope of
/// `exp(level + a cos(2 pi n k / N) ...)` is itself, so it is checked against the closed form.
#[test]
fn the_envelope_of_a_low_quefrency_log_spectrum_is_itself() {
    let low = [(2, -0.3), (5, 1.0)];
    let magnitudes = spectrum_of_lines(1.0, &low);
    let mut envelope = vec![0.0; BINS];
    transfer(8)
        .envelope(Spectrum::new(&magnitudes), SpectrumMut::new(&mut envelope))
        .unwrap();
    assert_close(&envelope, &magnitudes, 1e-9);
}

/// The fine structure above the cutoff is removed: a line at quefrency 40 over a 8-sample lifter
/// leaves the envelope of the low lines.
#[test]
fn the_envelope_drops_the_log_lines_above_the_cutoff() {
    let low = [(3, 1.5), (7, 0.8)];
    let envelope_want = spectrum_of_lines(0.4, &low);
    let fine = spectrum_of_lines(0.4, &[(3, 1.5), (7, 0.8), (40, 0.9)]);
    let mut envelope = vec![0.0; BINS];
    transfer(8)
        .envelope(Spectrum::new(&fine), SpectrumMut::new(&mut envelope))
        .unwrap();
    assert_close(&envelope, &envelope_want, 1e-9);
}

/// The energy of a frame from its one-sided magnitudes.
fn energy(magnitudes: &[f64]) -> f64 {
    let inner: f64 = magnitudes[1..BINS - 1].iter().map(|x| x * x).sum();
    magnitudes[0].powi(2) + 2.0 * inner + magnitudes[BINS - 1].powi(2)
}

/// `frame` under the one factor that leaves it no more energy than `modulator`.
fn limited(frame: &[f64], modulator: &[f64]) -> Vec<f64> {
    let factor = (energy(modulator) / energy(frame)).sqrt().min(1.0);
    frame.iter().map(|x| factor * x).collect()
}

/// The output of a bin is the modulator's envelope times the carrier's fine structure:
/// `C E_m / E_c = E_m F` for a carrier `E_c F`, from the closed forms, under the frame's limit.
#[test]
fn a_carrier_takes_the_modulators_envelope_and_keeps_its_fine_structure() {
    let envelope_c = [(5, 1.0), (2, -0.3)];
    let envelope_m = [(3, 1.5), (7, 0.8)];
    let fine = (40, 0.9);
    let carrier = spectrum_of_lines(1.0, &[envelope_c[0], envelope_c[1], fine]);
    let modulator = spectrum_of_lines(0.4, &envelope_m);
    let gains = gains_of(&mut transfer(8), &carrier, &modulator);
    let out: Vec<f64> = carrier.iter().zip(&gains).map(|(c, g)| c * g).collect();
    let want = spectrum_of_lines(0.4, &[envelope_m[0], envelope_m[1], fine]);
    assert_close(&out, &limited(&want, &modulator), 1e-9);
}

/// A flat modulator flattens the carrier: the output is the level times the fine structure, whose
/// own envelope is flat.
#[test]
fn a_flat_modulator_leaves_the_carriers_envelope_flat() {
    let carrier = spectrum_of_lines(1.0, &[(5, 1.0), (2, -0.3), (40, 0.9)]);
    let flat = vec![3.0; BINS];
    let gains = gains_of(&mut transfer(8), &carrier, &flat);
    let out: Vec<f64> = carrier.iter().zip(&gains).map(|(c, g)| c * g).collect();
    let want = spectrum_of_lines(3f64.ln(), &[(40, 0.9)]);
    assert_close(&out, &limited(&want, &flat), 1e-9);
    // The output's own envelope is the level, under the factor the frame took.
    let mut envelope = vec![0.0; BINS];
    transfer(8)
        .envelope(Spectrum::new(&out), SpectrumMut::new(&mut envelope))
        .unwrap();
    let factor = out[0] / want[0];
    assert!(
        factor < 1.0,
        "the fine structure puts the frame over the limit"
    );
    assert_close(&envelope, &vec![3.0 * factor; BINS], 1e-9);
}

/// A frame that is its own modulator has gain 1 in every bin, whatever its shape.
#[test]
fn a_modulator_equal_to_the_carrier_has_gain_one() {
    let frame: Vec<f64> = noise(BINS, 4).iter().map(|x| x.abs() + 0.01).collect();
    assert_eq!(gains_of(&mut transfer(20), &frame, &frame), vec![1.0; BINS]);
}

#[test]
fn a_silent_frame_gives_zero_gains() {
    let loud = spectrum_of_lines(0.0, &[(3, 1.0)]);
    let silent = vec![0.0; BINS];
    let mut t = transfer(8);
    assert_eq!(gains_of(&mut t, &loud, &silent), vec![0.0; BINS]);
    assert_eq!(gains_of(&mut t, &silent, &loud), vec![0.0; BINS]);
    let mut envelope = vec![1.0; BINS];
    t.envelope(Spectrum::new(&silent), SpectrumMut::new(&mut envelope))
        .unwrap();
    assert_eq!(envelope, vec![0.0; BINS]);
}

#[test]
fn a_bad_frame_is_refused_and_nothing_is_written() {
    let good = vec![1.0; BINS];
    let mut gains = vec![7.0; BINS];
    let mut t = transfer(8);
    let mut bad = good.clone();
    bad[9] = -1.0;
    assert_eq!(
        t.gains(
            Spectrum::new(&good),
            Spectrum::new(&bad),
            SpectrumMut::new(&mut gains)
        ),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 9 })
    );
    bad[9] = f64::NAN;
    assert!(
        t.gains(
            Spectrum::new(&bad),
            Spectrum::new(&good),
            SpectrumMut::new(&mut gains)
        )
        .is_err()
    );
    let short = vec![1.0; BINS - 1];
    assert!(matches!(
        t.gains(
            Spectrum::new(&good),
            Spectrum::new(&short),
            SpectrumMut::new(&mut gains)
        ),
        Err(MaskError::Shape(_))
    ));
    assert_eq!(gains, vec![7.0; BINS]);
}

#[test]
fn the_cutoff_and_the_size_are_checked() {
    assert_eq!(Lifter::new(0), None);
    let bins = |n| ColumnCount::<Bin>::new(n);
    assert!(EnvelopeTransfer::<f64>::new(bins(BINS), Lifter::new(255).unwrap()).is_ok());
    assert_eq!(
        EnvelopeTransfer::<f64>::new(bins(BINS), Lifter::new(256).unwrap()).unwrap_err(),
        CrossSynthesisError::Lifter {
            lifter: 256,
            size: 512
        }
    );
    assert_eq!(
        EnvelopeTransfer::<f64>::new(bins(2), Lifter::new(1).unwrap()).unwrap_err(),
        CrossSynthesisError::Size { bins: 2 }
    );
    let odd = ColaGeometry::try_from(StftGeometry::new(
        SampleRate::new(48_000.0).unwrap(),
        WindowLength::new(Samples::new(511)).unwrap(),
        HopSize::new(Samples::new(1)).unwrap(),
    ))
    .unwrap();
    assert_eq!(
        CrossSynthesizer::<f64>::new(odd, Lifter::new(8).unwrap()).unwrap_err(),
        CrossSynthesisError::OddWindow { length: 511 }
    );
}

/// Runs `carrier` and `modulator` through `synth` in blocks of `block` frames; the output's
/// channel 0.
fn run(
    synth: &mut CrossSynthesizer<f64>,
    carrier: &[f64],
    modulator: &[f64],
    block: usize,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(carrier.len());
    let mut at = 0;
    while at < carrier.len() {
        let n = block.min(carrier.len() - at);
        let mut input = carrier[at..at + n].to_vec();
        input.extend_from_slice(&modulator[at..at + n]);
        let mut out = vec![f64::NAN; 2 * n];
        let counts = synth
            .process(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
        assert_eq!((counts.consumed.get(), counts.produced.get()), (n, n));
        assert!(out[n..].iter().all(|&x| x == 0.0), "channel 1 is silence");
        output.extend_from_slice(&out[..n]);
        at += n;
    }
    output
}

fn delayed(input: &[f64], by: usize) -> Vec<f64> {
    let mut out = vec![0.0; by];
    out.extend_from_slice(input);
    out.truncate(input.len());
    out
}

/// A modulator that is the carrier returns the carrier, `latency` late, to the STFT's
/// reconstruction error.
#[test]
fn a_modulator_equal_to_the_carrier_returns_the_carrier() {
    let input = noise(8_192, 11);
    let mut synth = synthesizer(30);
    assert_eq!(synth.latency().get().get(), WINDOW);
    let out = run(&mut synth, &input, &input, 700);
    for (n, (g, w)) in out.iter().zip(delayed(&input, WINDOW)).enumerate() {
        assert!((g - w).abs() <= 1e-9, "frame {n}: {g} against {w}");
    }
}

/// The mean power of each of the bands of bins `from + width * i`, in dB, over the frames of
/// `signal`.
fn band_levels(signal: &[f64], from: usize, width: usize, bands: usize) -> Vec<f64> {
    let frames = analyze(stft_geometry(), signal);
    let mut power = vec![0.0; bands];
    for row in frames.rows() {
        for (band, p) in power.iter_mut().enumerate() {
            for c in &row.as_slice()[from + band * width..from + (band + 1) * width] {
                *p += c.re * c.re + c.im * c.im;
            }
        }
    }
    power.iter().map(|p| 10.0 * p.log10()).collect()
}

/// `x[n] = e[n] + a1 x[n-1] + a2 x[n-2]`.
fn two_pole(input: &[f64], radius: f64, angle: f64) -> Vec<f64> {
    let (a1, a2) = (2.0 * radius * angle.cos(), -radius * radius);
    let (mut y1, mut y2) = (0.0, 0.0);
    input
        .iter()
        .map(|&e| {
            let y = e + a1 * y1 + a2 * y2;
            (y2, y1) = (y1, y);
            y
        })
        .collect()
}

/// `1 / |1 - a1 e^{-jw} - a2 e^{-2jw}|^2` of the two-pole filter, the power response.
fn two_pole_power(radius: f64, angle: f64, w: f64) -> f64 {
    let (a1, a2) = (2.0 * radius * angle.cos(), -radius * radius);
    let re = 1.0 - a1 * w.cos() - a2 * (2.0 * w).cos();
    let im = a1 * w.sin() + a2 * (2.0 * w).sin();
    1.0 / (re * re + im * im)
}

/// The levels with their mean taken off.
fn centred(levels: &[f64]) -> Vec<f64> {
    let mean = levels.iter().sum::<f64>() / levels.len() as f64;
    levels.iter().map(|l| l - mean).collect()
}

/// A carrier of white noise takes the modulator's spectral envelope: over seven bands of 32 bins
/// the output's mean power, level removed, is within 0.5 dB of the closed-form power response of the
/// two-pole filter the modulator is noise through (a 21 dB range across the bands).
#[test]
fn white_noise_takes_the_modulators_spectral_envelope() {
    let (radius, angle) = (0.9, 0.2 * std::f64::consts::PI);
    let len = 96_000;
    let carrier = noise(len, 101);
    let modulator = two_pole(&noise(len, 102), radius, angle);
    let out = run(&mut synthesizer(24), &carrier, &modulator, 1_000);
    let (from, width, bands) = (4, 32, 7);
    let skip = 4 * WINDOW;
    let got = centred(&band_levels(&out[skip..], from, width, bands));
    let want: Vec<f64> = (0..bands)
        .map(|b| {
            let mean = (from + b * width..from + (b + 1) * width)
                .map(|k| two_pole_power(radius, angle, TAU * k as f64 / WINDOW as f64))
                .sum::<f64>()
                / width as f64;
            10.0 * mean.log10()
        })
        .collect();
    let want = centred(&want);
    let range = want.iter().cloned().fold(f64::MIN, f64::max)
        - want.iter().cloned().fold(f64::MAX, f64::min);
    assert!(range > 15.0, "the target spans {range} dB");
    for (b, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 0.5, "band {b}: {g} dB against {w} dB");
    }
    // The carrier's own bands are flat, so the shape is the modulator's and not the carrier's.
    let carrier_levels = centred(&band_levels(&carrier[skip..], from, width, bands));
    assert!(carrier_levels.iter().all(|l| l.abs() < 0.5));
}

/// A white-noise modulator flattens a carrier that is far from flat: the carrier's bands span
/// over 20 dB and the output's are within 0.5 dB of each other.
#[test]
fn a_white_modulator_leaves_a_coloured_carrier_flat() {
    let (radius, angle) = (0.9, 0.2 * std::f64::consts::PI);
    let len = 96_000;
    let carrier = two_pole(&noise(len, 111), radius, angle);
    let modulator = noise(len, 112);
    let out = run(&mut synthesizer(24), &carrier, &modulator, 1_000);
    let (from, width, bands, skip) = (4, 32, 7, 4 * WINDOW);
    let range = |levels: &[f64]| {
        levels.iter().cloned().fold(f64::MIN, f64::max)
            - levels.iter().cloned().fold(f64::MAX, f64::min)
    };
    assert!(range(&band_levels(&carrier[skip..], from, width, bands)) > 15.0);
    let flat = range(&band_levels(&out[skip..], from, width, bands));
    assert!(flat < 0.5, "the output's bands span {flat} dB");
}

/// A block split gives the same bits.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let carrier = noise(6_000, 21);
    let modulator = two_pole(&noise(6_000, 22), 0.9, 1.0);
    let whole = run(&mut synthesizer(20), &carrier, &modulator, carrier.len());
    for block in [1, 77, 128, 1_000] {
        assert_eq!(
            run(&mut synthesizer(20), &carrier, &modulator, block),
            whole,
            "block {block}"
        );
    }
}

/// A non-finite sample in either channel reaches no later than the frames whose windows hold it:
/// the stream after them is a fresh one's.
fn nothing_latches(poison_carrier: bool) {
    let nan_at = 4_096;
    let len = 8_192;
    let mut carrier: Vec<f64> = noise(len, 41).iter().map(|x| x * 20.0).collect();
    let mut modulator = two_pole(&noise(len, 42), 0.9, 0.8);
    // Silence from the sample on until the tail, so a clean stream has none of the earlier signal.
    let resume = nan_at + WINDOW;
    for x in carrier[nan_at..resume]
        .iter_mut()
        .chain(&mut modulator[nan_at..resume])
    {
        *x = 0.0;
    }
    let quiet = (carrier.clone(), modulator.clone());
    if poison_carrier {
        carrier[nan_at] = f64::NAN;
    } else {
        modulator[nan_at] = f64::NAN;
    }
    let out = run(&mut synthesizer(24), &carrier, &modulator, 500);
    if poison_carrier {
        assert!(out.iter().any(|x| x.is_nan()), "the sample is passed on");
    } else {
        // A modulator that is not finite leaves the carrier, which is.
        assert!(out.iter().all(|x| x.is_finite()));
    }
    let want = run(&mut synthesizer(24), &quiet.0, &quiet.1, 500);
    let from = nan_at + 2 * WINDOW;
    assert_eq!(out[from..], want[from..]);
}

#[test]
fn a_non_finite_carrier_sample_latches_nothing() {
    nothing_latches(true);
}

#[test]
fn a_non_finite_modulator_sample_latches_nothing() {
    nothing_latches(false);
}

fn run_to_the_end(synth: &mut CrossSynthesizer<f64>, input: &[f64]) -> (Vec<f64>, usize) {
    let mut out = run(synth, input, input, 700);
    let finish_len = synth.finish_len().get();
    let mut block = vec![0.0; 2 * finish_len];
    let written = synth
        .finish(PlanesMut::new(&mut block, ChannelCount::STEREO).unwrap())
        .unwrap()
        .get();
    assert_eq!(written, finish_len);
    out.extend_from_slice(&block[..finish_len]);
    (out, finish_len)
}

#[test]
fn a_finish_gives_the_delayed_input_through_the_last_sample() {
    for len in [300, 2_000, 4_321] {
        let input = noise(len, 21);
        let (out, finish_len) = run_to_the_end(&mut synthesizer(20), &input);
        assert_eq!(finish_len, WINDOW + HOP - len % HOP);
        let mut want = vec![0.0; WINDOW];
        want.extend_from_slice(&input);
        want.resize(out.len(), 0.0);
        for (n, (g, w)) in out.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-9, "len {len}, frame {n}");
        }
    }
}

#[test]
fn a_block_of_the_wrong_width_is_refused() {
    let mut synth = synthesizer(20);
    let mono = [0.0; 64];
    let mut out = [0.0; 128];
    assert!(matches!(
        synth.process(
            Planes::mono(&mono),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap()
        ),
        Err(BlockMismatch::Input { .. })
    ));
    let input = [0.0; 128];
    assert!(matches!(
        synth.process(
            Planes::new(&input, ChannelCount::STEREO).unwrap(),
            PlanesMut::mono(&mut out[..64])
        ),
        Err(BlockMismatch::Output { .. })
    ));
}

#[test]
fn a_restart_is_a_fresh_synthesizer() {
    let carrier = noise(3_000, 5);
    let modulator = two_pole(&noise(3_000, 6), 0.9, 1.0);
    let mut used = synthesizer(20);
    let _ = run(&mut used, &noise(2_000, 7), &noise(2_000, 8), 500);
    used.restart();
    assert_eq!(
        run(&mut used, &carrier, &modulator, 500),
        run(&mut synthesizer(20), &carrier, &modulator, 500)
    );
}

/// The cutoff is the last quefrency kept: a line at the cutoff stays and the line after it goes,
/// on either side of the even cepstrum.
#[test]
fn the_cutoff_quefrency_is_kept_and_the_next_is_dropped() {
    let kept = [(3, 0.5), (8, 0.7)];
    let full = spectrum_of_lines(0.2, &[(3, 0.5), (8, 0.7), (9, 0.6)]);
    let mut envelope = vec![0.0; BINS];
    transfer(8)
        .envelope(Spectrum::new(&full), SpectrumMut::new(&mut envelope))
        .unwrap();
    assert_close(&envelope, &spectrum_of_lines(0.2, &kept), 1e-9);
}

/// A gain that overflows the float is not applied: the frame passes as it is, and the output is
/// finite.
#[test]
fn a_gain_that_overflows_leaves_the_carrier_as_it_is() {
    let len = 4_096;
    let carrier: Vec<f32> = noise(len, 71).iter().map(|&x| x as f32 * 1e-10).collect();
    let modulator: Vec<f32> = noise(len, 72).iter().map(|&x| x as f32 * 1e30).collect();
    let mut synth = CrossSynthesizer::<f32>::new(geometry(), Lifter::new(30).unwrap()).unwrap();
    let mut input = carrier.clone();
    input.extend_from_slice(&modulator);
    let mut out = vec![0.0f32; 2 * len];
    synth
        .process(
            Planes::new(&input, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    for n in 2 * WINDOW..len {
        let want = carrier[n - WINDOW];
        assert!(
            (out[n] - want).abs() <= 1e-5 * 1e-10,
            "frame {n}: {} against {want}",
            out[n]
        );
    }
}

/// The envelope does not depend on the level in the float: a frame at `1e-30` or `1e30` in `f32`
/// has its envelope at that level, not read as silence.
#[test]
fn the_envelope_follows_the_level_at_any_float_scale() {
    let shape = spectrum_of_lines(0.0, &[(3, 1.0)]);
    for scale in [1e-30f64, 1e30] {
        let frame: Vec<f32> = shape.iter().map(|&x| (x * scale) as f32).collect();
        let mut t =
            EnvelopeTransfer::<f32>::new(ColumnCount::<Bin>::new(BINS), Lifter::new(8).unwrap())
                .unwrap();
        let mut envelope = vec![0.0f32; BINS];
        t.envelope(Spectrum::new(&frame), SpectrumMut::new(&mut envelope))
            .unwrap();
        for (k, (&e, &w)) in envelope.iter().zip(&frame).enumerate() {
            assert!(
                ((e - w) / w).abs() < 1e-4,
                "scale {scale}, bin {k}: {e} against {w}"
            );
        }
    }
}

/// A frame with a sample that is not finite in either channel is counted, once for each frame whose
/// window holds it (`WINDOW / HOP`); a clean stream counts none and a reset keeps the count.
#[test]
fn a_refused_frame_is_counted_once_for_each_window_that_holds_it() {
    let len = 8_192;
    let nan_at = 4_096;
    let clean = noise(len, 3);
    let mut synth = synthesizer(24);
    run(&mut synth, &clean, &clean, 500);
    assert_eq!(synth.passed(), 0);

    let mut poisoned = clean.clone();
    poisoned[nan_at] = f64::NAN;
    run(&mut synth, &clean, &poisoned, 500);
    assert_eq!(synth.passed(), (WINDOW / HOP) as u64);
    synth.reset();
    run(&mut synth, &poisoned, &clean, 500);
    assert_eq!(synth.passed(), 2 * (WINDOW / HOP) as u64);
}

/// A cutoff is at least 1; none clamps.
#[test]
fn a_lifter_is_at_least_one() {
    check_range_contract(&RangeContract {
        new: Lifter::new,
        get: Lifter::get,
        valid: &[1, 2, 40, usize::MAX],
        invalid: &[0],
    });
}

/// The output is exactly silent after the tail, past the frame the last input frame comes out at,
/// and some place sounds past a tail a hop shorter, under gains that differ from bin to bin.
#[test]
fn the_tail_covers_the_ring_out_and_a_hop_less_does_not() {
    let carrier = noise(8 * WINDOW, 7);
    let modulator = two_pole(&noise(8 * WINDOW, 8), 0.99, 1.0);
    let mut longest = 0;
    for offset in 0..HOP {
        let mut synth = synthesizer(30);
        let tail = synth
            .tail(tutti_units::Db::new(-60.0))
            .samples()
            .unwrap()
            .get();
        assert_eq!(tail, WINDOW - 1);
        let last = 2_048 + offset;
        let mut input = vec![0.0; 8 * WINDOW];
        input[..=last].copy_from_slice(&carrier[..=last]);
        input[last] = 4.0;
        let end = last + synth.latency().get().get();
        let out = run(&mut synth, &input, &modulator, 700);
        assert!(
            out[end + tail + 1..].iter().all(|&v| v == 0.0),
            "the output sounds past the tail at offset {offset}"
        );
        let sounding = out[end + 1..=end + tail]
            .iter()
            .rposition(|v| v.abs() > 1e-9);
        longest = longest.max(sounding.map_or(0, |at| at + 1));
    }
    assert!(
        longest > WINDOW - 1 - HOP,
        "the longest ring-out is {longest}"
    );
}

/// A lifter changed on a transfer gives the gains of one built with it; a cutoff that reaches half
/// the size is refused and the one in force stays.
#[test]
fn a_new_lifter_applies_and_a_long_one_is_refused() {
    let carrier: Vec<f64> = noise(BINS, 4).iter().map(|x| x.abs() + 0.01).collect();
    let modulator: Vec<f64> = noise(BINS, 5).iter().map(|x| x.abs() + 0.01).collect();
    let mut changed = transfer(8);
    let before = gains_of(&mut changed, &carrier, &modulator);
    changed.set_lifter(Lifter::new(40).unwrap()).unwrap();
    let after = gains_of(&mut changed, &carrier, &modulator);
    assert_ne!(after, before);
    assert_eq!(after, gains_of(&mut transfer(40), &carrier, &modulator));
    assert_eq!(
        changed.set_lifter(Lifter::new(WINDOW / 2).unwrap()),
        Err(CrossSynthesisError::Lifter {
            lifter: WINDOW / 2,
            size: WINDOW,
        })
    );
    assert_eq!(changed.lifter(), Lifter::new(40).unwrap());
    assert_eq!(gains_of(&mut changed, &carrier, &modulator), after);
}

/// A synthesizer whose lifter is changed while it runs is, from a window on, one built with it.
#[test]
fn a_lifter_changed_while_the_stream_runs_applies_from_the_next_frames() {
    let (carrier, modulator) = (noise(8_192, 11), noise(8_192, 12));
    let mut running = synthesizer(8);
    run(&mut running, &carrier[..4_096], &modulator[..4_096], 700);
    running.set_lifter(Lifter::new(40).unwrap()).unwrap();
    let second = run(&mut running, &carrier[4_096..], &modulator[4_096..], 700);
    let want = run(&mut synthesizer(40), &carrier, &modulator, 700);
    let kept = run(&mut synthesizer(8), &carrier, &modulator, 700);
    assert_eq!(second[2 * WINDOW..], want[4_096 + 2 * WINDOW..]);
    assert_ne!(second[2 * WINDOW..], kept[4_096 + 2 * WINDOW..]);
}

/// A `Param<Lifter>` carries the cutoff as a step, the cutoff less one.
#[cfg(feature = "param")]
#[test]
fn a_lifter_is_a_param_value() {
    use tutti_param::{Param, ParamValue, Stepped};

    let lifter = |n| Lifter::new(n).unwrap();
    let control = Param::new(lifter(1));
    let reader = control.clone();
    control.store(lifter(40));
    assert_eq!(reader.load(), lifter(40));
    assert_eq!(lifter(40).to_cell(), 39.0);
    assert_eq!(Lifter::checked_from_cell(0.0), Some(lifter(1)));
    assert_eq!(Lifter::checked_from_cell(2.5), None);
    assert_eq!(Lifter::checked_from_cell(-1.0), None);
    assert_eq!(Lifter::checked_from_cell(f64::NAN), None);
    assert_eq!(<Lifter as Stepped>::COUNT, 1 << 20);
    assert_eq!(Lifter::from_cell(1e12), lifter(1 << 20));
    assert_eq!(lifter((1 << 20) + 5).to_step(), (1 << 20) - 1);
}

/// The magnitudes of a Hann-windowed frame.
fn frame_magnitudes(signal: &[f64]) -> Vec<f64> {
    (0..BINS)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &x) in signal.iter().enumerate() {
                let w = 0.5 - 0.5 * (TAU * n as f64 / WINDOW as f64).cos();
                let phase = TAU * ((k * n) % WINDOW) as f64 / WINDOW as f64;
                re += w * x * phase.cos();
                im -= w * x * phase.sin();
            }
            re.hypot(im)
        })
        .collect()
}

/// Every carrier against every modulator, in `F`: the carrier's frame times the gains has no
/// more energy than the modulator's, and the gains are `E_m / E_c` under one factor.
fn assert_no_frame_passes_the_modulator<F: tutti_dsp_stft::FftFloat>() {
    let sine = |f: f64| -> Vec<f64> {
        (0..WINDOW)
            .map(|n| (TAU * f * n as f64 / 48_000.0).sin())
            .collect()
    };
    let saw = (0..WINDOW).map(|n| 2.0 * (220.0 * n as f64 / 48_000.0).fract() - 1.0);
    let square = sine(440.0).into_iter().map(f64::signum);
    let pulses: Vec<f64> = (0..WINDOW)
        .map(|n| if n % 100 == 0 { 1.0 } else { 0.0 })
        .collect();
    let carriers = [
        ("sine 440", sine(440.0)),
        ("sine 15k", sine(15_000.0)),
        ("saw", saw.collect()),
        ("square", square.collect()),
        ("white", noise(WINDOW, 9)),
    ];
    let vowel = two_pole(&two_pole(&pulses, 0.97, TAU * 700.0 / 48_000.0), 0.97, 0.16);
    let modulators = [("noise", noise(WINDOW, 3)), ("vowel", vowel)];
    let as_float = |x: &[f64]| x.iter().map(|&x| F::from_design(x)).collect::<Vec<F>>();
    let mut t =
        EnvelopeTransfer::<F>::new(ColumnCount::new(BINS), Lifter::new(30).unwrap()).unwrap();
    let mut limited_frames = 0;
    for (carrier_name, carrier) in &carriers {
        for (modulator_name, modulator) in &modulators {
            let carrier = as_float(&frame_magnitudes(carrier));
            let modulator = as_float(&frame_magnitudes(modulator));
            let mut gains = vec![F::ZERO; BINS];
            let mut ec = vec![F::ZERO; BINS];
            let mut em = vec![F::ZERO; BINS];
            t.gains(
                Spectrum::new(&carrier),
                Spectrum::new(&modulator),
                SpectrumMut::new(&mut gains),
            )
            .unwrap();
            t.envelope(Spectrum::new(&carrier), SpectrumMut::new(&mut ec))
                .unwrap();
            t.envelope(Spectrum::new(&modulator), SpectrumMut::new(&mut em))
                .unwrap();
            let wide = |x: &[F]| x.iter().map(|&x| x.into()).collect::<Vec<f64>>();
            let (carrier, modulator, gains) = (wide(&carrier), wide(&modulator), wide(&gains));
            let (ec, em) = (wide(&ec), wide(&em));
            let times = |g: &[f64]| {
                carrier
                    .iter()
                    .zip(g)
                    .map(|(c, g)| c * g)
                    .collect::<Vec<_>>()
            };
            let out = times(&gains);
            let name = format!("{carrier_name} under {modulator_name}");
            let ratio = energy(&out) / energy(&modulator);
            assert!(ratio <= 1.0 + 1e-4, "{name}: {ratio} times the energy");
            let unlimited: Vec<f64> = em.iter().zip(&ec).map(|(m, c)| m / c).collect();
            let want = limited(&times(&unlimited), &modulator);
            limited_frames += usize::from(energy(&times(&unlimited)) > energy(&modulator));
            // The loudest bin sets the scale: a bin far under it is rounding in `f32`.
            let scale = want.iter().fold(0.0f64, |a, &b| a.max(b));
            for (k, (got, want)) in out.iter().zip(&want).enumerate() {
                assert!(
                    (got - want).abs() <= 2e-3 * want + 1e-6 * scale,
                    "{name}, bin {k}: {got} against {want}"
                );
            }
        }
    }
    assert!(
        limited_frames >= 6,
        "{limited_frames} frames over the limit"
    );
}

#[test]
fn no_frame_has_more_energy_than_the_modulators() {
    assert_no_frame_passes_the_modulator::<f32>();
    assert_no_frame_passes_the_modulator::<f64>();
}
