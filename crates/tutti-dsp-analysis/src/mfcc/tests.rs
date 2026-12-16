use super::*;
use crate::{MelConfig, MelNorm};
use tutti_dsp_fixtures::noise;
use tutti_spectrum::Band;
use tutti_units::Hz;

const BINS: usize = 513;
const BANDS: usize = 26;

fn bank(norm: MelNorm) -> MelFilterbank {
    let mut c = MelConfig::new(
        ColumnCount::<tutti_spectrum::Band>::new(BANDS),
        ColumnCount::<Bin>::new(BINS),
        Hz::new(15.625),
    );
    (c.low, c.high, c.norm) = (Hz::new(100.0), Hz::new(7000.0), norm);
    MelFilterbank::try_from(c).unwrap()
}

fn mfcc(norm: MelNorm, coefficients: usize) -> Mfcc {
    Mfcc::new(bank(norm), ColumnCount::new(coefficients)).unwrap()
}

fn spectrum(seed: u64) -> Vec<f64> {
    noise(BINS, seed).iter().map(|v| 1.1 + v).collect()
}

fn run(m: &mut Mfcc, x: &[f64]) -> Vec<f64> {
    let mut c = vec![9.0; m.coefficients().get()];
    m.process(Spectrum::new(x), SpectrumMut::new(&mut c))
        .unwrap();
    c
}

/// The coefficients are the composition: the filterbank's energies, their natural logarithm,
/// the DCT-II, each computed here from the parts.
#[test]
fn mfcc_is_the_bank_then_the_log_then_the_dct() {
    let b = bank(MelNorm::Area);
    let x = spectrum(3);
    let mut energies = vec![0.0f64; BANDS];
    b.process(Spectrum::new(&x), SpectrumMut::new(&mut energies))
        .unwrap();
    let logs: Vec<f64> = energies.iter().map(|e| e.ln()).collect();
    let n = BANDS as f64;
    let mut m = mfcc(MelNorm::Area, 13);
    let got = run(&mut m, &x);
    for (k, c) in got.iter().enumerate() {
        let s = if k == 0 {
            (1.0 / n).sqrt()
        } else {
            (2.0 / n).sqrt()
        };
        let want: f64 = s * logs
            .iter()
            .enumerate()
            .map(|(i, l)| {
                l * (core::f64::consts::PI * k as f64 * (2 * i + 1) as f64 / (2.0 * n)).cos()
            })
            .sum::<f64>();
        assert!((c - want).abs() < 1e-9, "c_{k}: {c} vs {want}");
    }
}

/// A flat spectrum of `a` gives `N` equal log energies `ln a^2` under a `Sum` bank, so the DCT
/// leaves `c_0 = sqrt(N) ln a^2` and every other coefficient zero.
#[test]
fn a_flat_spectrum_has_only_the_zeroth_coefficient() {
    let mut m = mfcc(MelNorm::Sum, BANDS);
    let c = run(&mut m, &vec![0.7f64; BINS]);
    let want = (BANDS as f64).sqrt() * (0.7f64 * 0.7).ln();
    assert!((c[0] - want).abs() < 1e-12, "{} vs {want}", c[0]);
    assert!(c.iter().skip(1).all(|v| v.abs() < 1e-12));
}

/// Scaling the magnitudes by `g` adds `ln g^2` to each log energy: `c_0` moves by
/// `sqrt(N) ln g^2` and `c_1..` do not move.
#[test]
fn a_gain_shifts_the_zeroth_coefficient_alone() {
    let mut m = mfcc(MelNorm::Peak, 13);
    let x = spectrum(7);
    let base = run(&mut m, &x);
    for g in [0.01f64, 0.5, 3.0, 1000.0] {
        let scaled: Vec<f64> = x.iter().map(|v| v * g).collect();
        let c = run(&mut m, &scaled);
        let shift = (BANDS as f64).sqrt() * (g * g).ln();
        assert!(
            (c[0] - base[0] - shift).abs() < 1e-9 * (1.0 + shift.abs()),
            "g {g}"
        );
        for k in 1..13 {
            assert!((c[k] - base[k]).abs() < 1e-9, "g {g} c_{k}");
        }
    }
}

/// A band energy that vanishes reads the relative floor, not minus infinity.
#[test]
fn an_empty_band_reads_the_floor_not_minus_infinity() {
    let mut m = mfcc(MelNorm::Peak, 13);
    let mut x = vec![0.0f64; BINS];
    x[100] = 1.0;
    let c = run(&mut m, &x);
    assert!(c.iter().all(|v| v.is_finite()));
    assert!(c.iter().any(|&v| v != 0.0));
}

/// A silent spectrum, and one with a NaN or infinity in it, reads all zero, and the next frame
/// is not marked by it.
#[test]
fn a_silent_or_non_finite_spectrum_reads_zero_and_does_not_latch() {
    let mut m = mfcc(MelNorm::Peak, 13);
    let clean = spectrum(9);
    let want = run(&mut mfcc(MelNorm::Peak, 13), &clean);
    for poison in [0.0, f64::NAN, f64::INFINITY] {
        let mut x = vec![if poison == 0.0 { 0.0 } else { 1.0 }; BINS];
        x[50] = poison;
        assert!(run(&mut m, &x).iter().all(|&v| v == 0.0), "{poison}");
        assert_eq!(run(&mut m, &clean), want, "{poison}");
    }
}

/// More coefficients than the bank has bands is refused with both counts.
#[test]
fn more_coefficients_than_bands_is_refused() {
    assert_eq!(
        Mfcc::new(bank(MelNorm::Peak), ColumnCount::new(BANDS + 1)),
        Err(Dct2Error::TooManyOutputs {
            outputs: ColumnCount::new(BANDS + 1),
            inputs: ColumnCount::new(BANDS)
        })
    );
}

/// A spectrum or an output of another width is a `GridError`.
#[test]
fn a_spectrum_or_output_of_another_width_is_refused() {
    let mut m = mfcc(MelNorm::Peak, 13);
    let mut out = [0.0f64; 13];
    assert!(matches!(
        m.process(
            Spectrum::new(&vec![1.0; BINS - 1]),
            SpectrumMut::new(&mut out)
        ),
        Err(GridError::Width { axis: "bin", .. })
    ));
    let mut short = [0.0f64; 12];
    assert!(matches!(
        m.process(
            Spectrum::new(&vec![1.0; BINS]),
            SpectrumMut::new(&mut short)
        ),
        Err(GridError::Width {
            axis: "coefficient",
            ..
        })
    ));
    let _ = Band;
}
