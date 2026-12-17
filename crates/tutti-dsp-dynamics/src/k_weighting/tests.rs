use core::f64::consts::TAU;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::sine;
use tutti_dsp_section::Filter;
use tutti_units::Samples;

use super::*;

/// BS.1770-5 Table 1: the shelf's coefficients at 48 kHz, `(b0, b1, b2)` and `(a1, a2)`.
const TABLE_1: ([f64; 3], [f64; 2]) = (
    [
        1.535_124_859_586_97,
        -2.691_696_189_406_38,
        1.198_392_810_852_85,
    ],
    [-1.690_659_293_182_41, 0.732_480_774_215_85],
);

/// BS.1770-5 Table 2: the second stage's coefficients at 48 kHz.
const TABLE_2: ([f64; 3], [f64; 2]) = (
    [1.0, -2.0, 1.0],
    [-1.990_047_454_833_98, 0.990_072_250_366_21],
);

/// The response of a published section at `frequency`, `(b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 +
/// a2 z^-2)`, written from the standard's Figure 3 and not from the crate's sections.
fn published(table: ([f64; 3], [f64; 2]), frequency: f64, rate: f64) -> Complex64 {
    let (b, a) = table;
    let w = -TAU * frequency / rate;
    let z1 = Complex64::new(w.cos(), w.sin());
    let z2 = z1 * z1;
    (b[0] + b[1] * z1 + b[2] * z2) / (1.0 + a[0] * z1 + a[1] * z2)
}

/// The magnitude of `z`.
fn modulus(z: Complex64) -> f64 {
    z.re.hypot(z.im)
}

fn published_k(frequency: f64) -> Complex64 {
    published(TABLE_1, frequency, 48_000.0) * published(TABLE_2, frequency, 48_000.0)
}

/// At 48 kHz the design reproduces the response of the standard's Tables 1 and 2 to 1e-9, in
/// magnitude and phase, from 5 Hz to 23 kHz: the published coefficients are the spec's oracle, and
/// the Cookbook's shelf (with `Vb = Vh^0.5`) is 1e-4 off them.
#[test]
fn the_design_reproduces_the_published_coefficients_at_48_khz() {
    let k = KWeighting::new(SampleRate::HZ_48000).unwrap();
    let mut worst = 0.0f64;
    let mut f = 5.0f64;
    while f < 23_000.0 {
        let got = k.response(Hz::new(f));
        let want = published_k(f);
        worst = worst.max(modulus(got - want) / modulus(want));
        f *= 1.07;
    }
    assert!(worst < 1e-9, "worst relative difference {worst:e}");
}

/// The standard's constant `-0.691` takes out the K-weighting's gain at 997 Hz (Annex 1, Note 1):
/// the published coefficients give 0.691 dB there, and so does the design.
#[test]
fn the_gain_at_997_hz_is_the_0_691_the_standard_takes_out() {
    let k = KWeighting::new(SampleRate::HZ_48000).unwrap();
    let want = published_k(997.0);
    let want_db = 10.0 * (want.re * want.re + want.im * want.im).log10();
    assert!((want_db - 0.691).abs() < 5e-4, "{want_db}");
    assert!((k.gain(Hz::new(997.0)).get() - want_db).abs() < 1e-9);
}

/// The shape of the curve: the shelf lifts the highs by 4 dB, the high-pass takes the lows down, so
/// the gain is under -20 dB a decade under its corner and about +4 dB at the top.
#[test]
fn the_curve_is_a_high_shelf_and_a_high_pass() {
    let k = KWeighting::new(SampleRate::HZ_48000).unwrap();
    // A second-order high-pass of Q about 1/2 is 40 dB a decade under its corner, less the corner's own
    // droop: -23.8 dB at 10 Hz and -6.0 dB at the corner.
    assert!((k.gain(Hz::new(10.0)).get() + 23.8).abs() < 0.1);
    assert!((k.gain(Hz::new(38.135)).get() + 6.0).abs() < 0.1);
    assert!((k.gain(Hz::new(400.0)).get() - 0.0).abs() < 0.2);
    assert!((k.gain(Hz::new(10_000.0)).get() - 4.0).abs() < 0.3);
}

/// Other rates have "the same frequency response" as 48 kHz (Annex 1): the prewarped corners keep the
/// response where the bilinear map's warping is small, here to 0.02 dB up to 5 kHz at 44.1 kHz and
/// to 0.01 dB at 96 and 192 kHz (the 48 kHz filter is the one that is warped).
#[test]
fn another_rate_has_the_same_response_as_48_khz() {
    let reference = KWeighting::new(SampleRate::HZ_48000).unwrap();
    for (rate, tolerance) in [
        (SampleRate::HZ_44100, 0.02),
        (SampleRate::HZ_96000, 0.01),
        (SampleRate::HZ_192000, 0.01),
    ] {
        let k = KWeighting::new(rate).unwrap();
        for f in [20.0, 38.0, 60.0, 100.0, 997.0, 1_682.0, 3_000.0, 5_000.0] {
            let d = (k.gain(Hz::new(f)) - reference.gain(Hz::new(f)))
                .get()
                .abs();
            assert!(d < tolerance, "{rate:?} {f} Hz: {d}");
        }
    }
}

/// A rate with no room for the shelf's corner is refused by name.
#[test]
fn a_rate_under_the_shelf_corner_is_refused() {
    assert!(matches!(
        KWeighting::new(SampleRate::new(3_000.0).unwrap()),
        Err(DesignError::Cutoff { .. })
    ));
}

/// The sections run what the design says: a sine through the series in `f64` converges to the
/// design's gain (its RMS over whole cycles), and in `f32` at the same gain to `f32`'s precision,
/// 38 Hz included.
#[test]
fn the_sections_run_at_the_designed_gain_in_both_floats() {
    let k = KWeighting::new(SampleRate::HZ_48000).unwrap();
    let rms = |y: &[f64]| (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
    for frequency in [38.0, 997.0, 8_000.0] {
        let wave = sine(96_000, Hz::new(frequency), SampleRate::HZ_48000);
        let want = k.gain(Hz::new(frequency)).to_amplitude().get() / 2f64.sqrt();
        let mut f64_filter = Filter::new(ChannelCount::MONO, k.sections::<f64>(), Samples::new(1));
        let mut out = vec![0.0f64; wave.len()];
        let mut block = Block::new(Planes::mono(&wave), PlanesMut::mono(&mut out)).unwrap();
        f64_filter.process(&mut block).unwrap();
        let got = rms(&out[48_000..]);
        assert!(
            (got - want).abs() < 1e-4 * want,
            "{frequency}: {got} against {want}"
        );

        let narrow: Vec<f32> = wave.iter().map(|&x| x as f32).collect();
        let mut f32_filter = Filter::new(ChannelCount::MONO, k.sections::<f32>(), Samples::new(1));
        let mut out = vec![0.0f32; wave.len()];
        let mut block = Block::new(Planes::mono(&narrow), PlanesMut::mono(&mut out)).unwrap();
        f32_filter.process(&mut block).unwrap();
        let out: Vec<f64> = out.iter().map(|&y| f64::from(y)).collect();
        let got = rms(&out[48_000..]);
        assert!(
            (got - want).abs() < 2e-3 * want,
            "f32 {frequency}: {got} against {want}"
        );
    }
}
