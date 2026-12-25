use core::f64::consts::{FRAC_PI_2, PI, TAU};

use super::*;
use crate::{SecondOrderCurve, Waveshape, Waveshaper, WaveshaperControls, testing};
use tutti_buffers::{ChannelCount, Float};
use tutti_dsp_fixtures::{amplitude_at, scaled_noise};
use tutti_units::{Drive, Hz, SampleRate, Samples};

pub(crate) const CURVES: [Curve; 8] = [
    Curve::Tanh,
    Curve::Atan,
    Curve::Softsign,
    Curve::HardClip,
    Curve::TriangleFold,
    Curve::Crush,
    Curve::SoftCrush,
    Curve::TanhClip,
];

/// The curve's closed form in `f64` at `drive` (the staircases' levels floored at 1), written from
/// the definitions: `tanh(d x)`, `2 / pi atan(pi / 2 d x)`, `d x / (1 + |d x|)`, `clamp(d x)`,
/// `2 / pi asin(sin(pi d x / 2))`, `round(d x) / d` and the ninth-order smoothstep's
/// polynomial in Horner-free form.
pub(crate) fn closed(curve: Curve, x: impl Into<f64>, d: f64) -> f64 {
    let x: f64 = x.into();
    match curve {
        Curve::Tanh => (x * d).tanh(),
        Curve::TanhClip => {
            if x >= 0.0 {
                (x * d).tanh()
            } else {
                (x * d).clamp(-1.0, 1.0)
            }
        }
        Curve::Atan => (x * d * FRAC_PI_2).atan() / FRAC_PI_2,
        Curve::Softsign => x * d / (1.0 + (x * d).abs()),
        Curve::HardClip => (x * d).clamp(-1.0, 1.0),
        Curve::TriangleFold => 2.0 / PI * (FRAC_PI_2 * x * d).sin().asin(),
        Curve::Crush => (x * d.max(1.0)).round() / d.max(1.0),
        Curve::SoftCrush => {
            let (d, y) = (d.max(1.0), x * d.max(1.0));
            let t = y - y.floor();
            let smooth = t.powi(5)
                * (126.0 - 420.0 * t + 540.0 * t * t - 315.0 * t.powi(3) + 70.0 * t.powi(4));
            (y.floor() + smooth) / d
        }
    }
}

/// Each curve at chosen drives and inputs is its definition: the four built from `+ * / round
/// floor clamp abs` exactly (IEEE-754 rounds each correctly, so the figure is the same on every
/// platform), `tanh` and `atan` against the `f64` closed form (their last ulp is the libm's).
#[test]
fn the_curves_are_their_definitions_at_chosen_points() {
    let exact = [
        (Curve::HardClip, 0.75, 2.0, 1.0),
        (Curve::HardClip, -0.2, 2.0, -0.4),
        (Curve::HardClip, -3.0, 1.0, -1.0),
        (Curve::Softsign, 1.0, 1.0, 0.5),
        (Curve::Softsign, -3.0, 1.0, -0.75),
        (Curve::Crush, 0.3, 4.0, 0.25),
        // A drive below one level per unit floors to one.
        (Curve::Crush, 0.6, 0.5, 1.0),
        (Curve::Crush, 0.3, 0.5, 0.0),
        // SoftCrush passes through each step's midpoint and each integer.
        (Curve::SoftCrush, 1.5, 1.0, 1.5),
        (Curve::SoftCrush, 1.0, 1.0, 1.0),
        (Curve::SoftCrush, 0.25, 2.0, 0.25),
    ];
    for (curve, x, drive, want) in exact {
        let got = curve.apply::<f32>(x, Drive::new(drive));
        assert_eq!(
            got.to_bits(),
            f32::to_bits(want),
            "{curve:?}({x}, drive {drive}) = {got}, want exactly {want}"
        );
    }
    // Off the midpoint the S-curve is a rational: smooth9(1/4) is 12826 / 262144 exactly.
    let quarter = Curve::SoftCrush.apply::<f64>(0.25, Drive::new(1.0));
    assert!((quarter - 12826.0 / 262144.0).abs() < 1e-15);
    for (curve, x, drive, want) in [
        (Curve::Tanh, 0.5, 2.0, 1.0f64.tanh()),
        (Curve::Tanh, -1.0, 3.0, (-3.0f64).tanh()),
        (Curve::Atan, 1.0, 1.0, FRAC_PI_2.atan() / FRAC_PI_2),
        (
            Curve::Atan,
            -0.5,
            4.0,
            (-FRAC_PI_2 * 2.0).atan() / FRAC_PI_2,
        ),
    ] {
        let got = curve.apply::<f64>(x, Drive::new(drive));
        assert!((got - want).abs() < 4.0 * f64::EPSILON, "{curve:?}: {got}");
    }
}

/// Every curve, in both widths, is its closed form over noise at several drives: `f64` to a few
/// epsilon of `f64` and `f32` to the soft staircase's degree-nine polynomial (`1e-4`).
#[test]
fn every_curve_is_its_closed_form_over_noise() {
    for curve in CURVES {
        for drive in [0.0, 0.3, 1.0, 2.5, 7.0] {
            for (i, x) in scaled_noise::<f64>(256, 3, 1.5).into_iter().enumerate() {
                let got = curve.apply(x, Drive::new(drive));
                let want = closed(curve, x, drive);
                assert!(
                    (got - want).abs() < 1e-12,
                    "{curve:?} drive {drive} #{i}: {got} vs {want}"
                );
                let narrow = curve.apply(x as f32, Drive::new(drive));
                let want32 = closed(curve, f64::from(x as f32), drive);
                assert!(
                    (f64::from(narrow) - want32).abs() < 1e-4,
                    "{curve:?} drive {drive} #{i}: {narrow} vs {want32}"
                );
            }
        }
    }
}

/// Every curve but `TanhClip` is odd to the bit: the negated input gives the negated output.
#[test]
fn every_symmetric_curve_is_odd() {
    for curve in CURVES.into_iter().filter(|&c| c != Curve::TanhClip) {
        for x in scaled_noise::<f64>(512, 5, 4.0) {
            let (up, down) = (
                curve.apply(x, Drive::new(2.2)),
                curve.apply(-x, Drive::new(2.2)),
            );
            assert!(
                (up + down).abs() <= 1e-12,
                "{curve:?} at {x}: {up} and {down}"
            );
        }
    }
}

/// A drive below 0 shapes as 0, and a staircase's below 1 as 1.
#[test]
fn the_drive_floors_hold() {
    for curve in [
        Curve::Tanh,
        Curve::Atan,
        Curve::Softsign,
        Curve::HardClip,
        Curve::TriangleFold,
    ] {
        assert_eq!(curve.apply(0.7f64, Drive::new(-3.0)), 0.0, "{curve:?}");
        assert_eq!(curve.apply(0.7f64, Drive::new(0.0)), 0.0, "{curve:?}");
    }
    for curve in [Curve::Crush, Curve::SoftCrush] {
        assert_eq!(
            curve.apply(0.6f64, Drive::new(0.25)),
            curve.apply(0.6f64, Drive::new(1.0)),
            "{curve:?}"
        );
        assert_eq!(
            curve.apply(0.6f64, Drive::new(-9.0)),
            curve.apply(0.6f64, Drive::new(1.0)),
            "{curve:?}"
        );
    }
}

/// Samples of a sine's period: a power of two, so the harmonics are bins of the window and the
/// aliasing of the clip's `1 / k^2` coefficients is under `1e-7` of the harmonic.
const PERIOD: usize = 4096;

/// The amplitudes of the harmonics `ks` of a unit sine at amplitude `a` through `curve` at
/// `drive`, over 8 whole periods.
fn harmonics(curve: Curve, drive: f64, a: f64, ks: &[usize]) -> Vec<f64> {
    let y: Vec<f64> = (0..8 * PERIOD)
        .map(|i| {
            curve.apply(
                a * (TAU * i as f64 / PERIOD as f64).sin(),
                Drive::new(drive),
            )
        })
        .collect();
    ks.iter()
        .map(|&k| {
            amplitude_at(
                &y,
                Hz::new(k as f64),
                SampleRate::new(PERIOD as f64).unwrap(),
            )
        })
        .collect()
}

/// An odd curve gives a sine only odd harmonics: the even ones are at the rounding of the sum,
/// and the odd ones are there (the third is at least `1e-4` of the fundamental, for a curve and
/// drive that bend a unit sine).
#[test]
fn an_odd_curve_gives_a_sine_only_odd_harmonics() {
    for curve in [
        Curve::Tanh,
        Curve::Atan,
        Curve::Softsign,
        Curve::HardClip,
        Curve::TriangleFold,
        Curve::SoftCrush,
    ] {
        let h = harmonics(curve, 3.0, 0.9, &[1, 2, 3, 4, 5, 6, 8]);
        for (k, level) in [2, 4, 6, 8].into_iter().zip([h[1], h[3], h[5], h[6]]) {
            assert!(level < 1e-12, "{curve:?} harmonic {k}: {level:e}");
        }
        assert!(
            h[2] > 1e-4 * h[0],
            "{curve:?} third: {:e} of {:e}",
            h[2],
            h[0]
        );
    }
}

/// The hard clip's harmonics are the Fourier coefficients of the clipped sine: with `t =
/// asin(1 / (a d))` and `a d` the peak of the driven sine, `b_k = 4 / pi (a d I_k + cos(k t) /
/// k)` for odd `k`, `I_1 = (t - sin t cos t) / 2` and `I_k = (sin((k-1) t) / (k-1) - sin((k+1) t) /
/// (k+1)) / 2`. The coefficient is written from the integral of `clamp(a d sin) sin(k th)` over a
/// quarter period, and the sampled curve holds it to the aliasing of the `1 / k^2` series.
#[test]
fn the_hard_clips_harmonics_are_the_clipped_sines_fourier_coefficients() {
    let a = 3.0f64;
    let t = (1.0 / a).asin();
    let b = |k: usize| {
        let kf = k as f64;
        let i = if k == 1 {
            0.5 * (t - t.sin() * t.cos())
        } else {
            0.5 * (((kf - 1.0) * t).sin() / (kf - 1.0) - ((kf + 1.0) * t).sin() / (kf + 1.0))
        };
        4.0 / PI * (a * i + (kf * t).cos() / kf)
    };
    let h = harmonics(Curve::HardClip, a, 1.0, &[1, 3, 5, 7, 9]);
    for (k, got) in [1, 3, 5, 7, 9].into_iter().zip(h) {
        assert!((got - b(k).abs()).abs() < 1e-6, "{k}: {got} vs {}", b(k));
    }
}

/// `tanh(u) = u - u^3 / 3 + 2 u^5 / 15 - ...`, and `sin^3 = (3 sin - sin 3 th) / 4`: a unit sine of
/// amplitude `u = 0.05` through `tanh` has the third harmonic `u^3 / 12` and the fundamental
/// `u - u^3 / 4`, each to the next term of the series (`u^5` over a few).
#[test]
fn a_small_tanh_sine_has_the_cubic_terms_third_harmonic() {
    let u = 0.05f64;
    let h = harmonics(Curve::Tanh, 1.0, u, &[1, 3]);
    assert!((h[1] - u.powi(3) / 12.0).abs() < 2.0 * u.powi(5), "{h:?}");
    assert!(
        (h[0] - (u - u.powi(3) / 4.0)).abs() < 2.0 * u.powi(5),
        "{h:?}"
    );
}

/// An asymmetric curve has even harmonics, which is what a bias in front of an odd one makes:
/// with `t = tanh(b)`, `tanh(b + u) = t + (1 - t^2) u - t (1 - t^2) u^2 + ...`, so a sine of
/// amplitude `A` gives the second harmonic `t (1 - t^2) A^2 / 2`, to the next even term (`A^4`).
#[test]
fn a_biased_tanh_gives_the_second_harmonic_of_its_curvature() {
    let (bias, a) = (0.5f64, 0.04f64);
    let y: Vec<f64> = (0..8 * PERIOD)
        .map(|i| (bias + a * (TAU * i as f64 / PERIOD as f64).sin()).tanh())
        .collect();
    let second = amplitude_at(&y, Hz::new(2.0), SampleRate::new(PERIOD as f64).unwrap());
    let t = bias.tanh();
    assert!(
        (second - t * (1.0 - t * t) * a * a / 2.0).abs() < 5.0 * a.powi(4),
        "{second:e}"
    );
    let odd = harmonics(Curve::Tanh, 1.0, a, &[2]);
    assert!(odd[0] < 1e-12, "the unbiased curve has none: {odd:?}");
}

/// `TanhClip` at chosen points: `tanh` on the positive half, the straight clip on the negative,
/// with unit slope at 0 on both sides and `+-1` as the limits. The clip side is exact; the `tanh`
/// side is its `f64` closed form (`tanh(0.5) = 0.46211715726000974`).
#[test]
fn tanh_clip_is_tanh_above_zero_and_the_clip_below() {
    let tanh_clip = |x: f64, d: f64| Curve::TanhClip.apply::<f64>(x, Drive::new(d));
    assert_eq!(tanh_clip(-0.25, 1.0), -0.25);
    assert_eq!(tanh_clip(-0.75, 2.0), -1.0);
    assert_eq!(tanh_clip(-9.0, 1.0), -1.0);
    assert!((tanh_clip(0.5, 1.0) - 0.462_117_157_260_009_74).abs() < 4.0 * f64::EPSILON);
    assert!((tanh_clip(0.25, 2.0) - 0.462_117_157_260_009_74).abs() < 4.0 * f64::EPSILON);
    assert!((tanh_clip(50.0, 1.0) - 1.0).abs() < 1e-12);
    assert_eq!(tanh_clip(0.0, 3.0), 0.0);
    // The slope at 0 is 1 on both sides, and the curve is not odd: `g(1) != -g(-1)`.
    let h = 1e-6;
    assert!((tanh_clip(h, 1.0) / h - 1.0).abs() < 1e-6);
    assert!((tanh_clip(-h, 1.0) / -h - 1.0).abs() < 1e-6);
    assert!((tanh_clip(1.0, 1.0) + tanh_clip(-1.0, 1.0)).abs() > 0.2);
}

/// A symmetric curve gives a sine no even harmonic, and `TanhClip` gives the second one of its
/// cubic term: for `u = A d` small the curve is `u - (u)+^3 / 3`, whose half-wave cube has the
/// cosine coefficient `-4 / (5 pi)` at the second harmonic (`int_0^pi sin^3 t cos 2t dt = -4/5`),
/// so the second harmonic is `4 A^3 / (15 pi)`; the next term of `tanh`, `2 u^5 / 15`, bounds the
/// error.
#[test]
fn tanh_clip_gives_a_sine_the_second_harmonic_a_symmetric_curve_lacks() {
    let a = 0.1f64;
    let second = harmonics(Curve::TanhClip, 1.0, a, &[2])[0];
    let want = 4.0 * a.powi(3) / (15.0 * PI);
    assert!(
        (second - want).abs() < 0.1 * a.powi(5),
        "{second:e} vs {want:e}"
    );
    let symmetric = harmonics(Curve::Tanh, 1.0, a, &[2])[0];
    assert!(symmetric < 1e-12, "{symmetric:e}");
    // The drive scales the argument alone: half the amplitude at twice the drive is the same.
    let driven = harmonics(Curve::TanhClip, 2.0, a / 2.0, &[2])[0];
    assert!((driven - want).abs() < 0.1 * a.powi(5), "{driven:e}");
}

/// The mean of a `TanhClip` sine is the offset the curve adds: `-2 A^3 / (9 pi)` for a small
/// amplitude `A` at drive 1 (`(1 / 2 pi) int_0^pi (-sin^3 t / 3) A^3 dt`, `int_0^pi sin^3 = 4/3`),
/// to the `A^5` term of `tanh`, `16 A^5 / (225 pi)`; an odd curve's mean is 0.
#[test]
fn a_tanh_clip_sine_has_the_dc_the_docs_give() {
    let mean_of = |curve: Curve, a: f64| {
        let n = 8 * PERIOD;
        (0..n)
            .map(|i| curve.apply(a * (TAU * i as f64 / PERIOD as f64).sin(), Drive::UNITY))
            .sum::<f64>()
            / n as f64
    };
    for a in [0.05f64, 0.1, 0.2] {
        let dc = mean_of(Curve::TanhClip, a);
        let want = -2.0 * a.powi(3) / (9.0 * PI);
        let next = 16.0 * a.powi(5) / (225.0 * PI);
        assert!((dc - want).abs() < 1.5 * next, "A {a}: {dc:e} vs {want:e}");
        assert!(mean_of(Curve::Tanh, a).abs() < 1e-14);
    }
}

/// The triangle fold at chosen drives and inputs is the closed form: `x` times the drive
/// reflected into `-1..=1` with a period of 4, and it is the theory closed form, `2 / pi
/// asin(sin(pi u / 2))`, to the same.
#[test]
fn the_triangle_fold_is_the_reflection_of_the_driven_input_at_chosen_points() {
    let exact = [
        // Inside -1..=1 the identity.
        (0.3, 1.0, 0.3),
        (-0.75, 1.0, -0.75),
        // 1 is the first peak; past it the signal comes back down: u = 1.5 is 0.5.
        (1.0, 1.0, 1.0),
        (1.5, 1.0, 0.5),
        (2.0, 1.0, 0.0),
        (2.5, 1.0, -0.5),
        // The trough is at 3, and the period closes at 4.
        (3.0, 1.0, -1.0),
        (3.5, 1.0, -0.5),
        (4.5, 1.0, 0.5),
        (5.5, 1.0, 0.5),
        // The drive scales the input first: 0.75 at 2 is 1.5, 1.25 at 3 is 3.75.
        (0.75, 2.0, 0.5),
        (-0.75, 2.0, -0.5),
        (1.25, 3.0, -0.25),
        (-0.8, 3.0, 0.4f64),
    ];
    for (x, drive, want) in exact {
        let got = Curve::TriangleFold.apply::<f64>(x, Drive::new(drive));
        assert!(
            (got - want).abs() < 1e-12,
            "fold({x}, drive {drive}) = {got}"
        );
        let theory = closed(Curve::TriangleFold, x, drive);
        assert!(
            (got - theory).abs() < 1e-12,
            "fold({x}, {drive}) vs {theory}"
        );
    }
    // Every drive and input stays in -1..=1.
    for drive in [0.5, 1.0, 7.3, 100.0] {
        for x in scaled_noise::<f32>(256, 5, 5.0) {
            assert!(Curve::TriangleFold.apply(x, Drive::new(drive)).abs() <= 1.0);
        }
    }
}

/// An input of `f32::MAX` is clamped inside the float's range: a finite input never makes a
/// non-finite fold or curve.
#[test]
fn a_huge_finite_input_gives_a_finite_curve() {
    for curve in CURVES {
        for x in [f32::MAX, -f32::MAX, 1.0e30, -1.0e30] {
            let y = curve.apply(x, Drive::new(3.0));
            assert!(y.is_finite(), "{curve:?} at {x}: {y}");
        }
    }
}

/// Each antialiased form: every curve at first order, and the two of second order.
fn antialiased() -> impl Iterator<Item = Waveshape> {
    CURVES
        .into_iter()
        .map(|c| Waveshape::new(c).with_first_order_antialiasing())
        .chain(
            [SecondOrderCurve::HardClip, SecondOrderCurve::Softsign].map(Waveshape::second_order),
        )
}

/// `signal` through every antialiased form under flush-to-zero, as a graph renders it: every
/// output is finite.
fn assert_flushed_output_is_finite<F: Float>(signal: &[F]) {
    for shape in antialiased() {
        let mut shaper = Waveshaper::<F>::new(ChannelCount::MONO, shape, Samples::new(1));
        let (out, result) = flush_denormals::with_no_denormals(|| {
            testing::run(&[signal.to_vec()], |block| shaper.process(None, block))
        });
        result.unwrap();
        if let Some((n, v)) = out[0].iter().enumerate().find(|(_, v)| !v.is_finite()) {
            panic!(
                "{shape:?} sample {n}: {v:?} from {:?}",
                &signal[n.saturating_sub(2)..=n]
            );
        }
    }
}

/// Every run of three inputs from a set around the smallest normal of `F`, with 0 and 0.5. Among
/// the tiny ones two different values are less than the smallest normal apart, so under
/// flush-to-zero their difference is 0.
fn assert_tiny_inputs_are_shaped<F: Float>(least: f64) {
    let values = [1.0, 1.5, 3.0]
        .map(|k| k * least)
        .into_iter()
        .flat_map(|v| [v, -v])
        .chain([0.0, 0.5])
        .collect::<Vec<_>>();
    let mut signal = Vec::new();
    for &a in &values {
        for &b in &values {
            for &c in &values {
                signal.extend([a, b, c].map(F::from_design));
            }
        }
    }
    assert_flushed_output_is_finite(&signal);
}

#[test]
fn inputs_at_the_smallest_normal_are_shaped_under_flush_to_zero() {
    assert_tiny_inputs_are_shaped::<f32>(f64::from(f32::MIN_POSITIVE));
    assert_tiny_inputs_are_shaped::<f64>(f64::MIN_POSITIVE);
}

/// A 440 Hz sine at 48 kHz under an exponential envelope with a time constant of 20 ms: it
/// reaches the smallest normal of `f32` after 1.75 s and that of `f64` after 14.2 s.
#[test]
fn a_sine_decaying_to_nothing_is_shaped_under_flush_to_zero() {
    let sine = |n: usize| {
        let t = n as f64 / 48_000.0;
        (-t / 0.02).exp() * (TAU * 440.0 * t).sin()
    };
    let single: Vec<f32> = (0..96_000).map(|n| sine(n) as f32).collect();
    assert_flushed_output_is_finite(&single);
    let double: Vec<f64> = (0..720_000).map(sine).collect();
    assert_flushed_output_is_finite(&double);
}

/// A sine and noise whose envelope grows exponentially from `10^-45` to 1 and falls back.
#[test]
fn a_signal_fading_in_from_nothing_and_out_again_is_shaped_under_flush_to_zero() {
    let rise = 24_000u32;
    let frames = 2 * rise as usize;
    let sine: Vec<f64> = (0..frames)
        .map(|n| (TAU * 440.0 * n as f64 / 48_000.0).sin())
        .collect();
    for signal in [sine, tutti_dsp_fixtures::noise(frames, 3)] {
        let fade: Vec<f32> = (0..rise)
            .chain((0..rise).rev())
            .zip(&signal)
            .map(|(k, &v)| {
                let decades = -45.0 + 45.0 * f64::from(k) / f64::from(rise - 1);
                (10f64.powf(decades) * v) as f32
            })
            .collect();
        assert_flushed_output_is_finite(&fade);
    }
}

/// Each bounded curve, antialiased at either order, stays within `-1..=1` at any drive: its value
/// is a mean of the curve, whatever the quotient's rounding does.
fn assert_antialiased_curves_stay_in_range<F: Float>() {
    let len = 4_800;
    let sine = |f: f64| {
        (0..len)
            .map(|n| F::from_design((TAU * f * f64::from(n) / 48_000.0).sin()))
            .collect::<Vec<_>>()
    };
    let noise = tutti_dsp_fixtures::noise(4_800, 3)
        .into_iter()
        .map(F::from_design)
        .collect::<Vec<_>>();
    let signals = [sine(50.0), sine(440.0), sine(7_000.0), noise];
    let bounded = antialiased().filter(|s| !matches!(s.curve(), Curve::Crush | Curve::SoftCrush));
    for shape in bounded {
        for drive in [1.0, 1e4, 1e6, 1e8, 1e30] {
            for signal in &signals {
                let mut shaper = Waveshaper::<F>::new(ChannelCount::MONO, shape, Samples::new(1));
                shaper
                    .retarget(&WaveshaperControls::clamped(Drive::new(drive)))
                    .unwrap();
                shaper.jump_to_target();
                let (out, result) = testing::run(core::slice::from_ref(signal), |block| {
                    shaper.process(None, block)
                });
                result.unwrap();
                let worst = out[0].iter().fold(0.0f64, |worst, &y| {
                    let y: f64 = y.into();
                    if y.abs() <= worst { worst } else { y.abs() }
                });
                assert!(worst <= 1.0, "{shape:?} at drive {drive}: {worst}");
            }
        }
    }
}

#[test]
fn an_antialiased_bounded_curve_stays_in_range_at_any_drive() {
    assert_antialiased_curves_stay_in_range::<f32>();
    assert_antialiased_curves_stay_in_range::<f64>();
}
