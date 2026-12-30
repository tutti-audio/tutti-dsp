use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Drive, Hz, SampleRate};

use super::*;
use crate::testing;
use tutti_dsp_fixtures::amplitude_at;

const RATE: f64 = 48_000.0;

fn load(ohms: f64) -> FoldLoad {
    FoldLoad::new(ohms).unwrap()
}

fn fold(ohms: f64) -> LockhartFold {
    LockhartFold::new(load(ohms))
}

fn signum(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// **The module's output satisfies the circuit's implicit equation.** With the collector voltage `v =
/// -f(x)` (the output is inverted), equation 21 of the paper, `v = -(2 R_L / R) x + sgn(x) R_L I_s
/// exp(sgn(x) (x - v) / (eta V_T))`, holds to the rounding of `f64`, for loads over the paper's range
/// and inputs of both signs from 1 mV to 3 V. The equation is the circuit's, written from the paper;
/// the closed form is the code's.
#[test]
fn the_output_solves_the_circuits_implicit_equation() {
    for ohms in [1_000.0, 7_500.0, 10_000.0, 50_000.0] {
        let f = fold(ohms);
        for k in -300..=300 {
            let x = f64::from(k) * 0.01 + 0.001;
            let v = -f.apply(x);
            let lambda = signum(x);
            let rhs = -(2.0 * ohms / SERIES_RESISTANCE) * x
                + lambda * ohms * SATURATION_CURRENT * (lambda * (x - v) / SLOPE_VOLTAGE).exp();
            let scale = v.abs().max(rhs.abs()).max(1e-3);
            assert!(
                (v - rhs).abs() < 1e-9 * scale,
                "R_L {ohms}, x {x}: {v} against {rhs}"
            );
        }
    }
}

/// The fold is odd, passes 0 to 0, and has the gain `2 R_L / R` under the knee: `f(x) / x` is
/// `alpha` for small `x`, to the size of the exponential, about `1e-11`.
#[test]
fn the_fold_is_odd_and_passes_small_signals_at_the_gain_of_the_circuit() {
    for ohms in [1_000.0, 10_000.0, 50_000.0] {
        let f = fold(ohms);
        let alpha = 2.0 * ohms / 15_000.0;
        assert_eq!(f.apply(0.0f64), 0.0);
        assert_eq!(f.gain(), alpha);
        for x in [1e-4, 1e-3, 0.01] {
            assert_eq!(f.apply(-x), -f.apply(x), "{x}");
            assert!(
                (f.apply(x) / x - alpha).abs() < 1e-6 * alpha,
                "R_L {ohms}, x {x}: {}",
                f.apply(x) / x
            );
        }
    }
}

/// **The fold peaks where `omega = alpha`**: `f'(x) = alpha - (1 + alpha) omega / (1 + omega)` is 0 at
/// `omega = alpha`, that is `ln Delta + beta x = alpha + ln alpha`, at `x* = (alpha + ln alpha - ln
/// Delta) / beta` volts, where `f = alpha (x* - eta V_T)`. For a 10 kOhm load that is 0.309 V and
/// 0.378 V, the "approximately 0.3 V" at which the paper's figure 8 folds. A neighbour on either
/// side is lower.
#[test]
fn the_fold_peaks_at_the_knee_by_the_closed_form() {
    for ohms in [1_000.0, 10_000.0, 50_000.0] {
        let f = fold(ohms);
        let alpha = 2.0 * ohms / 15_000.0;
        let beta = (1.0 + alpha) / SLOPE_VOLTAGE;
        let delta = ohms * SATURATION_CURRENT / SLOPE_VOLTAGE;
        let peak = (alpha + alpha.ln() - delta.ln()) / beta;
        let height = alpha * (peak - SLOPE_VOLTAGE);
        assert!(
            (f.apply(peak) - height).abs() < 1e-12,
            "{ohms}: {} against {height}",
            f.apply(peak)
        );
        assert!(f.apply(peak) > f.apply(peak - 1e-3) && f.apply(peak) > f.apply(peak + 1e-3));
        if ohms == 10_000.0 {
            assert!(
                (peak - 0.3092).abs() < 1e-3 && (height - 0.3778).abs() < 1e-3,
                "{peak} {height}"
            );
        }
    }
}

/// Past the knee the slope falls through 0 to -1: the signal is folded back. At 5 V the slope is
/// within 1% of -1, and the output falls from the knee onward.
#[test]
fn past_the_knee_the_signal_folds_back_to_a_slope_of_minus_one() {
    for ohms in [1_000.0, 10_000.0, 50_000.0] {
        let f = fold(ohms);
        let slope = (f.apply(5.001) - f.apply(5.0)) / 0.001;
        assert!((slope + 1.0).abs() < 0.01, "R_L {ohms}: {slope}");
        let alpha = f.gain();
        let beta = (1.0 + alpha) / SLOPE_VOLTAGE;
        let delta = ohms * SATURATION_CURRENT / SLOPE_VOLTAGE;
        let peak = (alpha + alpha.ln() - delta.ln()) / beta;
        assert!(f.apply(1.5 * peak) < f.apply(peak) && f.apply(3.0 * peak) < f.apply(1.5 * peak));
    }
}

/// A larger load folds higher and sharper: the peak is higher, and the slope changes faster across
/// the knee (the change of slope over 20 mV centred on the peak).
#[test]
fn a_larger_load_folds_higher_and_sharper() {
    let fold_figures = |ohms: f64| {
        let f = fold(ohms);
        let alpha = f.gain();
        let beta = (1.0 + alpha) / SLOPE_VOLTAGE;
        let delta = ohms * SATURATION_CURRENT / SLOPE_VOLTAGE;
        let peak = (alpha + alpha.ln() - delta.ln()) / beta;
        let slope = |x: f64| (f.apply(x + 1e-6) - f.apply(x - 1e-6)) / 2e-6;
        (f.apply(peak), slope(peak - 0.01) - slope(peak + 0.01))
    };
    let (low, sharp_low) = fold_figures(1_000.0);
    let (mid, sharp_mid) = fold_figures(10_000.0);
    let (high, sharp_high) = fold_figures(50_000.0);
    assert!(low < mid && mid < high);
    assert!(sharp_low < sharp_mid && sharp_mid < sharp_high);
}

/// **The antiderivative is the paper's (equation 46).** Its central difference is `f` at inputs of both
/// signs across the knee, and it is even.
#[test]
fn the_antiderivative_differentiates_to_the_fold() {
    for ohms in [1_000.0, 10_000.0, 50_000.0] {
        let shape = fold(ohms).in_float::<f64>();
        let h = 1e-6;
        for x in [-1.5, -0.5, -0.3, -0.1, 0.05, 0.2, 0.3, 0.31, 0.5, 1.0, 2.5] {
            let slope = (shape.integral(x + h) - shape.integral(x - h)) / (2.0 * h);
            assert!(
                (slope - shape.value(x)).abs() < 1e-6,
                "R_L {ohms}, x {x}: {slope} against {}",
                shape.value(x)
            );
            assert!(
                (shape.integral(x) - shape.integral(-x)).abs() < 1e-12,
                "{x}"
            );
        }
    }
}

/// The first-order value is the mean of the fold over the segment: the quotient of the
/// antiderivative matches a numerical integral of the fold, over segments across the knee and across
/// zero.
#[test]
fn the_first_order_value_is_the_mean_over_the_segment() {
    let shape = fold(50_000.0).in_float::<f64>();
    for (a, b) in [
        (-0.7, 0.4),
        (0.1, 0.9),
        (0.28, 0.34),
        (-1.4, 0.3),
        (0.2, 0.25),
        (-2.0, 2.0),
    ] {
        let quotient = (shape.integral(a) - shape.integral(b)) / (a - b);
        let n = 40_000;
        let mean: f64 = (0..n)
            .map(|k| shape.value(b + (a - b) * (f64::from(k) + 0.5) / f64::from(n)))
            .sum::<f64>()
            / f64::from(n);
        assert!(
            (quotient - mean).abs() < 1e-7,
            "({a}, {b}): {quotient} against {mean}"
        );
    }
}

fn run<F: Float>(folder: &mut Wavefolder<F>, input: &[F]) -> Vec<F> {
    let (out, result) = testing::run(&[input.to_vec()], |block| folder.process(None, block));
    result.unwrap();
    out.into_iter().next().unwrap()
}

fn folder<F: Float>(ohms: f64, aa: bool) -> Wavefolder<F> {
    let mut f = Wavefolder::<F>::new(ChannelCount::MONO, fold(ohms), Samples::new(240));
    f.retarget(&WaveshaperControls::default()).unwrap();
    f.jump_to_target();
    if aa {
        f.with_first_order_antialiasing()
    } else {
        f
    }
}

/// Memoryless, the processor is the fold of each sample.
#[test]
fn the_memoryless_processor_is_the_fold_of_each_sample() {
    let x: Vec<f64> = (0..400).map(|i| f64::from(i) * 0.01 - 2.0).collect();
    let y = run(&mut folder::<f64>(10_000.0, false), &x);
    for (&x, &y) in x.iter().zip(&y) {
        assert_eq!(y, fold(10_000.0).apply(x));
    }
}

/// The power of the 48-sample window's lines that are not harmonics of 5 kHz (a period of 9.6
/// samples, five in the window): what has folded back below Nyquist.
fn alias_power(x: &[f64]) -> f64 {
    let window = &x[x.len() - 48..];
    (1..24)
        .filter(|k| k % 5 != 0)
        .map(|k| {
            let w = core::f64::consts::TAU * f64::from(k) / 48.0;
            let (re, im) = window
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(re, im), (n, &v)| {
                    (re + v * (w * n as f64).cos(), im - v * (w * n as f64).sin())
                });
            (re * re + im * im) / (24.0 * 24.0)
        })
        .sum()
}

/// **The antialiasing removes most of the fold-back.** A 1 V sine at 5 kHz through the 50 kOhm
/// fold (the sharpest, the paper's worst case) puts power on the lines between its harmonics: the
/// first-order form puts under a quarter of that there.
#[test]
fn first_order_antialiasing_reduces_the_aliasing() {
    let x: Vec<f64> = (0..480)
        .map(|n| (core::f64::consts::TAU * 5_000.0 * n as f64 / RATE).sin())
        .collect();
    let plain = alias_power(&run(&mut folder::<f64>(50_000.0, false), &x));
    let smooth = alias_power(&run(&mut folder::<f64>(50_000.0, true), &x));
    assert!(plain > 1e-3, "the plain fold is expected to alias: {plain}");
    assert!(smooth < 0.25 * plain, "{smooth} against {plain}");
}

/// The antialiased fold of a slow signal is the fold of the midpoint, and of a 1 kHz sine is the
/// plain fold's fundamental to within 10% (the half-frame mean is a mild low-pass).
#[test]
fn the_antialiased_fold_keeps_the_fundamental() {
    let x: Vec<f64> = (0..4_800)
        .map(|n| (core::f64::consts::TAU * 1_000.0 * n as f64 / RATE).sin())
        .collect();
    let plain = amplitude_at(
        &run(&mut folder::<f64>(10_000.0, false), &x),
        Hz::new(1_000.0),
        SampleRate::new(RATE).unwrap(),
    );
    let smooth = amplitude_at(
        &run(&mut folder::<f64>(10_000.0, true), &x),
        Hz::new(1_000.0),
        SampleRate::new(RATE).unwrap(),
    );
    assert!(
        (smooth / plain - 1.0).abs() < 0.1,
        "{smooth} against {plain}"
    );
}

/// The drive scales the input before the fold, and any cut of the stream into blocks renders the
/// same bits, in both floats and both orders.
#[test]
fn the_drive_and_the_blocks() {
    let mut f = Wavefolder::<f64>::new(ChannelCount::MONO, fold(10_000.0), Samples::new(240));
    f.retarget(&WaveshaperControls {
        drive: Drive::new(0.5),
    })
    .unwrap();
    f.jump_to_target();
    assert_eq!(
        run(&mut f, &[0.6, -1.0]),
        vec![fold(10_000.0).apply(0.3), fold(10_000.0).apply(-0.5)]
    );

    let input: Vec<f32> = tutti_dsp_fixtures::noise(1_000, 3)
        .iter()
        .map(|&v| v as f32)
        .collect();
    for aa in [false, true] {
        let whole = run(&mut folder::<f32>(10_000.0, aa), &input);
        for cut in [1, 7, 64, 333] {
            let mut s = folder::<f32>(10_000.0, aa);
            let mut got = Vec::new();
            for part in input.chunks(cut) {
                got.extend(run(&mut s, part));
            }
            assert_eq!(got, whole, "cut {cut}, antialiasing {aa}");
        }
    }
}

/// `f32` agrees with `f64` to the single float's precision, antialiased too.
#[test]
fn f32_follows_f64() {
    let x: Vec<f64> = (0..2_000)
        .map(|n| 1.2 * (core::f64::consts::TAU * 440.0 * n as f64 / RATE).sin())
        .collect();
    let narrow: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    for aa in [false, true] {
        let wide = run(&mut folder::<f64>(10_000.0, aa), &x);
        let single = run(&mut folder::<f32>(10_000.0, aa), &narrow);
        let worst = wide
            .iter()
            .zip(&single)
            .map(|(&a, &b)| (a - f64::from(b)).abs())
            .fold(0.0, f64::max);
        assert!(worst < 2e-4, "antialiasing {aa}: {worst}");
    }
}

/// A NaN reaches the output at its own frame; the next block starts from rest; a width mismatch and
/// a drive that is not finite are refused; the latency and tail are the antialiasing's; `reset`
/// empties the history.
#[test]
fn nan_refusals_and_figures() {
    let mut f = folder::<f64>(10_000.0, true);
    let mut bad = vec![0.3; 8];
    bad[3] = f64::NAN;
    let y = run(&mut f, &bad);
    assert!(y[3].is_nan() && y[..3].iter().chain(&y[4..]).all(|v| v.is_finite()));
    let good = vec![0.3; 8];
    assert_eq!(
        run(&mut f, &good),
        run(&mut folder::<f64>(10_000.0, true), &good)
    );

    let stereo_in = vec![0.0f64; 16];
    let mut out = vec![0.0f64; 16];
    let mut block = Block::new(
        Planes::new(&stereo_in, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(f.process(None, &mut block).is_err());
    assert!(
        f.retarget(&WaveshaperControls {
            drive: Drive::new(f64::INFINITY)
        })
        .is_err()
    );

    assert_eq!(f.antialiasing(), Antialiasing::FirstOrder);
    assert_eq!(f.latency(), Antialiasing::FirstOrder.latency(None));
    assert_eq!(
        f.tail(tutti_units::Db::new(-60.0)),
        Antialiasing::FirstOrder.tail(None)
    );
    assert_eq!(f.fold(), fold(10_000.0));
    assert_eq!(f.width(), ChannelCount::MONO);
    let plain = folder::<f64>(10_000.0, false);
    assert_eq!(
        (plain.latency(), plain.tail(tutti_units::Db::new(-60.0))),
        (
            Antialiasing::Off.latency(None),
            Antialiasing::Off.tail(None)
        )
    );
    let _ = run(&mut f, &good);
    f.reset();
    assert_eq!(
        run(&mut f, &good),
        run(&mut folder::<f64>(10_000.0, true), &good)
    );
}

/// The load is range-checked from 1 kOhm to 50 kOhm.
#[test]
fn the_load_is_range_checked() {
    check_range_contract(&RangeContract {
        new: FoldLoad::new,
        get: FoldLoad::get,
        valid: &[1_000.0, 10_000.0, 50_000.0],
        invalid: &[999.0, 50_001.0, 0.0, -1.0, f64::NAN, f64::INFINITY],
    });
}

/// A finite drive past `MAX_DRIVE` is read as `MAX_DRIVE`, as `Waveshaper` reads it: an input small
/// enough to tell the two apart comes out the same under both.
#[test]
fn a_drive_past_the_bound_is_the_bound() {
    let input = [0.0f64, 1e-38, -1e-38];
    let out = [1e300, WaveshaperControls::MAX_DRIVE.get()].map(|drive| {
        let mut shaper =
            Wavefolder::<f64>::new(ChannelCount::MONO, fold(10_000.0), Samples::new(0));
        shaper
            .retarget(&WaveshaperControls {
                drive: tutti_units::Drive::new(drive),
            })
            .unwrap();
        shaper.jump_to_target();
        let mut output = [0.0f64; 3];
        let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
        shaper.process(None, &mut block).unwrap();
        // The same drive as a signal.
        let mut signalled = [0.0f64; 3];
        let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut signalled)).unwrap();
        shaper.process(Some(&[drive; 3]), &mut block).unwrap();
        (output, signalled)
    });
    assert_eq!(out[0], out[1]);
}
