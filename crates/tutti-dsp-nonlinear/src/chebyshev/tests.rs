use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate};

use super::*;
use crate::testing;
use tutti_dsp_fixtures::{amplitude_at, lock_in};

const RATE: f64 = 48_000.0;
/// Whole periods of 1 kHz at 48 kHz: 100 periods of 48 samples.
const WINDOW: usize = 4_800;

fn curve(weights: &[f64]) -> ChebyshevCurve {
    let weights: Vec<Gain> = weights.iter().map(|&w| Gain::new(w)).collect();
    ChebyshevCurve::try_from(&weights[..]).unwrap()
}

/// The weights with a one at harmonic `n`.
fn only(n: usize) -> ChebyshevCurve {
    let mut weights = vec![0.0; n];
    weights[n - 1] = 1.0;
    curve(&weights)
}

/// A full-scale sine at `hz`, `WINDOW` frames.
fn sine(hz: f64, amplitude: f64) -> Vec<f64> {
    (0..WINDOW)
        .map(|n| amplitude * (core::f64::consts::TAU * hz * n as f64 / RATE).sin())
        .collect()
}

/// **`T_n(cos t) = cos(n t)`**, the polynomial's definition: the curve with a one at harmonic `n`
/// is `cos(n acos x)` less its value at 0 over `-1..=1`, for every order up to the most, at a grid
/// of 400 points.
#[test]
fn the_curve_of_one_harmonic_is_the_chebyshev_polynomial() {
    for n in 1..=MAX_HARMONICS {
        let c = only(n);
        for i in 0..=400 {
            let x = f64::from(i) / 200.0 - 1.0;
            let at_zero = (n as f64 * core::f64::consts::FRAC_PI_2).cos().round();
            let want = (n as f64 * x.acos()).cos() - at_zero;
            assert!(
                (c.apply(x) - want).abs() < 1e-12,
                "T_{n}({x}): {} against {want}",
                c.apply(x)
            );
        }
    }
}

/// **A full-scale sine through `T_n` is the `n`th harmonic alone.** At 1 kHz and 48 kHz over whole
/// periods, the line at `n` kHz has amplitude 1 and every other line of the first twenty-four
/// (the multiples of 1 kHz up to Nyquist) is 0, to the round-off of `f64`. The harmonic is
/// `T_n(sin t) = cos(n (t - pi/2))`, so a negative weight is the same line half a cycle on.
#[test]
fn a_sine_through_t_n_is_the_nth_harmonic_alone() {
    let x = sine(1_000.0, 1.0);
    for n in 1..=MAX_HARMONICS {
        let c = only(n);
        let y: Vec<f64> = x.iter().map(|&v| c.apply(v)).collect();
        for line in 1..24 {
            let got = amplitude_at(
                &y,
                Hz::new(1_000.0 * line as f64),
                SampleRate::new(RATE).unwrap(),
            );
            let want = if line == n { 1.0 } else { 0.0 };
            assert!((got - want).abs() < 1e-11, "T_{n}, line {line}: {got}");
        }
        // The phase: `cos(n t - n pi / 2)`, whose lock-in is `(cos(n pi / 2), -sin(n pi / 2))`.
        let (re, im) = lock_in(
            &y,
            Hz::new(1_000.0 * n as f64),
            SampleRate::new(RATE).unwrap(),
        );
        let phase = -(n as f64) * core::f64::consts::FRAC_PI_2;
        assert!(
            (re - phase.cos()).abs() < 1e-11 && (im - phase.sin()).abs() < 1e-11,
            "T_{n}: {re} {im}"
        );
    }
}

/// A weighted sum has each harmonic at its own weight and nothing else: weights 0.5, -0.3, 0 and 0.2
/// give lines of 0.5, 0.3, 0 and 0.2, and a negative weight is the line inverted.
#[test]
fn the_weights_are_the_harmonic_amplitudes() {
    let c = curve(&[0.5, -0.3, 0.0, 0.2]);
    let y: Vec<f64> = sine(1_000.0, 1.0).iter().map(|&v| c.apply(v)).collect();
    for (line, want) in [(1, 0.5), (2, 0.3), (3, 0.0), (4, 0.2), (5, 0.0), (9, 0.0)] {
        let got = amplitude_at(
            &y,
            Hz::new(1_000.0 * f64::from(line)),
            SampleRate::new(RATE).unwrap(),
        );
        assert!((got - want).abs() < 1e-11, "line {line}: {got}");
    }
    // The second harmonic's sign: `T_2(sin t) = -cos 2t`, so weight -0.3 reads `+0.3 cos 2t`.
    let (re, im) = lock_in(&y, Hz::new(2_000.0), SampleRate::new(RATE).unwrap());
    assert!((re - 0.3).abs() < 1e-11 && im.abs() < 1e-11, "{re} {im}");
}

/// A smaller signal does not give the weights: a sine of amplitude 0.5 through `T_2` is
/// `2 (0.5 sin t)^2`, which has a DC level and a second harmonic of 1/4.
#[test]
fn a_smaller_signal_gets_the_harmonics_of_its_own_amplitude() {
    let c = only(2);
    let y: Vec<f64> = sine(1_000.0, 0.5).iter().map(|&v| c.apply(v)).collect();
    assert!(
        (amplitude_at(&y, Hz::new(2_000.0), SampleRate::new(RATE).unwrap()) - 0.25).abs() < 1e-11
    );
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    assert!((mean - 0.25).abs() < 1e-11, "{mean}");
}

/// **Silence comes out as silence**, exactly, at every order, through the curve and through the
/// shaper with and without antialiasing.
#[test]
fn silence_comes_out_as_silence() {
    let mixed: Vec<f64> = (1..=MAX_HARMONICS).map(|n| 0.7 / n as f64).collect();
    let curves = (1..=MAX_HARMONICS).map(only).chain([curve(&mixed)]);
    for c in curves {
        assert_eq!(c.apply(0.0_f64), 0.0, "{c:?}");
        assert_eq!(c.apply(0.0_f32), 0.0, "{c:?}");
        let off = ChebyshevShaper::<f32>::new(ChannelCount::MONO, c, Samples::new(64));
        for mut shaper in [off.clone(), off.with_first_order_antialiasing()] {
            let (input, mut output) = ([0.0_f32; 8], [1.0_f32; 8]);
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))
                .expect("same length");
            shaper.process(None, &mut block).expect("mono");
            assert_eq!(output, [0.0; 8], "{c:?}");
        }
    }
}

/// The input is cut to `-1..=1`: past it the curve is constant at its end value, and a NaN is a NaN.
#[test]
fn the_input_is_cut_to_the_unit_interval() {
    let c = curve(&[0.4, 0.3, -0.2, 0.1]);
    for big in [1.0001, 3.0, 1e30] {
        assert_eq!(c.apply(big), c.apply(1.0));
        assert_eq!(c.apply(-big), c.apply(-1.0));
    }
    assert!(c.apply(f64::NAN).is_nan());
    // `T_n(1) = 1` and `T_n(-1) = (-1)^n`: the end value is the alternating sum of the weights,
    // less the value at 0, `-0.3 + 0.1`.
    assert!((c.apply(1.0) - (0.4 + 0.3 - 0.2 + 0.1 + 0.2)).abs() < 1e-15);
    assert!((c.apply(-1.0) - (-0.4 + 0.3 + 0.2 + 0.1 + 0.2)).abs() < 1e-15);
}

/// The antiderivative differentiates back to the curve: its central difference is the curve at
/// points inside and beyond the cut.
#[test]
fn the_antiderivative_differentiates_to_the_curve() {
    let c = curve(&[0.4, 0.3, -0.2, 0.1, 0.05]);
    let shape = c.in_float::<f64>();
    let h = 1e-5;
    for x in [
        -2.5, -1.2, -0.9, -0.5, -0.1, 0.0, 0.3, 0.77, 0.999, 1.5, 4.0,
    ] {
        let slope = (shape.integral(x + h) - shape.integral(x - h)) / (2.0 * h);
        assert!(
            (slope - shape.value(x)).abs() < 1e-8,
            "{x}: {slope} against {}",
            shape.value(x)
        );
    }
}

/// The antialiased value is the mean of the curve over the segment: the quotient of the antiderivative
/// matches a numerical integral of the curve over segments inside the interval, across zero and
/// across the cut.
#[test]
fn the_first_order_value_is_the_mean_over_the_segment() {
    let c = curve(&[0.4, 0.3, -0.2, 0.1, 0.05, 0.02, 0.01]);
    let shape = c.in_float::<f64>();
    for (a, b) in [
        (-0.7, 0.4),
        (0.1, 0.9),
        (0.5, 1.8),
        (-1.4, 0.3),
        (0.2, 0.25),
        (-2.0, 2.0),
    ] {
        let quotient = (shape.integral(a) - shape.integral(b)) / (a - b);
        let n = 20_000;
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

fn run<F: Float>(shaper: &mut ChebyshevShaper<F>, input: &[F]) -> Vec<F> {
    let (out, result) = testing::run(&[input.to_vec()], |block| shaper.process(None, block));
    result.unwrap();
    out.into_iter().next().unwrap()
}

fn shaper<F: Float>(c: ChebyshevCurve, aa: bool) -> ChebyshevShaper<F> {
    let mut s = ChebyshevShaper::<F>::new(ChannelCount::MONO, c, Samples::new(240));
    s.retarget(&WaveshaperControls::default()).unwrap();
    s.jump_to_target();
    if aa {
        s.with_first_order_antialiasing()
    } else {
        s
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

/// **Memoryless, the shaper is the curve; antialiased, it folds back far less.** A full-scale sine at
/// 5 kHz through `T_12` has its twelfth harmonic at 60 kHz, which folds to 12 kHz: a line that is a
/// harmonic of 5 kHz only by the chance of the fold, so the lines of the other bins are measured.
/// Through the order-12 curve with the first-order antialiasing, the power on them is under a tenth
/// of the plain shaper's.
#[test]
fn first_order_antialiasing_removes_most_of_the_fold_back() {
    let n = 480;
    let x: Vec<f64> = (0..n)
        .map(|i| (core::f64::consts::TAU * 5_000.0 * i as f64 / RATE).sin())
        .collect();
    let mut weights = vec![0.0; 14];
    weights[6] = 0.5; // 7th: 35 kHz, folds to 13 kHz
    weights[13] = 0.5; // 14th: 70 kHz, folds to 22 kHz
    let c = curve(&weights);
    let plain = run(&mut shaper::<f64>(c, false), &x);
    let direct: Vec<f64> = x.iter().map(|&v| c.apply(v)).collect();
    assert_eq!(plain, direct, "memoryless is the curve");
    let smooth = run(&mut shaper::<f64>(c, true), &x);
    let (a, b) = (alias_power(&plain), alias_power(&smooth));
    assert!(a > 0.05, "the plain shaper is expected to alias: {a}");
    assert!(b < 0.1 * a, "{b} against {a}");
}

/// The table is 1 to 16 harmonics: none or 17 is refused with the count, and so is a weight that is
/// not finite; the weights read back, and the count is range-checked.
#[test]
fn the_table_holds_one_to_sixteen_finite_weights() {
    let w = Gain::UNITY;
    assert_eq!(ChebyshevCurve::try_from(&[][..]), Err(OutOfRange(0)));
    assert_eq!(ChebyshevCurve::try_from(&[w; 17][..]), Err(OutOfRange(17)));
    assert!(ChebyshevCurve::try_from(&[Gain::new(f64::NAN)][..]).is_err());
    assert!(ChebyshevCurve::try_from(&[Gain::new(f64::INFINITY)][..]).is_err());
    let c = curve(&[0.5, -0.25, 0.125]);
    assert_eq!(c.count().get(), 3);
    assert_eq!(c.weight(1), Some(Gain::new(0.5)));
    assert_eq!(c.weight(3), Some(Gain::new(0.125)));
    assert_eq!(c.weight(0), None);
    assert_eq!(c.weight(4), None);
    check_range_contract(&RangeContract {
        new: HarmonicCount::new,
        get: HarmonicCount::get,
        valid: &[1, 2, 15, 16],
        invalid: &[0, 17, u8::MAX],
    });
}

/// The processor's drive scales the input before the curve and a drive over 1 clips at the cut:
/// at drive 2, an input of 0.4 is the curve at 0.8 and 0.7 is the curve at 1.
#[test]
fn the_drive_scales_the_input_before_the_curve() {
    let c = curve(&[0.4, 0.3, -0.2]);
    let mut s = ChebyshevShaper::<f64>::new(ChannelCount::MONO, c, Samples::new(240));
    s.retarget(&WaveshaperControls {
        drive: tutti_units::Drive::new(2.0),
    })
    .unwrap();
    s.jump_to_target();
    let y = run(&mut s, &[0.4, 0.7, -0.7, 0.0]);
    assert_eq!(
        y,
        vec![c.apply(0.8), c.apply(1.0), c.apply(-1.0), c.apply(0.0)]
    );
}

/// Any cut of the stream into blocks renders the same bits, in both floats and both orders; a
/// block of another width and a drive that is not finite are refused; and `reset` and the latency
/// and tail of the antialiasing are the crate's.
#[test]
fn blocks_widths_and_the_antialiasing_figures() {
    let c = curve(&[0.4, 0.3, -0.2, 0.1, 0.05]);
    let input: Vec<f32> = tutti_dsp_fixtures::noise(1_000, 3)
        .iter()
        .map(|&v| v as f32)
        .collect();
    for aa in [false, true] {
        let whole = run(&mut shaper::<f32>(c, aa), &input);
        for cut in [1, 7, 64, 333] {
            let mut s = shaper::<f32>(c, aa);
            let mut got = Vec::new();
            for part in input.chunks(cut) {
                got.extend(run(&mut s, part));
            }
            assert_eq!(got, whole, "cut {cut}, antialiasing {aa}");
        }
    }
    let mut s = shaper::<f32>(c, true);
    assert_eq!(s.antialiasing(), Antialiasing::FirstOrder);
    assert_eq!(s.latency(), Antialiasing::FirstOrder.latency(None));
    assert_eq!(
        s.tail(tutti_units::Db::new(-60.0)),
        Antialiasing::FirstOrder.tail(None)
    );
    assert_eq!(s.curve(), c);
    assert_eq!(shaper::<f32>(c, false).latency(), Latency::ZERO);
    let _ = run(&mut s, &input[..10]);
    s.reset();
    let fresh = run(&mut shaper::<f32>(c, true), &input[..10]);
    assert_eq!(run(&mut s, &input[..10]), fresh);

    let stereo_in = vec![0.0f32; 16];
    let mut out = vec![0.0f32; 16];
    let mut block = Block::new(
        Planes::new(&stereo_in, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(s.process(None, &mut block).is_err());
    assert!(
        s.retarget(&WaveshaperControls {
            drive: tutti_units::Drive::new(f64::NAN)
        })
        .is_err()
    );
    let _ = SampleRate::HZ_48000;
}

/// A NaN in the input is heard at its own frame; the frame after reads its segment from 0, and the
/// next block starts from rest.
#[test]
fn a_non_finite_input_does_not_latch() {
    let c = curve(&[0.4, 0.3, -0.2]);
    let mut s = shaper::<f64>(c, true);
    let mut bad = vec![0.3; 8];
    bad[3] = f64::NAN;
    let y = run(&mut s, &bad);
    assert!(y[3].is_nan() && y[..3].iter().chain(&y[4..]).all(|v| v.is_finite()));
    let good = vec![0.3; 8];
    assert_eq!(run(&mut s, &good), run(&mut shaper::<f64>(c, true), &good));
}

/// A finite drive past `MAX_DRIVE` is read as `MAX_DRIVE`, as `Waveshaper` reads it: an input small
/// enough to tell the two apart comes out the same under both.
#[test]
fn a_drive_past_the_bound_is_the_bound() {
    let input = [0.0f64, 1e-38, -1e-38];
    let out = [1e300, WaveshaperControls::MAX_DRIVE.get()].map(|drive| {
        let mut shaper = ChebyshevShaper::<f64>::new(ChannelCount::MONO, only(3), Samples::new(0));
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
