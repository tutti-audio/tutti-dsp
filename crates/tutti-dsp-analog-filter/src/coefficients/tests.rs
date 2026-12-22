use tutti_dsp_fixtures::noise;
use tutti_units::{Hz, SampleRate};

use super::*;
use crate::testing::{RATE, analog, controls, lock_in, magnitude};

mod ode;

const TYPES: [LadderType; 4] = [
    LadderType::LP12,
    LadderType::LP24,
    LadderType::HP12,
    LadderType::HP24,
];

fn set(
    ladder_type: LadderType,
    cutoff: f64,
    resonance: f64,
    saturation: LadderSaturation,
) -> LadderCoefficients<f64> {
    LadderCoefficients::new(&controls(ladder_type, cutoff, resonance, saturation), RATE).unwrap()
}

/// `response` is the analog ladder `1 / ((1 + s)^4 + k)` (and its taps) under the bilinear
/// transform prewarped at the cutoff, to 1e-9 relative, for every tap, a resonance up to 1 and
/// cutoffs from 40 Hz to near Nyquist, at frequencies off the cutoff (at a resonance of 1 the
/// response is infinite there).
#[test]
fn the_response_is_the_bilinear_image_of_the_analog_ladder() {
    for ladder_type in TYPES {
        for cutoff in [40.0, 1_000.0, 9_000.0, 23_000.0] {
            for resonance in [0.0, 0.3, 0.9, 1.0] {
                let mut c = controls(ladder_type, cutoff, resonance, LadderSaturation::Linear);
                c.drive = tutti_units::Drive::new(2.5);
                let ladder = LadderCoefficients::<f64>::new(&c, RATE).unwrap();
                for f in [10.0, 333.0, 1_234.0, 5_000.0, 17_000.0, 23_900.0] {
                    if (f - cutoff).abs() < 1.0 {
                        continue;
                    }
                    let got = ladder.response(Hz::new(f), RATE);
                    let want = analog(ladder_type, cutoff, resonance, 2.5, f, RATE);
                    let err = magnitude(got - want);
                    assert!(
                        err <= 1e-9 * magnitude(want).max(1.0),
                        "{ladder_type:?} fc {cutoff} res {resonance} at {f}: {got} against {want}"
                    );
                }
            }
        }
    }
}

/// At resonance 0 the 24 dB low-pass at the cutoff is `1 / (1 + j)^4 = -1/4`, each stage the
/// bilinear image of `1 / (1 + s)` at its corner.
#[test]
fn the_low_pass_is_minus_a_quarter_at_the_cutoff_without_resonance() {
    let h = set(LadderType::LP24, 2_000.0, 0.0, LadderSaturation::Linear)
        .response(Hz::new(2_000.0), RATE);
    assert!((h.re + 0.25).abs() < 1e-12 && h.im.abs() < 1e-12, "{h}");
}

/// The poles are the roots of `1 + k L^4`: the loop's characteristic equation, cleared of the
/// stage's denominator, holds at each, and
/// at a resonance of 1 (`k = 4`) they are `e^(+-j w)` at the cutoff, `w = 2 pi fc / fs`, on the
/// unit circle to 1e-12, with the other two inside.
#[test]
fn the_poles_are_the_roots_of_the_loop_and_reach_the_unit_circle_at_a_resonance_of_one() {
    for resonance in [0.0, 0.4, 0.99, 1.0] {
        for cutoff in [100.0, 3_000.0, 15_000.0] {
            let c = set(
                LadderType::LP24,
                cutoff,
                resonance,
                LadderSaturation::Linear,
            );
            for z in c.poles() {
                // `1 + k L^4 = 0` with the stage's denominator multiplied out (at a resonance of
                // 0 the pole is the stage's own and `L` is infinite there).
                let zi = Complex64::new(1.0, 0.0) / z;
                let den = Complex64::new(1.0, 0.0) - zi * (1.0 - 2.0 * c.g1);
                let numerator = (Complex64::new(1.0, 0.0) + zi) * c.g1;
                let (den2, num2) = (den * den, numerator * numerator);
                let residual = magnitude(den2 * den2 + num2 * num2 * c.k);
                assert!(
                    residual < 1e-9,
                    "res {resonance} fc {cutoff}: {residual:e} at {z}"
                );
            }
        }
    }
    let c = set(LadderType::LP24, 1_000.0, 1.0, LadderSaturation::Linear);
    let w = core::f64::consts::TAU * 1_000.0 / RATE.get();
    let on_circle = Complex64::new(<f64 as Real>::cos(w), <f64 as Real>::sin(w));
    let near = c
        .poles()
        .iter()
        .filter(|&&p| magnitude(p - on_circle) < 1e-12 || magnitude(p - on_circle.conj()) < 1e-12)
        .count();
    assert_eq!(near, 2, "{:?}", c.poles());
    assert!(
        c.poles()
            .iter()
            .filter(|&&p| magnitude(p) < 1.0 - 1e-3)
            .count()
            == 2
    );
    assert!(
        set(LadderType::LP24, 1_000.0, 0.999, LadderSaturation::Linear).spectral_radius() < 1.0
    );
}

/// The set that passes its input unchanged does so exactly, with the state untouched.
#[test]
fn the_identity_set_passes_its_input() {
    let mut state = LadderState::<f64>::default();
    for x in noise(64, 3) {
        assert_eq!(
            <LadderCoefficients<f64> as Section>::IDENTITY.tick(&mut state, x),
            x
        );
    }
    assert_eq!(state, LadderState::default());
}

/// A constant input converges to the DC gain of the loop: `1 / (1 + k)` for a low-pass tap, in the
/// linear model; through the saturators, at resonance 0, a constant `x` converges to `tanh` applied
/// once through the loop-input saturator and four times through the per-stage ones (each stage's
/// input is the `tanh` of the one before). The 24 dB tap is the fourth stage.
#[test]
fn a_constant_input_converges_to_the_dc_gain_through_each_saturation_model() {
    let warmup = |c: &LadderCoefficients<f64>, x: f64| {
        let mut state = LadderState::default();
        (0..60_000).map(|_| c.tick(&mut state, x)).last().unwrap()
    };
    let linear = set(LadderType::LP24, 3_000.0, 0.5, LadderSaturation::Linear);
    assert!((warmup(&linear, 0.7) - 0.7 / 3.0).abs() < 1e-12);
    let x = 2.0f64;
    let once = set(LadderType::LP24, 3_000.0, 0.0, LadderSaturation::Input);
    assert!((warmup(&once, x) - x.tanh()).abs() < 1e-12);
    let each = set(LadderType::LP24, 3_000.0, 0.0, LadderSaturation::PerStage);
    assert!((warmup(&each, x) - x.tanh().tanh().tanh().tanh()).abs() < 1e-12);
}

/// `F'' <= M`, `M = k G^4 (4 / (3 sqrt 3)) (1 + G + G^2 + G^3)`: each factor `1 - tanh^2 y_i`
/// of `F'` has derivative at most `4 / (3 sqrt 3)` in `y_i`, and `dy_i / du <= G^i`.
fn second_derivative_bound(c: &LadderCoefficients<f64>) -> f64 {
    let g = c.g1;
    c.k * g.powi(4) * (4.0 / (3.0 * <f64 as Real>::sqrt(3.0))) * (1.0 + g + g * g + g.powi(3))
}

/// The stage outputs `y1..y4` at the loop variable `u`, in the textbook form `y = G a + (1 - G)
/// s` of each trapezoidal stage with `a = tanh` of the one before, and the loop's residual `F(u) =
/// u - x + k y4` and the sum of the magnitudes of its terms.
fn loop_residual(c: &LadderCoefficients<f64>, s: &[f64; 4], x: f64, u: f64) -> (f64, f64) {
    let mut a = u.tanh();
    let mut size = u.abs() + x.abs();
    let mut y = 0.0;
    for &word in s {
        y = c.g1 * a + (1.0 - c.g1) * word;
        size += c.k * (y.abs() + word.abs());
        a = y.tanh();
    }
    (u - x + c.k * y, size)
}

/// After the cap the loop equation's residual is the derived bound: with `F' >= 1` a start
/// within `|F(start)|` of the root, and Newton's recurrence `e' <= (M / 2) e^2`, two steps leave
/// `|F(u)| <= (1 + k G^4) (M / 2)^3 F(start)^4`, plus the rounding of the terms of `F` (`8 eps` of
/// their sum of magnitudes). Fixed at every frame of a loud noise through the corners of the
/// controls: drive 0.1 to 8, resonance 0 to 1, cutoff 100 Hz to 12 kHz (`G` up to 1/2, the range
/// `M` is derived for), the start the linear loop's solution. One step leaves `(1 + k G^4) (M / 2)
/// F(start)^2`, which is over the bound where `F(start)` is not small; the test counts the frames
/// where it is over four times the bound and requires them to be common (so a cap of one
/// fails it).
#[test]
fn the_loop_residual_after_the_cap_is_the_derived_bound() {
    assert_eq!(NEWTON_CAP, 2, "the bound is derived for two steps");
    let eps = f64::EPSILON;
    let (mut informative, mut total) = (0usize, 0usize);
    for cutoff in [100.0, 1_000.0, 6_000.0, 12_000.0] {
        for resonance in [0.0, 0.5, 0.9, 1.0] {
            for drive in [0.1, 1.0, 8.0] {
                let c = set(
                    LadderType::LP24,
                    cutoff,
                    resonance,
                    LadderSaturation::PerStage,
                );
                let mut state = LadderState::default();
                for (i, v) in noise(4_000, 1 + drive as u64).iter().enumerate() {
                    let x = v * drive;
                    let s = state.0;
                    let seed = c.linear_loop(&s, x);
                    let start = loop_residual(&c, &s, x, seed).0.abs();
                    let u = c.per_stage_loop(&s, x);
                    let (residual, size) = loop_residual(&c, &s, x, u);
                    let m = second_derivative_bound(&c);
                    let bound = (1.0 + c.k * c.g1.powi(4)) * (m / 2.0).powi(3) * start.powi(4)
                        + 8.0 * eps * size;
                    assert!(
                        residual.abs() <= bound,
                        "fc {cutoff} res {resonance} drive {drive} frame {i}: {residual:e} over {bound:e}"
                    );
                    let one_step = (1.0 + c.k * c.g1.powi(4)) * m / 2.0 * start * start;
                    total += 1;
                    if one_step > 4.0 * bound {
                        informative += 1;
                    }
                    c.tick_per_stage(&mut state, x);
                }
            }
        }
    }
    assert!(
        informative * 20 > total,
        "the cap is binding: {informative} of {total}"
    );
}

/// The saturators bound the taps. A trapezoidal stage `G (1 + z^-1) / (1 - p z^-1)`, `p = 1 - 2
/// G`, has an impulse response of l1 norm 1 for `G <= 1/2` (a cutoff up to a quarter of the
/// rate), so a stage output is at most the peak of its input: the first stage's input `tanh u`
/// is under 1, so `|y2| <= tanh 1` (after the second stage's saturator) and `|y4| <= tanh tanh
/// tanh 1 = 0.5655`. At drive 1000 and resonance 1 a constant input gives the loop input `tanh u = 1`
/// and each tap its bound at rest (to 1%), and a loud noise after it stays under them (a stage
/// without its `tanh` would pass the 24 dB bound: 1 against 0.5655).
#[test]
fn the_taps_are_bounded_by_the_saturators_before_them() {
    let t1 = 1.0f64.tanh();
    let t3 = t1.tanh().tanh();
    assert!((t3 - 0.5655).abs() < 1e-3, "{t3}");
    for (ladder_type, bound) in [(LadderType::LP12, t1), (LadderType::LP24, t3)] {
        for cutoff in [50.0, 1_000.0, 12_000.0] {
            let mut c = set(ladder_type, cutoff, 1.0, LadderSaturation::PerStage);
            c.drive = 1_000.0;
            let mut state = LadderState::default();
            let rest = (0..40_000).map(|_| c.tick(&mut state, 1.0)).last().unwrap();
            assert!(
                (rest - bound).abs() < 0.01 * bound,
                "{ladder_type:?} {cutoff} Hz: {rest} at rest against {bound}"
            );
            let peak = noise(20_000, 5)
                .iter()
                .fold(0.0f64, |p, v| p.max(c.tick(&mut state, *v).abs()));
            assert!(
                peak <= bound,
                "{ladder_type:?} {cutoff} Hz: {peak} over {bound}"
            );
        }
    }
}

/// An `f32` ladder at 5 Hz and 192 kHz holds its gain, and its rounding noise is the stages':
/// the 24 dB low-pass at resonance 0 is `-1/4` at its cutoff (`1 / (1 + j)^4`), measured on a
/// sine of amplitude `1e-3` over two seconds in the linear model. The stage gain `G = g / (1 + g)`
/// rounded to `f32` moves each stage's corner by at most `2^-24` of itself, 2e-7 of the gain at the
/// corner; the increment form `G (a - s)` keeps `G` exact where a direct-form stage's pole
/// `1 - 2 G` would not. The state's rounding noise is about three roundings a step of at most
/// `2^-24 A` and the state leaks at `2 G` a frame, so its sum over the four stages has a standard
/// deviation of at most `2^-24 A / sqrt G`, and the deviation of the fit over `N = 192 000` frames is
/// under `1.5 sqrt(2 ln N)` of them.
#[test]
fn a_five_hertz_low_pass_at_192_khz_holds_its_gain_and_noise_in_f32() {
    let rate = SampleRate::HZ_192000;
    let (cutoff, amplitude) = (5.0, 1e-3);
    let whole = 192_000usize;
    let c = LadderCoefficients::<f32>::new(
        &controls(LadderType::LP24, cutoff, 0.0, LadderSaturation::Linear),
        rate,
    )
    .unwrap();
    let w = core::f64::consts::TAU * cutoff / rate.get();
    let mut state = LadderState::default();
    let y: Vec<f64> = (0..2 * whole)
        .map(|n| {
            f64::from(c.tick(
                &mut state,
                (amplitude * <f64 as Real>::sin(w * n as f64)) as f32,
            ))
        })
        .collect();
    let steady = &y[whole..];
    let stage = <f64 as Real>::tan(w / 2.0);
    let sigma = 2f64.powi(-24) * amplitude / <f64 as Real>::sqrt(stage);
    let bound = 1.5 * <f64 as Real>::sqrt(2.0 * <f64 as Real>::ln(whole as f64)) * sigma;
    // The sine at phase 0 reads `(0, -A)`, and the response `-1/4` scales it.
    let fit = lock_in(steady, cutoff, rate);
    let want = Complex64::new(0.0, -amplitude) * -0.25;
    assert!(magnitude(fit - want) < bound, "{fit} against {want}");
    let worst = steady
        .iter()
        .enumerate()
        .map(|(n, &v)| (v - (-0.25 * amplitude * <f64 as Real>::sin(w * (whole + n) as f64))).abs())
        .fold(0.0f64, f64::max);
    assert!(worst < bound, "deviation {worst:e} over {bound:e}");
}

/// A blend of two sets is linear in the stage gain, the loop gain and the drive, and takes the
/// target's tap and saturation, so a tap changes at once.
#[test]
fn a_blend_is_linear_and_takes_the_targets_tap() {
    let a = set(LadderType::LP24, 500.0, 0.2, LadderSaturation::Linear);
    let mut b = set(LadderType::HP12, 5_000.0, 0.8, LadderSaturation::PerStage);
    b.drive = 3.0;
    let mid = a.lerp(&b, 1, 2);
    assert!((mid.g1 - 0.5 * (a.g1 + b.g1)).abs() < 1e-15);
    assert!((mid.k - 0.5 * (a.k + b.k)).abs() < 1e-15);
    assert!((mid.drive - 2.0).abs() < 1e-15);
    assert_eq!(
        (mid.ladder_type, mid.saturation),
        (b.ladder_type, b.saturation)
    );
    assert_eq!(a.lerp(&b, 2, 2), b);
    assert_eq!(a.lerp(&b, 0, 2).g1, a.g1);
}

/// The tail of the sections is a ceiling that errs long: a ladder at resonance 0 rings at the
/// stage's own pole `1 - 2 G`, four times over, so its tail is finite and at least as long as the
/// one-pole's to the floor.
#[test]
fn the_tail_is_at_least_a_stage_poles_ring() {
    let c = set(LadderType::LP24, 1_000.0, 0.0, LadderSaturation::Linear);
    let stage = (1.0 - 2.0 * c.g1).abs();
    let Tail::Finite(frames) = c.tail(Db::new(-60.0)) else {
        panic!("{:?}", c.tail(Db::new(-60.0)))
    };
    assert!(frames.get() as f64 >= <f64 as Real>::ln(1e-3) / <f64 as Real>::ln(stage));
}

/// `distance` is the sum of the absolute changes of the stage gain, the loop gain and the drive,
/// whatever the tap and the saturation (which are the target's), and it is not finite when one of
/// the three is not.
#[test]
fn the_distance_is_the_sum_of_the_gain_changes() {
    let from = LadderCoefficients::<f64> {
        g1: 0.25,
        k: 1.0,
        drive: 1.0,
        ladder_type: LadderType::LP24,
        saturation: LadderSaturation::Linear,
    };
    let to = LadderCoefficients::<f64> {
        g1: 0.5,
        k: 0.5,
        drive: 3.0,
        ladder_type: LadderType::HP12,
        saturation: LadderSaturation::PerStage,
    };
    // 0.25 + 0.5 + 2.
    assert_eq!(from.distance(&to), 2.75);
    assert_eq!(to.distance(&from), 2.75);
    assert_eq!(from.distance(&from), 0.0);
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(
            !from
                .distance(&LadderCoefficients { drive: bad, ..to })
                .is_finite()
        );
    }
}
