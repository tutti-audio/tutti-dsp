use tutti_dsp_fixtures::sine as unit_sine;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::testing;
use tutti_dsp_fixtures::{amplitude_at, lock_in};

/// The rate the stage runs at under the default oversampling: 4 times 48 kHz.
const FS: f64 = 192_000.0;
/// The frames of one period of 1 kHz at [`FS`].
const PERIOD: usize = 192;
/// The frames a drive takes to arrive: 5 ms at the rate.
const STEPS: usize = 960;

// The oracle's figures, typed from the 12AX7 set of Koren's paper and the usual values of a gain
// stage, as the module's documentation states them, and not read from the module: a wrong figure
// in the stage then fails the comparisons with these. They shadow the module's own.
const MU: f64 = 100.0;
const EX: f64 = 1.4;
const KG1: f64 = 1060.0;
const KP: f64 = 600.0;
const KVB: f64 = 300.0;
const SUPPLY: f64 = 250.0;
const PLATE_LOAD: f64 = 100_000.0;
const CATHODE_RESISTOR: f64 = 1_500.0;

/// The error in the plate voltage from the seed alone after the cap, volts: measured worst
/// `2.8e-10` over the grid voltages `+/- 35` V, rounded up.
const SEED_ERROR: f64 = 5e-10;

fn rate() -> SampleRate {
    SampleRate::new(FS).expect("a rate")
}

/// A mono stage at `drive` decibels, landed.
fn stage(drive: f64) -> TubeStage<f64> {
    let mut s = TubeStage::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
    s.retarget(&TubeStageControls {
        drive: TubeDrive::new(Db::new(drive)).unwrap(),
    });
    s.jump_to_target();
    s
}

fn run(s: &mut TubeStage<f64>, x: &[f64]) -> Vec<f64> {
    let (mut out, result) = testing::run(&[x.to_vec()], |block| s.process(block));
    result.unwrap();
    out.remove(0)
}

/// A sine of `frequency` hertz and `amplitude`, `n` frames at the stage's rate.
fn sine(frequency: f64, amplitude: f64, n: usize) -> Vec<f64> {
    unit_sine(n, Hz::new(frequency), rate())
        .into_iter()
        .map(|v| amplitude * v)
        .collect()
}

/// Koren's plate current written from the paper with the textbook `ln(1 + e^z)` (past `z = 30`
/// it is `z` to `1e-13`, which keeps `e^z` finite), independent of the stage's own form.
fn koren(vpk: f64, vgk: f64) -> f64 {
    let z = KP * (1.0 / MU + vgk / (KVB + vpk * vpk).sqrt());
    let softplus = if z > 30.0 { z } else { (1.0 + z.exp()).ln() };
    let e1 = vpk / KP * softplus;
    if e1 > 0.0 {
        2.0 * e1.powf(EX) / KG1
    } else {
        0.0
    }
}

/// The root of `V - B+ + R_p I_p(V, vg)` by bisection over `0..=B+`, to the width of `f64`.
fn load_line(vg: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, SUPPLY);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid - SUPPLY + PLATE_LOAD * koren(mid, vg) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The self-biased rest point `(V_gk, V_pk)`: `V_gk = -R_k I_p` on the load line, by bisection
/// of `I_p R_k - V_k` over `0..=5` V.
fn rest_point() -> (f64, f64) {
    let (mut lo, mut hi) = (0.0, 5.0);
    for _ in 0..80 {
        let vk = 0.5 * (lo + hi);
        if koren(load_line(-vk), -vk) * CATHODE_RESISTOR > vk {
            lo = vk;
        } else {
            hi = vk;
        }
    }
    let grid = -0.5 * (lo + hi);
    (grid, load_line(grid))
}

/// The first derivative of `f` at `x` by the five-point stencil, error `h^4 f^(5) / 30`.
fn derivative(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

/// The second and fourth derivatives of `f` at `x` by five-point stencils, error `O(h^4)`
/// and `O(h^2)`.
fn even_derivatives(f: impl Fn(f64) -> f64, x: f64, h: f64) -> (f64, f64) {
    let (m2, m1, c, p1, p2) = (f(x - 2.0 * h), f(x - h), f(x), f(x + h), f(x + 2.0 * h));
    (
        (-p2 + 16.0 * p1 - 30.0 * c + 16.0 * m1 - m2) / (12.0 * h * h),
        (p2 - 4.0 * p1 + 6.0 * c - 4.0 * m1 + m2) / h.powi(4),
    )
}

/// The rest point is the self-bias point of the load line (`V_gk = -R_k I_p`, solved here by
/// bisection on the paper's formula) to the two bisections' width and the rounding of `f64`
/// (`1e-9` V is orders above both), and a stage at rest holds the plate there: the solve's error
/// is under [`SEED_ERROR`], so the output, that distance per volt, is under [`SEED_ERROR`] per
/// `|A|`.
#[test]
fn the_rest_point_is_the_self_bias_point_of_the_load_line() {
    let (grid, plate) = rest_point();
    let found = Operating::solve();
    assert!(
        (found.grid - grid).abs() <= 1e-9,
        "{} vs {grid}",
        found.grid
    );
    let s = stage(0.0);
    assert!((s.rest.1 - plate).abs() <= SEED_ERROR);
    assert!(
        (koren(plate, grid) * CATHODE_RESISTOR + grid).abs() <= 1e-9,
        "the cathode voltage is the bias"
    );
    assert!(grid < -0.5 && grid > -3.0, "a bias of a few volts: {grid}");
    let mut s = stage(0.0);
    let y = run(&mut s, &vec![0.0; 2_000]);
    assert!(y.iter().all(|v| v.to_bits() == 0));
}

/// The stage's gain for a -80 dBFS sine is the small-signal `A = -g_m (r_p || R_p)` at the rest
/// point, `g_m = dI_p / dV_gk` and `1 / r_p = dI_p / dV_pk` by the five-point stencil on the
/// paper's formula (error `h^4 f^(5) / 30`, under `1e-10` of the value at `h = 1e-3`), so the
/// normalized output has gain `|H|`, the coupling high-pass's `|1 - e^(-jw)| / |1 - R e^(-jw)|`
/// with `R = exp(-2 pi f_c / f_s)` (the normalization is `1 / |A|`). The error is the
/// plate's cubic term, `(A3 / A1) a^2 3 / 4` under `1e-8` at `a = 1e-4` V, and the Newton
/// error, smooth in the grid voltage, at worst `SEED_ERROR / (|A| a) = 8e-8` against a plate swing
/// of `|A| a`, the sum rounded up to `1e-7`. The sine runs 420 periods before the measurement, 27 time constants of the coupling.
#[test]
fn a_minus_80_dbfs_sine_has_the_small_signal_gain_of_the_model() {
    let (grid, plate) = rest_point();
    let gm = derivative(|g| koren(plate, g), grid, 1e-3);
    let gv = derivative(|v| koren(v, grid), plate, 1e-3);
    let a = gm / (gv + 1.0 / PLATE_LOAD);
    assert!(a > 30.0 && a < 100.0, "a 12AX7 stage's gain is tens: {a}");
    let f = 1_000.0;
    let w = core::f64::consts::TAU * f / FS;
    let r = (-core::f64::consts::TAU * COUPLING_CORNER.get() / FS).exp();
    let highpass = ((1.0 - w.cos()).hypot(w.sin())) / ((1.0 - r * w.cos()).hypot(r * w.sin()));
    let warmup = 420 * PERIOD;
    let mut s = stage(0.0);
    let y = run(&mut s, &sine(f, 1e-4, warmup + 16 * PERIOD));
    let gain = amplitude_at(&y[warmup..], Hz::new(f), SampleRate::new(FS).unwrap()) / 1e-4;
    let bound = 1e-7 * highpass;
    assert!(
        (gain - highpass).abs() <= bound,
        "{gain} vs {highpass}, bound {bound:e}"
    );
}

/// A triode is asymmetric: its transfer from grid to plate has curvature `A2 = d^2 V_pk / d
/// V_gk^2` at the rest point, so a sine of amplitude `a` gives a second harmonic. Expanding the
/// normalized output `z = (V_p0 - V_pk) / |A|` in the grid swing `d = a sin(wt)`, `z = d - (A2 / 2|A|) d^2
/// + ...`, and `sin^2 = (1 - cos 2wt) / 2`, the `cos 2wt` coefficient is `A2 a^2 / (4 |A|)`
/// plus the next even term, `A4 a^4 / (48 |A|)` (`A4` the fourth derivative). `A2` and `A4` are
/// the five-point stencils of the load-line root solved by bisection (errors under `1e-6` of
/// the value at `h = 0.05`); the test checks the sign (that of `A2`), and the size within twice
/// the fourth-order term plus `0.1%` for the sixth.
#[test]
fn a_moderate_sine_has_a_second_harmonic_of_the_models_curvature() {
    let (grid, _) = rest_point();
    let amplitude = 0.1;
    let (a2, a4) = even_derivatives(load_line, grid, 0.05);
    let first = derivative(load_line, grid, 0.05).abs();
    assert!(a2.abs() > 1.0, "the curvature is there: {a2}");
    let expected = a2 * amplitude * amplitude / (4.0 * first);
    let fourth = (a4 * amplitude.powi(4) / (48.0 * first)).abs();
    let f = 1_000.0;
    let warmup = 420 * PERIOD;
    let mut s = stage(20.0 * amplitude.log10());
    let y = run(&mut s, &sine(f, 1.0, warmup + 16 * PERIOD));
    let (cos2, sin2) = lock_in(&y[warmup..], Hz::new(2.0 * f), SampleRate::new(FS).unwrap());
    // The coupling high-pass `H = (1 - e^(-jw)) / (1 - R e^(-jw))` at 2f turns the `cos 2wt`
    // coefficient into `(Re H, Im H)` times itself.
    let w = core::f64::consts::TAU * 2.0 * f / FS;
    let r = (-core::f64::consts::TAU * COUPLING_CORNER.get() / FS).exp();
    let (nr, ni) = (1.0 - w.cos(), w.sin());
    let (dr, di) = (1.0 - r * w.cos(), r * w.sin());
    let norm = dr * dr + di * di;
    let h = ((nr * dr + ni * di) / norm, (ni * dr - nr * di) / norm);
    assert_eq!(cos2.signum(), a2.signum(), "{cos2} vs {expected}");
    let bound = 2.0 * fourth + 1e-3 * expected.abs();
    assert!(
        (cos2 - expected * h.0).abs() <= bound && (sin2 - expected * h.1).abs() <= bound,
        "({cos2}, {sin2}) vs {expected} x {h:?}, bound {bound:e}"
    );
}

/// The analytic slope is the derivative of the paper's `I_p` (central difference, error
/// `h^2 f''' / 6`, `1e-6` of the value at `h = 1e-4` V) and is non-negative: `I_p` rises with
/// `V_pk`, which makes the load line increasing with a slope of at least 1 and its root unique.
#[test]
fn the_plate_current_rises_with_the_plate_voltage_at_the_slope_newton_uses() {
    let triode = Triode::<f64>::new();
    for vg in [-30.0, -5.0, -2.0, -1.0, 0.0, 1.0, 5.0, 30.0] {
        for k in 1..=100 {
            let v = 2.5 * f64::from(k);
            let (_, slope) = triode.current(v, vg);
            let h = 1e-4;
            let fd = (koren(v + h, vg) - koren(v - h, vg)) / (2.0 * h);
            assert!(slope >= 0.0, "{v} V, {vg} V: {slope}");
            assert!(
                (slope - fd).abs() <= 1e-6 * fd.abs() + 1e-15,
                "{v} V, {vg} V: {slope} vs {fd}"
            );
        }
    }
}

/// The solve reaches the load line's root, found by bisection, within [`SEED_ERROR`] over the
/// grid voltages `+/- 35` V in 0.05 V steps. The residual is under the error times the slope
/// (`f' >= 1` makes the error at most the residual), and the root stays between ground and the
/// supply. A fourth step is needed: after three the error reaches `4e-4` V.
#[test]
fn the_residual_after_the_cap_is_under_the_bound_over_the_grid_range() {
    let triode = Triode::<f64>::new();
    let mut three_steps = 0.0f64;
    for k in -700..=700 {
        let vg = 0.05 * f64::from(k);
        let root = load_line(vg);
        assert!(root > 0.0 && root <= SUPPLY, "{vg}: {root}");
        let v = triode.solve(vg);
        let (residual, slope) = triode.residual(vg, v);
        assert!((v - root).abs() <= SEED_ERROR, "{vg} V: {v} vs {root}");
        assert!(
            residual.abs() <= SEED_ERROR * slope,
            "{vg} V: residual {residual:e}"
        );
        let mut v = triode.seed(vg);
        for _ in 0..TUBE_NEWTON_CAP - 1 {
            let (value, slope) = triode.residual(vg, v);
            v -= value / slope;
        }
        three_steps = three_steps.max((v - root).abs());
    }
    assert!(
        three_steps > 1e-4,
        "one step less leaves {three_steps:e}, the cap is the least"
    );
}

/// The static stage against the load line solved for every sample by bisection (exact to the
/// width of `f64`) and carried through the coupling high-pass `y[n] = R y[n-1] + x[n] - x[n-1]`
/// written from its pole. The stage's solve leaves an error of at most [`SEED_ERROR`] volts per
/// sample, `SEED_ERROR / |A|` normalized; the high-pass's impulse response is `1, -(1-R), -(1-R) R,
/// ...`, of absolute sum under 2, so the output differs by at most twice that, plus the
/// rounding of the recursion. At +6 dB and +24 dB (the grid swings to +14.5 V, into the
/// saturated plate).
#[test]
fn a_hot_sine_follows_the_load_line_solved_by_bisection() {
    let (grid, plate) = rest_point();
    let r = (-core::f64::consts::TAU * COUPLING_CORNER.get() / FS).exp();
    for drive in [6.0, 24.0] {
        let mut s = stage(drive);
        let x = sine(1_000.0, 1.0, 6 * PERIOD);
        let y = run(&mut s, &x);
        let amplitude = 10f64.powf(drive / 20.0) * FULL_SCALE;
        let (mut shaped_prev, mut out_prev) = (0.0, 0.0);
        let mut worst = 0.0f64;
        let mut swing = 0.0f64;
        for (&x, &got) in x.iter().zip(&y) {
            let shaped = (plate - load_line(grid + amplitude * x)) * s.per_volt;
            let out = r * out_prev + shaped - shaped_prev;
            (shaped_prev, out_prev) = (shaped, out);
            worst = worst.max((got - out).abs());
            swing = swing.max(out.abs());
        }
        let bound = 2.0 * SEED_ERROR * s.per_volt;
        assert!(worst <= bound, "{drive} dB: {worst:e} > {bound:e}");
        assert!(swing > 0.5, "{drive} dB: the signal is there: {swing}");
    }
}

/// The render does not depend on where blocks fall: the drive is designed on a grid counted
/// from the start, so a moving drive renders the same bit for bit in blocks of 1, 7 and 192.
#[test]
fn the_render_is_the_same_in_any_blocks() {
    let x = sine(900.0, 1.0, 1_000);
    let render = |size: usize| {
        let mut s = stage(0.0);
        s.retarget(&TubeStageControls {
            drive: TubeDrive::new(Db::new(24.0)).unwrap(),
        });
        x.chunks(size)
            .flat_map(|c| run(&mut s, c))
            .collect::<Vec<f64>>()
    };
    let whole = render(x.len());
    assert!(whole.iter().any(|v| v.abs() > 0.5), "the signal is there");
    for size in [1, 7, 192] {
        assert_eq!(render(size), whole, "blocks of {size}");
    }
}

/// **The drive runs from -60 dB to +30 dB**, the range the solver's residual is stated over:
/// both ends are valid, and a value past either, or not a number, is refused.
#[test]
fn a_drive_takes_exactly_the_documented_range() {
    check_range_contract(&RangeContract {
        new: TubeDrive::new,
        get: TubeDrive::get,
        valid: &[Db::new(-60.0), Db::new(6.0), Db::new(30.0)],
        invalid: &[
            Db::new(-60.001),
            Db::new(30.001),
            Db::new(f64::NAN),
            Db::new(f64::INFINITY),
            Db::new(f64::NEG_INFINITY),
        ],
    });
}

/// A live drive value (a control signal has no caller to refuse it to) is clamped to the
/// range: past an end it reads that end, a NaN reads the default, and a value in range
/// reads as itself.
#[test]
fn a_live_drive_is_clamped_in_the_range() {
    let clamped = |db: f64| TubeDrive::clamped(Db::new(db)).get().get();
    assert_eq!(clamped(1.0e9), 30.0);
    assert_eq!(clamped(f64::INFINITY), 30.0);
    assert_eq!(clamped(-1.0e9), -60.0);
    assert_eq!(clamped(f64::NEG_INFINITY), -60.0);
    assert_eq!(clamped(f64::NAN), 6.0);
    assert_eq!(clamped(-17.5), -17.5);
}

#[test]
fn a_block_of_another_width_is_refused_before_a_sample_is_touched() {
    let mut s = TubeStage::<f64>::new(ChannelCount::STEREO, rate(), Samples::new(STEPS));
    let (out, result) = testing::run(&[vec![0.5f64; 4]], |block| s.process(block));
    assert!(
        matches!(result, Err(BlockMismatch::Input { .. })),
        "{result:?}"
    );
    assert_eq!(out[0], [0.0; 4]);
}

/// A NaN, an infinity or a negative infinity inside a block is passed on in that block and
/// forgotten after it: a block of zeros after it is a fresh stage's, bit for bit.
#[test]
fn a_non_finite_input_does_not_latch() {
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = stage(12.0);
        let mut x = sine(900.0, 0.5, 64);
        x[20] = poison;
        let heard = run(&mut s, &x);
        assert!(
            heard[20..].iter().all(|v| v.is_nan()),
            "{poison}: passed on"
        );
        let zeros = vec![0.0; 256];
        let after = run(&mut s, &zeros);
        let fresh = run(&mut stage(12.0), &zeros);
        assert!(
            after
                .iter()
                .zip(&fresh)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "after {poison}"
        );
    }
}

/// The declared tail covers the ring-out of an impulse, a burst of noise and a step, at a quiet
/// and a hot drive and at two floors: what rings after the input stops is the coupling high-pass,
/// whose pole is `exp(-2 pi 10 Hz / fs)`. A deeper floor asks for a longer tail.
#[test]
fn the_tail_covers_the_ring_out() {
    use tutti_dsp_fixtures::{assert_tail_covers, tail_stimuli};
    use tutti_dsp_lti::TAIL_FLOOR;
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for drive in [-20.0, 6.0, 24.0] {
            let mut s = TubeStage::<f32>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
            s.retarget(&TubeStageControls {
                drive: TubeDrive::new(Db::new(drive)).unwrap(),
            });
            s.jump_to_target();
            let Tail::Finite(tail) = s.tail(floor) else {
                panic!("a finite tail");
            };
            for (what, x) in tail_stimuli(2_000) {
                let mut padded = x.clone();
                padded.resize(x.len() + tail.get() + 400, 0.0);
                s.reset();
                let (out, result) = testing::run(&[padded], |block| s.process(block));
                result.unwrap();
                assert_tail_covers(what, &x, tail.get(), floor, &[&out[0]]);
            }
        }
    }
    let s = stage(0.0);
    assert!(s.tail(Db::new(-120.0)).samples().unwrap() > s.tail(Db::new(-60.0)).samples().unwrap());
}

/// **The stage rests at exactly +0.0.** The plate voltage at the rest grid voltage is the solve's
/// own, so a stage at rest gives +0.0 to the bit for every frame of silence, whatever the width of
/// the float: a call on silence and a skipped call agree, and once the coupling capacitor has rung
/// out nothing but its subnormal remainder is left. The removed residual (the solve's distance from the
/// bisected rest plate, about `1e-12` V) moves a signal's output by no more than itself.
#[test]
fn the_stage_rests_at_exactly_zero() {
    let silent = |s: &mut TubeStage<f32>, n: usize| {
        let (out, result) = testing::run(&[vec![0.0f32; n]], |block| s.process(block));
        result.unwrap();
        out.into_iter().next().unwrap()
    };
    for drive in [-60.0, 6.0, 30.0] {
        let mut s = TubeStage::<f32>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
        s.retarget(&TubeStageControls {
            drive: TubeDrive::new(Db::new(drive)).unwrap(),
        });
        s.jump_to_target();
        // A fresh stage: +0.0, not a small number and not -0.0.
        assert!(
            silent(&mut s, 256).iter().all(|y| y.to_bits() == 0),
            "{drive} dB"
        );
        // After a signal and a ring-out far below the floor, silence leaves only what the
        // capacitor still holds, which has fallen to the subnormals (the flush-to-zero of the
        // caller's render takes it to 0): no constant offset is left under it.
        let burst: Vec<f32> = sine(300.0, 0.5, 4_096).iter().map(|&v| v as f32).collect();
        let (_, result) = testing::run(&[burst], |block| s.process(block));
        result.unwrap();
        silent(&mut s, 700_000);
        assert!(
            silent(&mut s, 512)
                .iter()
                .all(|y| y.abs() < f32::MIN_POSITIVE),
            "{drive} dB"
        );
    }
}

/// The residual the rest removes is the solve's distance from the bisected plate, in output
/// units; the output for a signal differs from the output with the bisected plate by at most that.
#[test]
fn removing_the_rest_residual_moves_a_signal_by_no_more_than_the_residual() {
    let mut s = stage(6.0);
    let (grid, plate) = (s.rest.0, rest_point().1);
    let residual = ((plate - s.rest.1) * s.per_volt).abs();
    assert!(residual < 1e-9, "{residual}");
    let x = sine(1_000.0, 0.5, 4_800);
    let got = run(&mut s, &x);
    // The output as it was with the bisected plate as the rest.
    let old = stage(6.0);
    let coupling = old.coupling;
    let mut state = FirstOrderState::default();
    let gain = old.gain;
    let want: Vec<f64> = x
        .iter()
        .map(|&x| {
            let v = old.triode.solve(grid + gain * x);
            coupling.tick(&mut state, (plate - v) * old.per_volt)
        })
        .collect();
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst <= residual, "{worst} against {residual}");
}

/// The coupling high-pass has a zero at DC: a constant input leaves the output at its decay, `R^n`
/// of the step, so after the tail it is under the floor of the step's size.
#[test]
fn a_constant_grid_voltage_decays_to_the_rest_output() {
    let mut s = stage(0.0);
    let n = 12 * (FS / (core::f64::consts::TAU * COUPLING_CORNER.get())) as usize;
    let y = run(&mut s, &vec![0.01; n]);
    assert!(y[0].abs() > 0.1 * 0.01, "the step is heard");
    assert!(
        y[n - 1].abs() < 1e-3 * y[0].abs(),
        "{} after {}",
        y[n - 1],
        y[0]
    );
}

/// The coupling capacitor is a first-order high-pass with its corner at 10 Hz (the figure the doc
/// states): a small signal at 10 Hz comes out at `1 / sqrt 2` of its gain at 1 kHz (the analog
/// `(f / fc) / sqrt(1 + (f / fc)^2)` is 0.7071 and 0.99995), within the sampling's warp of the
/// 10 Hz corner at 192 kHz. A corner of 25 Hz reads 0.371.
#[test]
fn the_coupling_corner_is_ten_hertz() {
    let level = |frequency: f64| {
        let mut s = stage(0.0);
        // Seven periods of 10 Hz and the last three measured: past twelve time constants (0.19 s).
        let n = (7.0 * FS / 10.0) as usize;
        let out = run(&mut s, &sine(frequency, 0.001, n));
        let whole = ((3.0 * FS / 10.0) as usize / PERIOD) * PERIOD;
        let from = out.len() - whole;
        amplitude_at(
            &out[from..],
            Hz::new(frequency),
            SampleRate::new(FS).unwrap(),
        )
    };
    let ratio = level(10.0) / level(1_000.0);
    assert!(
        (ratio - core::f64::consts::FRAC_1_SQRT_2).abs() < 0.002,
        "{ratio}"
    );
}

/// The rest bias the doc states, about -1.2 V: the cathode sits at `I_p0 R_k` with the 12AX7 set of
/// Koren's paper (`Kp` 600) and a 1.5 kOhm cathode resistor. A `Kp` of 500 or a resistor of 2.7 kOhm
/// move it out of 1.15 to 1.25 V.
#[test]
fn the_rest_bias_is_about_one_point_two_volts() {
    let grid = Operating::solve().grid;
    assert!((-1.25..=-1.15).contains(&grid), "{grid}");
}

/// The `f32` stage follows the `f64` one: over a loud sine at +30 dB, a grid swing of 31.6 V, the
/// two agree to `2e-5` of the output's peak (measured `8.5e-6`).
#[test]
fn the_f32_stage_follows_the_f64_one() {
    let x = sine(1_000.0, 0.9, 4_800);
    let want = run(&mut stage(30.0), &x);
    let mut narrow = TubeStage::<f32>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
    narrow.retarget(&TubeStageControls {
        drive: TubeDrive::new(Db::new(30.0)).unwrap(),
    });
    narrow.jump_to_target();
    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let (got, result) = testing::run(&[x32], |block| narrow.process(block));
    result.unwrap();
    let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let worst = got[0]
        .iter()
        .zip(&want)
        .fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - w).abs()));
    assert!(worst < 2e-5 * peak, "{} of the peak", worst / peak);
}

/// The ratio of the coupling input to the input peak, `|(V_p0 - V_p) per_volt + x| / |x|`, over
/// drives from -60 to +30 dB and input levels from 1e-6 to 1 of either sign, from the stage's own
/// plate solve, never exceeds the ratio the tail uses: the figure covers the largest plate swing
/// per unit of input at every drive and level.
#[test]
fn the_ratio_covers_the_measured_largest_plate_swing_over_drive_and_level() {
    let s = stage(0.0);
    let ratio = s.input_ratio();
    let operating = Operating::solve();
    let triode = Triode::<f64>::new();
    let rest = triode.solve(operating.grid);
    let mut largest = 0.0f64;
    for drive_db in (-60..=30).step_by(3) {
        let drive = Db::new(f64::from(drive_db)).to_amplitude().get();
        for exponent in -6..=0 {
            for sign in [-1.0, 1.0] {
                let x = sign * 10f64.powi(exponent);
                let v = triode.solve(operating.grid + drive * FULL_SCALE * x);
                let u = (rest - v) * operating.per_volt + x;
                largest = largest.max(u.abs() / x.abs());
            }
        }
    }
    assert!(
        largest <= ratio,
        "measured {largest} over the ratio {ratio}"
    );
    // The figure is a bound and not a loose one: within 5 times the measured swing.
    assert!(ratio <= 5.0 * largest, "ratio {ratio}, measured {largest}");
}

/// At the largest drive the tail covers the worst input of peak 1: the signs of the coupling
/// high-pass's impulse response reversed, in both polarities (the tube inverts and clips
/// asymmetrically), at -60 and -120 dB.
#[test]
fn the_tail_covers_the_worst_input_at_the_largest_drive() {
    use tutti_dsp_fixtures::{assert_tail_covers, ring_longest_input};
    let coupling = FirstOrder::<f64>::dc_blocker(COUPLING_CORNER, rate()).unwrap();
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let mut s = stage(30.0);
        let Tail::Finite(tail) = s.tail(floor) else {
            panic!("a finite tail");
        };
        let tail = tail.get();
        let length = tail;
        let mut state = FirstOrderState::default();
        let h: Vec<f64> = (0..tail + length + 1)
            .map(|n| coupling.tick(&mut state, if n == 0 { 1.0 } else { 0.0 }))
            .collect();
        let worst = ring_longest_input(&h, tail, length);
        for sign in [-1.0, 1.0] {
            let x: Vec<f64> = worst.iter().map(|v| sign * v).collect();
            let mut padded = x.clone();
            padded.resize(2 * length + tail + 400, 0.0);
            s.reset();
            let out = run(&mut s, &padded);
            assert_tail_covers("tube at +30 dB", &x, tail, floor, &[&out]);
        }
    }
}

/// `reset` clears the signal and ends the glide: a stage that ran sound, was reset and skipped is one
/// that ran as many frames of silence and jumped to its target there, bit for bit, wherever in a
/// chunk the reset falls.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x = sine(900.0, 1.0, 400);
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 301)] {
        let moving = || {
            let mut s = stage(0.0);
            s.retarget(&TubeStageControls {
                drive: TubeDrive::new(Db::new(24.0)).unwrap(),
            });
            s
        };
        let mut ran = moving();
        let _ = run(&mut ran, &vec![0.0; sound]);
        ran.jump_to_target(); // the glide ends at the reset, and nothing else
        if skipped > 0 {
            let _ = run(&mut ran, &vec![0.0; skipped]);
        }
        let mut reset = moving();
        let _ = run(&mut reset, &x[..sound]);
        reset.reset();
        reset.advance(Samples::new(skipped));
        let (a, b) = (run(&mut reset, &x), run(&mut ran, &x));
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{sound} {skipped}"
        );
    }
}
