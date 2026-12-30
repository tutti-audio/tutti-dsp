use tutti_test_support::range_contract::{RangeContract, check_range_contract};

extern crate std;

use super::*;
use crate::testing;
use tutti_buffers::{Block, MaxBlock, Planes, PlanesMut};
use tutti_dsp_fir::{Oversampling, OversamplingFactor};
use tutti_units::SampleRate;

const EPS: f64 = f64::EPSILON;

/// The frames a drive takes to arrive: 5 ms at 192 kHz.
const STEPS: usize = 960;

/// A mono stage at saturation `c`, coercivity position `w` and `drive` decibels.
fn stage(c: f64, w: f64, drive: f64) -> Hysteresis<f64> {
    let mut s = Hysteresis::new(
        ChannelCount::MONO,
        HysteresisMaterial {
            saturation: Normalized::new(c).unwrap(),
            coercivity: Normalized::new(w).unwrap(),
        },
        Samples::new(STEPS),
    );
    s.retarget(&HysteresisControls {
        drive: HysteresisDrive::new(Db::new(drive)).unwrap(),
    });
    s.jump_to_target();
    s
}

/// The default material: `c` 0.2 and `w` 0.5 (`k` 400 A/m).
fn default_stage(drive: f64) -> Hysteresis<f64> {
    stage(0.2, 0.5, drive)
}

fn run(s: &mut Hysteresis<f64>, x: &[f64]) -> Vec<f64> {
    let (mut out, result) = testing::run(&[x.to_vec()], |block| s.process(block));
    result.unwrap();
    out.remove(0)
}

/// `periods` periods of a unit sine of `per` samples each.
fn sine(per: usize, periods: usize) -> Vec<f64> {
    (0..per * periods)
        .map(|n| (core::f64::consts::TAU * n as f64 / per as f64).sin())
        .collect()
}

fn amplitude(drive: f64) -> f64 {
    Db::new(drive).to_amplitude().get()
}

// The oracle: the model's equation as written in the module's documentation, with the
// Langevin function from its own series (`2^(2n) B_(2n) / (2n)!` as decimals) and from `tanh`.

const SERIES: [f64; 9] = [
    0.3333333333333333,
    -0.022222222222222223,
    0.0021164021164021165,
    -0.00021164021164021165,
    2.1377799155576935e-05,
    -2.1644042808063972e-06,
    2.1925947851873778e-07,
    -2.2214608789979678e-08,
    2.2507846516808994e-09,
];

/// `L` and `L'` of the oracle: the series below 0.3 (truncation under `1e-18`), `tanh` above.
fn langevin_and_slope(x: f64) -> (f64, f64) {
    if x.abs() < 0.3 {
        let t = x * x;
        let l: f64 = SERIES
            .iter()
            .enumerate()
            .map(|(j, c)| c * x.powi(2 * j as i32 + 1))
            .sum();
        let l1: f64 = SERIES
            .iter()
            .enumerate()
            .map(|(j, c)| c * (2 * j + 1) as f64 * t.powi(j as i32))
            .sum();
        (l, l1)
    } else {
        let th = x.tanh();
        (1.0 / th - 1.0 / x, 1.0 / (x * x) - 1.0 / x.sinh().powi(2))
    }
}

/// The Jiles-Atherton parameters of the oracle in the dimensionless form.
#[derive(Clone, Copy)]
struct Ja {
    alpha: f64,
    kappa: f64,
    c: f64,
}

impl Ja {
    /// The set of the module: `alpha'` from the physical constants, `kappa` at position `w`.
    fn new(c: f64, w: f64) -> Self {
        Self {
            alpha: 1.6e-3 * 1.6e6 / 1_100.0,
            kappa: 400.0 / 1_100.0 * 16f64.powf(2.0 * w - 1.0),
            c,
        }
    }

    /// `chi = dm/dx_e` at `(x_e, m)` going `delta`.
    fn chi(&self, x: f64, m: f64, delta: f64) -> f64 {
        let (l, l1) = langevin_and_slope(x);
        (1.0 - self.c) * (delta * (l - m)).max(0.0) / self.kappa + self.c * l1
    }

    /// The anhysteretic root of `m = L(h + alpha' m)`, by bisection: `L(h + alpha' m) - m` falls
    /// from positive to negative on `-1..1` since `alpha' / 3 < 1`.
    fn anhysteretic(&self, h: f64) -> f64 {
        let (mut lo, mut hi) = (-1.0, 1.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if langevin_and_slope(h + self.alpha * mid).0 > mid {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// `m` after the field moves `h0 -> h1` from `m0`: `dm/dx_e = chi` integrated along
    /// `x_e = h + alpha' m` by the classical Runge-Kutta rule in steps of at most 0.004 (and a
    /// quarter of `kappa`), to the first `x_e` with `x_e - alpha' m = h1`, placed in the last step
    /// by linear interpolation. `chi` is regular everywhere, so this has no pole.
    fn solve(&self, h0: f64, m0: f64, h1: f64) -> f64 {
        if h0 == h1 {
            return m0;
        }
        let delta = (h1 - h0).signum();
        let dx = delta * (self.kappa / 4.0).min(0.004);
        let (mut x, mut m) = (h0 + self.alpha * m0, m0);
        loop {
            let k1 = self.chi(x, m, delta);
            let k2 = self.chi(x + dx / 2.0, m + dx / 2.0 * k1, delta);
            let k3 = self.chi(x + dx / 2.0, m + dx / 2.0 * k2, delta);
            let k4 = self.chi(x + dx, m + dx * k3, delta);
            let next = m + dx / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            let over = delta * (x + dx - self.alpha * next - h1);
            if over >= 0.0 {
                let short = delta * (x - self.alpha * m - h1);
                return m + short / (short - over) * (next - m);
            }
            (x, m) = (x + dx, next);
        }
    }

    /// The path of a field from rest.
    fn path(&self, h: &[f64]) -> Vec<f64> {
        let (mut hp, mut m) = (0.0, 0.0);
        h.iter()
            .map(|&h| {
                m = self.solve(hp, m, h);
                hp = h;
                m
            })
            .collect()
    }
}

/// The unit of the module's `h` per unit of signal at `drive` decibels.
fn field(x: &[f64], drive: f64) -> Vec<f64> {
    x.iter().map(|v| v * amplitude(drive)).collect()
}

/// Where a sampled branch crosses `level`, by linear interpolation of the two samples that
/// straddle it: `h` where `m` is `level` (`of_m`), else `m` where `h` is `level`.
fn crossing(h: &[f64], m: &[f64], level: f64, of_m: bool) -> f64 {
    let (x, y) = if of_m { (h, m) } else { (m, h) };
    for n in 1..x.len() {
        let (a, b) = (y[n - 1] - level, y[n] - level);
        if a * b <= 0.0 && a != b {
            return x[n - 1] + (x[n] - x[n - 1]) * a / (a - b);
        }
    }
    panic!("no crossing of {level}");
}

/// The Langevin function near 0 is its series, to the first term the oracle's partial sum
/// drops (the series alternates, each term smaller than the last by `(x / pi)^2` at most) and
/// the rounding of the sum. Cancellation in the closed forms would show here: `coth x - 1 / x`
/// at `x = 1e-3` loses `eps / x` absolutely, `7e-10` of `L`.
#[test]
fn the_langevin_function_near_zero_is_its_series_to_the_first_dropped_term() {
    for x in [1e-3, 1e-2, 0.1, 0.2, -1e-3, -0.2] {
        let l = langevin::<f64>(x);
        let part: f64 = (0..4).map(|j| SERIES[j] * x.powi(2 * j as i32 + 1)).sum();
        let ax = x.abs();
        let bound = 1.1 * SERIES[4].abs() * ax.powi(9) + 4.0 * EPS * ax;
        assert!((l - part).abs() <= bound, "L({x}): {l} vs {part}");
    }
}

/// At the threshold the series and the closed form are the same function: they differ by the
/// closed form's cancellation, `4 eps / x` of the terms `coth x` and `1 / x` it subtracts.
#[test]
fn the_series_and_the_closed_form_agree_at_the_threshold() {
    let x: f64 = SERIES_BELOW;
    let (a, b) = (langevin_series(x), langevin_closed(x));
    assert!((a - b).abs() <= 4.0 * EPS / x, "L {a} {b}");
    // coth 1 - 1 = 0.3130352854993313 (coth 1 = 1.3130352854993313).
    assert!((langevin::<f64>(1.0) - 0.313_035_285_499_331_3).abs() <= 4.0 * EPS);
}

/// For large `x`, `e^(-2 x)` is gone and `L = 1 - 1 / x`; at an `x` where `e^x` overflows the
/// form is still finite.
#[test]
fn the_langevin_function_saturates_without_overflow() {
    assert!((langevin::<f64>(40.0) - (1.0 - 1.0 / 40.0)).abs() <= EPS);
    assert!((langevin::<f64>(1.0e4) - (1.0 - 1.0e-4)).abs() <= EPS);
}

/// `L` is odd, to the bit, on both sides of the threshold.
#[test]
fn the_langevin_function_is_odd_to_the_bit() {
    for x in [1e-4, 0.1, 0.2499, 0.25, 0.7, 3.0, 50.0] {
        assert_eq!(langevin::<f64>(-x), -langevin::<f64>(x), "{x}");
    }
}

/// The default material (`c` 0.2, `k` 400 A/m) at +12 dB, 2048 samples a period for two periods,
/// against the fine reference along `x_e`: every sample is within `LOOP_ERROR` of it, and the
/// major loop's remanence (`m` where `h = 0` on the descending branch) and coercivity (`h` where
/// `m = 0`), read from the digital samples and from the reference by the same interpolation,
/// differ by at most that (the coercivity by that over the slope at the crossing).
#[test]
fn the_major_loops_remanence_and_coercivity_match_the_reference() {
    const LOOP_ERROR: f64 = 1e-4;
    let (per, periods, drive) = (2_048, 2, 12.0);
    let ja = Ja::new(0.2, 0.5);
    let x = sine(per, periods);
    let h = field(&x, drive);
    let truth = ja.path(&h);
    let y = run(&mut default_stage(drive), &x);
    for (n, (y, t)) in y.iter().zip(&truth).enumerate() {
        assert!((y - t).abs() <= LOOP_ERROR, "{n}: {y} vs {t}");
    }
    // The descending branch of the last period: from its peak (a quarter in) to its trough.
    let last = per * (periods - 1);
    let branch = last + per / 4..last + 3 * per / 4 + 1;
    let (hb, mb, tb) = (
        &h[branch.clone()],
        &y[branch.clone()],
        &truth[branch.clone()],
    );
    let remanence_digital = crossing(hb, mb, 0.0, false);
    let remanence_truth = crossing(hb, tb, 0.0, false);
    let coercivity_digital = crossing(hb, mb, 0.0, true);
    let coercivity_truth = crossing(hb, tb, 0.0, true);
    assert!(
        remanence_truth > 0.3 && coercivity_truth < -0.3,
        "a loop: {remanence_truth}, {coercivity_truth}"
    );
    assert!(
        (remanence_digital - remanence_truth).abs() <= LOOP_ERROR,
        "remanence {remanence_digital} vs {remanence_truth}"
    );
    // `dm/dh = chi / (1 - alpha' chi)` at `m = 0`, going down.
    let chi = ja.chi(coercivity_truth, 0.0, -1.0);
    let slope = chi / (1.0 - ja.alpha * chi);
    assert!(
        (coercivity_digital - coercivity_truth).abs() <= LOOP_ERROR / slope,
        "coercivity {coercivity_digital} vs {coercivity_truth}"
    );
}

/// With the loss at its lowest (`k = 400 / 16` A/m) the path follows the anhysteretic curve
/// `m = L(h + alpha' m)` (its root by bisection: `L(h + alpha' m) - m` falls from positive to
/// negative on `-1..1` since `alpha' / 3 < 1`) with a lag. Tracking the curve is `dm/dh = m_an'`,
/// where `chi = (1 - c) q / kappa + c L'(x_e) = L'(x_an)` for the pull `q`, so
/// `q = kappa L'(x_an)` to the order `kappa` (`L'(x_e)` differs from `L'(x_an)` by `alpha' L''`
/// times the lag), and `m - m_an = -q / (1 - alpha' L~')`, `L~'` the mean of `L'` between the
/// two. The lag is largest at `x_an = 0`, `L' = 1/3`: `kappa / 3 / (1 - alpha' / 3)`, and the
/// corrections are of relative order `kappa`, bounded here by `1.5 kappa`.
#[test]
fn with_the_loss_at_its_lowest_the_path_follows_the_anhysteretic_curve_by_the_pinning_lag() {
    let (per, drive) = (2_048, 12.0);
    let ja = Ja::new(0.2, 0.0);
    let x = sine(per, 2);
    let h = field(&x, drive);
    let y = run(&mut stage(0.2, 0.0, drive), &x);
    let mut worst = 0.0f64;
    for n in 0..y.len() {
        let (mut lo, mut hi) = (-1.0, 1.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if langevin_and_slope(h[n] + ja.alpha * mid).0 - mid > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        worst = worst.max((y[n] - 0.5 * (lo + hi)).abs());
    }
    let lag = ja.kappa / 3.0 / (1.0 - ja.alpha / 3.0);
    assert!(
        (worst - lag).abs() <= 1.5 * ja.kappa * lag,
        "{worst:e} vs {lag:e}"
    );
}

/// The map from the state at the start of a period to its end contracts along the loop (the
/// pull's slope `-(1 - c)(1 - alpha' L') / (kappa D^2)` is at most `-0.49` a unit of `h` over
/// the 7 units of a half period, and `1 / D^2` is above 1), so the first period, which starts
/// on the virgin curve, ends far from where it started and every later period ends at the
/// loop's own start to the rounding: `16 eps`.
#[test]
fn after_the_first_period_the_loop_is_closed_to_the_rounding() {
    let per = 2_048;
    for (c, w) in [(0.2, 0.5), (0.0, 0.0), (0.6, 0.25)] {
        let mut x = sine(per, 4);
        x.push(0.0);
        let y = run(&mut stage(c, w, 12.0), &x);
        assert!(
            (y[per] - y[0]).abs() > 0.01,
            "the first period is not closed: {c} {w}"
        );
        for k in 2..4 {
            assert!(
                (y[k * per] - y[(k - 1) * per]).abs() <= 16.0 * EPS,
                "{c} {w} period {k}: {:e}",
                y[k * per] - y[(k - 1) * per]
            );
        }
    }
}

/// The set is odd in the field (`L` is odd, `L'` even, and the pull `delta (L - m)` is even
/// under `(h, m, delta) -> -(h, m, delta)`), and every step of the solve respects it, so a
/// negated input gives exactly the negated output, bit for bit, over two tones that reverse
/// the field at 40 different amplitudes.
#[test]
fn a_negated_input_gives_the_negated_output_bit_for_bit() {
    let x: Vec<f64> = sine(500, 20)
        .iter()
        .zip(sine(137, 73))
        .map(|(a, b)| 0.8 * a + 0.5 * b)
        .collect();
    let negated: Vec<f64> = x.iter().map(|v| -v).collect();
    for (c, w) in [(0.2, 0.5), (0.0, 0.0), (1.0, 1.0)] {
        let y = run(&mut stage(c, w, 18.0), &x);
        let z = run(&mut stage(c, w, 18.0), &negated);
        assert!(y.iter().zip(&z).all(|(a, b)| *a == -*b), "{c} {w}");
        assert!(y.iter().any(|v| v.abs() > 0.5), "the signal is there");
    }
}

/// The materials the error and the order of the path are read over: the default, the softest
/// and the hardest, no and nearly no reversible part.
const MATERIALS: [(f64, f64); 6] = [
    (0.2, 0.5),
    (0.0, 0.0),
    (0.2, 0.25),
    (0.0, 0.5),
    (0.2, 1.0),
    (0.6, 0.5),
];

/// Signals whose field turns and jumps: a 440 Hz and a 7 kHz sine at 48 kHz, uniform noise, a
/// square and a swing of 2 at every sample.
fn turning_signals(frames: usize) -> Vec<Vec<f64>> {
    let tone = |hz: f64| -> Vec<f64> {
        (0..frames)
            .map(|n| (core::f64::consts::TAU * hz * n as f64 / 48_000.0).sin())
            .collect()
    };
    vec![
        tone(440.0),
        tone(7_000.0),
        tutti_dsp_fixtures::noise(frames, 3),
        (0..frames)
            .map(|n| if n / 25 % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
        (0..frames)
            .map(|n| if n % 2 == 0 { 2.0 } else { -2.0 })
            .collect(),
    ]
}

/// The path is within `ERROR` of the fine reference along `x_e`, over `MATERIALS` and
/// `turning_signals` at +12 and +18 dB: 0.6 of it was the largest measured, on the noise.
#[test]
fn the_path_is_within_the_stated_error_of_the_fine_reference() {
    const ERROR: f64 = 1e-3;
    let mut worst = 0.0f64;
    for (c, w) in MATERIALS {
        let ja = Ja::new(c, w);
        for drive in [12.0, 18.0] {
            for (k, x) in turning_signals(160).iter().enumerate() {
                let y = run(&mut stage(c, w, drive), x);
                let truth = ja.path(&field(x, drive));
                for (n, (y, t)) in y.iter().zip(&truth).enumerate() {
                    let error = (y - t).abs();
                    assert!(
                        error <= ERROR,
                        "c {c} w {w} {drive} dB signal {k} sample {n}: {y} vs {t}"
                    );
                    worst = worst.max(error);
                }
            }
        }
    }
    assert!(worst > ERROR / 10.0, "the bound says something: {worst:e}");
}

/// The magnetization moves the way the field moves or not at all, to the bit; and from short of
/// the anhysteretic root `m* = L(h + alpha' m*)` of the new field it does not pass it, to the
/// error the crossing is placed with.
#[test]
fn the_magnetization_follows_the_field_and_does_not_pass_the_anhysteretic_curve() {
    const PAST: f64 = 1e-6;
    for (c, w) in MATERIALS.into_iter().chain([(1.0, 0.5), (0.0, 1.0)]) {
        let ja = Ja::new(c, w);
        for drive in [-24.0, 0.0, 12.0, 18.0] {
            for (k, x) in turning_signals(600).iter().enumerate() {
                let y = run(&mut stage(c, w, drive), x);
                let h = field(x, drive);
                let (mut hp, mut mp) = (0.0, 0.0);
                for (n, (&h, &m)) in h.iter().zip(&y).enumerate() {
                    let at = || format!("c {c} w {w} {drive} dB signal {k} sample {n}");
                    if h == hp {
                        assert_eq!(m, mp, "{}", at());
                    } else {
                        let way = (h - hp).signum();
                        assert!(way * (m - mp) >= 0.0, "{}: {mp} -> {m}", at());
                        let root = ja.anhysteretic(h);
                        if way * (mp - ja.anhysteretic(hp)) <= 0.0 {
                            assert!(way * (m - root) <= PAST, "{}: {m} past {root}", at());
                        }
                    }
                    (hp, mp) = (h, m);
                }
            }
        }
    }
}

/// The march of a sample ends within `MAX_STEPS` steps for a field of any size: from one end of
/// `REACH` to the other the rule takes at most `MAX_STEPS - 2`, from past `REACH` one step comes
/// back within it, and going on outward one step passes any field.
#[test]
fn the_march_of_a_sample_takes_a_bounded_number_of_steps() {
    for direction in [1.0f64, -1.0] {
        for from in [REACH, 19.3, 7.0, 1.25, 1.2, 0.3, 0.05, 0.0] {
            let mut x = -direction * from;
            let mut steps = 0;
            while x * direction <= REACH {
                let step = Model::step_length(x, direction);
                assert!(step >= BASE_STEP, "{x}: {step}");
                x += direction * step;
                steps += 1;
                assert!(steps <= MAX_STEPS - 2, "from {from}");
            }
        }
        for size in [20.5, 1.0e3, 1.0e30, f64::MAX] {
            let x = -direction * size;
            let back = x + direction * Model::step_length(x, direction);
            assert!(back.abs() <= REACH, "{size}: {back}");
            assert_eq!(Model::step_length(-x, direction), f64::MAX);
        }
    }
}

/// A field of any finite size, and a swing between two of them, ends at the saturation, and an
/// input of the loudest drive is within `REACH`.
#[test]
fn a_field_of_any_size_reaches_the_saturation() {
    for size in [8.0, 1.0e3, 1.0e30, 1.0e300] {
        for (c, w) in [(0.2, 0.5), (0.0, 0.0), (1.0, 0.5)] {
            let x = [size, -size, -size, size];
            let y = run(&mut stage(c, w, 0.0), &x);
            assert!(y[0] > 0.85 && y[0] <= 1.0, "{size:e} c {c}: {y:?}");
            assert!(y[1] < -0.85 && y[1] >= -1.0, "{size:e} c {c}: {y:?}");
            assert_eq!(y[1], y[2]);
            assert!(y[3] > 0.85 && y[3] <= 1.0, "{size:e} c {c}: {y:?}");
        }
    }
    assert!(2.0 * amplitude(18.0) + 1.6e-3 * 1.6e6 / 1_100.0 < REACH);
}

/// A move of the whole field from `-8` to `+8` in one sample is marched to the model's saturated
/// value (`m` between 0.85 and 1).
#[test]
fn a_full_scale_jump_reaches_the_saturated_magnetization() {
    let mut s = default_stage(18.0);
    let hi = 8.0 / amplitude(18.0);
    let y = run(&mut s, &[-hi, hi, hi, -hi]);
    assert!(y[0] < -0.85 && y[0] > -1.0, "{:?}", y);
    assert!(y[1] > 0.85 && y[1] < 1.0, "{:?}", y);
    assert_eq!(
        y[1], y[2],
        "a field that does not move leaves m where it is"
    );
    assert!(y[3] < -0.85 && y[3] > -1.0, "{:?}", y);
}

/// The material keeps its remanence: after a loop ends where `h = 0` and the signal stops, the
/// output holds the magnetization it was left at, to the bit, and it is not 0.
#[test]
fn the_output_holds_the_remanence_after_the_input_stops() {
    let mut x = sine(2_048, 2);
    // The last sample of the second period is 0 on its way up from the trough.
    x.extend(core::iter::repeat_n(0.0, 3_000));
    let y = run(&mut default_stage(12.0), &x);
    let remanence = y[y.len() - 1];
    assert!(remanence.abs() > 0.3, "the remanence: {remanence}");
    assert!(y[2 * 2_048..].iter().all(|v| *v == remanence));
}

/// `reset` demagnetizes: a loop after it is the loop of a fresh stage, to the bit.
#[test]
fn a_reset_stage_renders_as_a_fresh_one() {
    let x = sine(256, 6);
    let mut s = default_stage(12.0);
    let _ = run(&mut s, &sine(100, 3));
    s.reset();
    let y = run(&mut s, &x);
    assert_eq!(y, run(&mut default_stage(12.0), &x));
}

/// **The drive runs from -24 dB to +18 dB**, the range the type accepts:
/// both ends are valid, and a value past either, or not a number, is refused.
#[test]
fn a_drive_takes_exactly_the_documented_range() {
    check_range_contract(&RangeContract {
        new: HysteresisDrive::new,
        get: HysteresisDrive::get,
        valid: &[Db::new(-24.0), Db::new(12.0), Db::new(18.0)],
        invalid: &[
            Db::new(-24.001),
            Db::new(18.001),
            Db::new(f64::NAN),
            Db::new(f64::INFINITY),
            Db::new(f64::NEG_INFINITY),
        ],
    });
}

/// A live drive value is clamped to the range: past an end it reads that end, a NaN reads the
/// default, and a value in range reads as itself.
#[test]
fn a_live_drive_is_clamped_in_the_range() {
    let clamped = |db: f64| HysteresisDrive::clamped(Db::new(db)).get().get();
    assert_eq!(clamped(1.0e9), 18.0);
    assert_eq!(clamped(f64::INFINITY), 18.0);
    assert_eq!(clamped(-1.0e9), -24.0);
    assert_eq!(clamped(f64::NEG_INFINITY), -24.0);
    assert_eq!(clamped(f64::NAN), 12.0);
    assert_eq!(clamped(-17.5), -17.5);
}

#[test]
fn a_block_of_another_width_is_refused_before_a_sample_is_touched() {
    let mut s = Hysteresis::<f64>::new(
        ChannelCount::STEREO,
        HysteresisMaterial::default(),
        Samples::new(STEPS),
    );
    let (out, result) = testing::run(&[vec![0.5f64; 4]], |block| s.process(block));
    assert!(
        matches!(result, Err(BlockMismatch::Input { .. })),
        "{result:?}"
    );
    assert_eq!(out[0], [0.0; 4]);
}

/// The area `-integral m dh` of the loop of the last of three periods of a sine at `drive` decibels
/// through the material of saturation `c` and coercivity position `w`, in the units of the
/// model (`h` in `a`, `m` in `M_s`), by the trapezoid rule over the samples.
fn loop_area(c: f64, w: f64, drive: f64) -> f64 {
    let per = 2_048;
    let x = sine(per, 3);
    let y = run(&mut stage(c, w, drive), &x);
    let h = field(&x, drive);
    // The field rises on the lower branch and falls on the upper one, so `integral m dh` runs
    // negative and the area is its negation.
    -(2 * per..3 * per)
        .map(|n| 0.5 * (y[n] + y[n - 1]) * (h[n] - h[n - 1]))
        .sum::<f64>()
}

/// With `c = 1` the whole magnetization is the reversible part: `chi = L'(x_e)` is the slope of the
/// anhysteretic curve `m = L(h + alpha' m)` whatever the direction, so the path is that curve, the
/// two branches of a loop are one and the loop has no area. The error of the crossing is far under the bound here
/// (the field moves under `0.0125` a sample), so the loop's area is under `2e-4` of its box `4 h_max`, and the
/// `c = 0.2` loop of the default material, whose pinning opens it, is over 50 times that.
#[test]
fn with_all_of_the_magnetization_reversible_the_loop_has_no_area() {
    let drive = 12.0;
    let box_area = 4.0 * amplitude(drive);
    let closed_loop = loop_area(1.0, 0.5, drive);
    assert!(closed_loop.abs() < 2e-4 * box_area, "{closed_loop:e}");
    let open_loop = loop_area(0.2, 0.5, drive);
    assert!(
        open_loop > 50.0 * closed_loop.abs(),
        "{open_loop} against {closed_loop:e}"
    );
    // The path is the anhysteretic curve: `m = L(h + alpha' m)`, to the step's error.
    let ja = Ja::new(1.0, 0.5);
    let x = sine(2_048, 2);
    let y = run(&mut stage(1.0, 0.5, drive), &x);
    let h = field(&x, drive);
    for n in 2_048..4_096 {
        let m = y[n];
        let (l, _) = langevin_and_slope(h[n] + ja.alpha * m);
        assert!((m - l).abs() < 1e-4, "{n}: m {m} against L {l}");
    }
}

/// The loop's area is the energy lost in a cycle: it opens as the pinning `k` grows (until the
/// pinning is so large that the field no longer reaches saturation: at +12 dB the position 1 is a
/// minor loop of a smaller area) and closes as more of the magnetization is reversible, and it is
/// bounded by the box `4 h_max` the loop sits in (`|m| < 1`). Over the coercivity positions 0 to
/// 0.75 and `c` from 0 to 0.8 at +12 dB, and the minor loop at position 1.
#[test]
fn the_loop_area_grows_with_the_pinning_and_falls_with_reversibility() {
    let drive = 12.0;
    let box_area = 4.0 * amplitude(drive);
    let by_pinning: Vec<f64> = [0.0, 0.25, 0.5, 0.75]
        .iter()
        .map(|&w| loop_area(0.2, w, drive))
        .collect();
    assert!(by_pinning.windows(2).all(|p| p[1] > p[0]), "{by_pinning:?}");
    let by_reversibility: Vec<f64> = [0.0, 0.2, 0.5, 0.8]
        .iter()
        .map(|&c| loop_area(c, 0.5, drive))
        .collect();
    assert!(
        by_reversibility.windows(2).all(|p| p[1] < p[0]),
        "{by_reversibility:?}"
    );
    assert!(loop_area(0.2, 1.0, drive) < by_pinning[3], "the minor loop");
    for area in by_pinning.iter().chain(&by_reversibility) {
        assert!(
            *area > 0.0 && *area < box_area,
            "{area} in a box of {box_area}"
        );
    }
}

/// A NaN, an infinity or a negative infinity inside a block is passed on in that block and
/// forgotten after it: a block of zeros after it is a fresh stage's, bit for bit.
#[test]
fn a_non_finite_input_does_not_latch() {
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = default_stage(12.0);
        let mut x = sine(64, 2);
        x[20] = poison;
        let heard = run(&mut s, &x);
        assert!(heard[20..].iter().any(|v| !v.is_finite()), "{poison}");
        let zeros = vec![0.0; 256];
        let after = run(&mut s, &zeros);
        let fresh = run(&mut default_stage(12.0), &zeros);
        assert!(
            after
                .iter()
                .zip(&fresh)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "after {poison}"
        );
    }
}

/// The render does not depend on where blocks fall: a drive in flight gives the same bits cut at
/// 1, 7, 16 and 100 frames.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let x = sine(300, 2);
    let render = |cuts: usize| {
        let mut s = default_stage(-6.0);
        s.retarget(&HysteresisControls {
            drive: HysteresisDrive::new(Db::new(15.0)).unwrap(),
        });
        x.chunks(cuts)
            .flat_map(|piece| run(&mut s, piece))
            .collect::<Vec<f64>>()
    };
    let whole = render(600);
    for cuts in [1, 7, 16, 100] {
        let cut = render(cuts);
        assert!(
            whole
                .iter()
                .zip(&cut)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "cut {cuts}"
        );
    }
}

/// The tail is unbounded at every floor, because the remanence never decays: after a drive that
/// leaves the material magnetized, a second of silence returns the same bits, so no floor is
/// reached; and the latency is none.
#[test]
fn the_remanence_makes_the_tail_unbounded_at_every_floor() {
    let mut s = stage(0.3, 0.5, 6.0);
    for floor in [-20.0, -60.0, -120.0, -300.0] {
        assert_eq!(s.tail(Db::new(floor)), Tail::Unbounded);
    }
    assert_eq!(s.latency(), Latency::ZERO);
    let drive: Vec<f64> = (0..2_000)
        .map(|n| {
            0.9 * (core::f64::consts::TAU * 1_000.0 * f64::from(n) / 192_000.0).sin()
                * (-f64::from(n) / 700.0).exp()
        })
        .collect();
    run(&mut s, &drive);
    let silence = run(&mut s, &vec![0.0; 192_000]);
    let first = silence[0];
    assert!(
        first.abs() > 1e-3,
        "the material is left magnetized: {first}"
    );
    assert!(
        silence.iter().all(|y| y.to_bits() == first.to_bits()),
        "the remanence does not move"
    );
}

/// The `f32` stage follows the `f64` one: over a loud sine at +18 dB the two agree to `1e-6` of the
/// output's peak (measured `3.2e-7`).
#[test]
fn the_f32_stage_follows_the_f64_one() {
    let x: Vec<f64> = (0..4_800)
        .map(|n| 0.9 * (core::f64::consts::TAU * 1_000.0 * n as f64 / 192_000.0).sin())
        .collect();
    let (want, _) = testing::run(std::slice::from_ref(&x), |block| {
        default_stage(18.0).process(block)
    });
    let mut narrow = Hysteresis::<f32>::new(
        ChannelCount::MONO,
        HysteresisMaterial::default(),
        Samples::new(STEPS),
    );
    narrow.retarget(&HysteresisControls {
        drive: HysteresisDrive::new(Db::new(18.0)).unwrap(),
    });
    narrow.jump_to_target();
    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let (got, result) = testing::run(&[x32], |block| narrow.process(block));
    result.unwrap();
    let peak = want[0].iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let worst = got[0]
        .iter()
        .zip(&want[0])
        .fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - w).abs()));
    assert!(worst < 1e-6 * peak, "{} of the peak", worst / peak);
}

/// `reset` clears the signal and ends the glide: a material that ran sound, was reset and skipped is one
/// that ran as many frames of silence and jumped to its target there, bit for bit, wherever in a
/// chunk the reset falls.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x = sine(100, 4);
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 301)] {
        let moving = || {
            let mut s = default_stage(0.0);
            s.retarget(&HysteresisControls {
                drive: HysteresisDrive::new(Db::new(12.0)).unwrap(),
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

/// Ordinary full-scale signals at 48 kHz: sines at 50 Hz, 440 Hz, 7 kHz and 15 kHz, uniform noise
/// and a square.
fn full_scale_signals() -> Vec<Vec<f64>> {
    let tone = |hz: f64| -> Vec<f64> {
        (0..1_200)
            .map(|n| (core::f64::consts::TAU * hz * f64::from(n) / 48_000.0).sin())
            .collect()
    };
    vec![
        tone(50.0),
        tone(440.0),
        tone(7_000.0),
        tone(15_000.0),
        tutti_dsp_fixtures::noise(1_200, 3),
        (0..1_200)
            .map(|n| if n / 50 % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    ]
}

/// Every output of every corner of the material and the drive, over `full_scale_signals`, is at
/// most at the saturation.
fn every_corner_stays_within_the_saturation<F: Float>() {
    let signals: Vec<Vec<F>> = full_scale_signals()
        .iter()
        .map(|x| x.iter().map(|&v| F::from_design(v)).collect())
        .collect();
    for c in [0.0, 0.2, 1.0] {
        for w in [0.0, 0.25, 0.5, 1.0] {
            for drive in [
                HysteresisDrive::MIN,
                HysteresisDrive::DEFAULT,
                HysteresisDrive::MAX,
            ] {
                for (k, x) in signals.iter().enumerate() {
                    let mut s = Hysteresis::<F>::new(
                        ChannelCount::MONO,
                        HysteresisMaterial {
                            saturation: Normalized::new(c).unwrap(),
                            coercivity: Normalized::new(w).unwrap(),
                        },
                        Samples::new(STEPS),
                    );
                    s.retarget(&HysteresisControls { drive });
                    s.jump_to_target();
                    let (out, result) =
                        testing::run(core::slice::from_ref(x), |block| s.process(block));
                    result.unwrap();
                    let outside = out[0].iter().find(|v| v.is_nan() || v.abs() > F::ONE);
                    assert_eq!(
                        outside, None,
                        "saturation {c}, coercivity {w}, {drive:?}, signal {k}"
                    );
                }
            }
        }
    }
}

#[test]
fn every_corner_of_the_material_stays_within_the_saturation_in_f64() {
    every_corner_stays_within_the_saturation::<f64>();
}

#[test]
fn every_corner_of_the_material_stays_within_the_saturation_in_f32() {
    every_corner_stays_within_the_saturation::<f32>();
}

/// A field that creeps by steps near the float's spacing, up to a level and back down, where the
/// rounding of a step is as large as its move: the magnetization still follows it, to the bit.
#[test]
fn a_creeping_field_never_moves_the_magnetization_backward() {
    let creep: Vec<f32> = [0.05f32, 0.3, 0.9, -0.6, 1.5]
        .iter()
        .flat_map(|&level| {
            (0..200i16)
                .chain((0..200).rev())
                .map(move |k| level + f32::from(k) * level * f32::EPSILON)
        })
        .collect();
    for (c, w) in MATERIALS.into_iter().chain([(1.0, 0.5)]) {
        let mut s = Hysteresis::<f32>::new(
            ChannelCount::MONO,
            HysteresisMaterial {
                saturation: Normalized::new(c).unwrap(),
                coercivity: Normalized::new(w).unwrap(),
            },
            Samples::new(STEPS),
        );
        let (y, result) = testing::run(core::slice::from_ref(&creep), |block| s.process(block));
        result.unwrap();
        for n in 1..creep.len() {
            let moved = y[0][n] - y[0][n - 1];
            let way = creep[n] - creep[n - 1];
            assert!(
                way * moved >= 0.0 && (way != 0.0 || moved == 0.0),
                "c {c} w {w} sample {n}: {} -> {}",
                y[0][n - 1],
                y[0][n]
            );
        }
    }
}

/// Fields one to three times the smallest normal of `F` apart, from a magnetization of 0, of that
/// size and well inside the curve. Their differences are below the smallest normal, so under
/// flush-to-zero a move between two different fields measures 0.
fn assert_the_smallest_normal_fields_are_solved<F: Float>(least: f64) {
    let model = Model::<F>::new(Normalized::new(0.2).unwrap(), Normalized::new(0.5).unwrap());
    let times = |i: u8| F::from_design(least * (1.0 + f64::from(i) * 0.05));
    let mags = [0.0, least, -least, 0.3, -0.3].map(F::from_design);
    for i in 0..40u8 {
        for j in 0..40u8 {
            for (before, after) in [
                (times(i), times(j)),
                (-times(i), -times(j)),
                (times(i), -times(j)),
            ] {
                for m_p in mags {
                    let m = model.advance(before, m_p, after);
                    let moved_with_the_field = if after > before {
                        m >= m_p
                    } else if after < before {
                        m <= m_p
                    } else {
                        m == m_p
                    };
                    assert!(
                        m.is_finite() && moved_with_the_field,
                        "h {before:?} -> {after:?}, m {m_p:?} -> {m:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn fields_at_the_smallest_normal_are_solved_with_and_without_flush_to_zero() {
    let (single, double) = (f64::from(f32::MIN_POSITIVE), f64::MIN_POSITIVE);
    assert_the_smallest_normal_fields_are_solved::<f32>(single);
    assert_the_smallest_normal_fields_are_solved::<f64>(double);
    flush_denormals::with_no_denormals(|| {
        assert_the_smallest_normal_fields_are_solved::<f32>(single);
        assert_the_smallest_normal_fields_are_solved::<f64>(double);
    });
}

/// A sine and noise whose envelope grows exponentially from `10^-45`, about the smallest
/// subnormal of `f32`, to 1 and falls back, rendered under flush-to-zero as a graph renders it.
#[test]
fn a_signal_fading_in_from_nothing_and_out_again_stays_finite() {
    let rise = 24_000u32;
    let frames = 2 * rise as usize;
    let sine: Vec<f64> = (0..frames)
        .map(|n| <f64 as Real>::sin(core::f64::consts::TAU * 440.0 * n as f64 / 48_000.0))
        .collect();
    for signal in [sine, tutti_dsp_fixtures::noise(frames, 3)] {
        let fade: Vec<f32> = (0..rise)
            .chain((0..rise).rev())
            .zip(&signal)
            .map(|(k, &v)| {
                let decades = -45.0 + 45.0 * f64::from(k) / f64::from(rise - 1);
                (<f64 as Real>::powf(10.0, decades) * v) as f32
            })
            .collect();
        let mut stage = Hysteresis::<f32>::new(
            ChannelCount::MONO,
            HysteresisMaterial::default(),
            Samples::new(frames),
        );
        let (y, result) = flush_denormals::with_no_denormals(|| {
            testing::run(core::slice::from_ref(&fade), |block| stage.process(block))
        });
        result.unwrap();
        if let Some((n, &v)) = y[0].iter().enumerate().find(|(_, v)| !v.is_finite()) {
            panic!("sample {n}: {v}");
        }
    }
}

/// The response of a fresh stage at the default drive to an impulse of `level`, over `level`:
/// through an 8x oversampler, or plain.
fn impulse_over_level<F: Float>(level: f64, oversampled: bool) -> Vec<f64> {
    const FRAMES: usize = 4_000;
    let mut x = vec![F::ZERO; FRAMES];
    x[0] = F::from_design(level);
    let mut y = vec![F::ZERO; FRAMES];
    let mut stage = Hysteresis::<F>::new(
        ChannelCount::MONO,
        HysteresisMaterial::default(),
        Samples::new(STEPS),
    );
    if oversampled {
        let plan = Oversampling::new(OversamplingFactor::X8)
            .plan(SampleRate::HZ_48000)
            .unwrap();
        let block = MaxBlock::new(Samples::new(FRAMES)).unwrap();
        let mut os = plan.oversampler::<F>(ChannelCount::MONO, block);
        os.upsample(&Planes::mono(&x)).unwrap();
        let (up, mut processed) = os.oversampled();
        stage
            .process(&mut Block::new(up, processed.reborrow()).unwrap())
            .unwrap();
        os.downsample(&mut PlanesMut::mono(&mut y)).unwrap();
    } else {
        let input = Planes::mono(&x);
        let output = PlanesMut::mono(&mut y);
        stage
            .process(&mut Block::new(input, output).unwrap())
            .unwrap();
    }
    y.iter().map(|&v| v.into() / level).collect()
}

/// A small signal is linear in `f32` as in `f64`: the response to an impulse over its level,
/// the remanence it leaves included, agrees with `f64` to `1e-6` (the oversampler's own `f32`
/// rounding is `2e-7`), from `1e-4` down to `1e-24`, where a product of two small numbers is
/// under the range of `f32`.
#[test]
fn a_small_impulse_leaves_in_f32_what_it_leaves_in_f64() {
    for level in [1e-4, 1e-6, 1e-8, 1e-24] {
        for oversampled in [false, true] {
            let narrow = impulse_over_level::<f32>(level, oversampled);
            let wide = impulse_over_level::<f64>(level, oversampled);
            for (n, (narrow, wide)) in narrow.iter().zip(&wide).enumerate() {
                assert!(
                    (narrow - wide).abs() <= 1e-6,
                    "{level:e}, oversampled {oversampled}, frame {n}: {narrow} against {wide}"
                );
            }
        }
    }
}
