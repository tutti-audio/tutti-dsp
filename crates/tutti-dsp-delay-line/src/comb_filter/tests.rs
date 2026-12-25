use super::*;
use crate::{AllPassFilter, AllPassForm, echo_train_to_input};
use core::f64::consts::TAU;
use tutti_dsp_fixtures::{
    assert_close, assert_tail_covers, assert_tail_covers_worst_input, dtft_magnitude, impulse,
    wide_signal,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::AllPassCoefficient;
use tutti_units::Db;

fn non_zero(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn bipolar(g: f64) -> Bipolar {
    Bipolar::new(g).unwrap()
}

fn coefficient(g: f64) -> AllPassCoefficient {
    AllPassCoefficient::new(g).unwrap()
}

/// The impulse response of `filter`, `len` frames long.
fn response(mut filter: CombFilter<f64>, len: usize) -> Vec<f64> {
    let mut h = impulse::<f64>(len);
    filter.process(&mut h);
    h
}

fn comb(form: CombForm, delay: usize, gain: f64, len: usize) -> Vec<f64> {
    response(CombFilter::new(form, non_zero(delay), bipolar(gain)), len)
}

/// A feedback comb of `D` frames and gain `g` has `H(z) = z^-D / (1 - g z^-D)`, so
/// `|H(w)| = 1 / sqrt(1 - 2 g cos(D w) + g^2)` (PASP, "Feedback Comb Filters"): `1 / (1 - g)` at
/// the multiples of `fs / D` and `1 / (1 + g)` halfway between, and the closed form at any other
/// frequency. The response is cut where `g^k` is below 1e-30.
#[test]
fn a_feedback_comb_has_the_magnitude_one_over_the_distance_to_g() {
    let (d, g) = (12usize, 0.8);
    let h = comb(CombForm::Feedback, d, g, 400 * d);
    for k in 0..=6 {
        let peak = dtft_magnitude(&h, TAU * f64::from(k) / d as f64);
        assert!((peak - 1.0 / (1.0 - g)).abs() < 1e-9, "peak {k}: {peak}");
        let trough = dtft_magnitude(&h, TAU * (f64::from(k) + 0.5) / d as f64);
        assert!(
            (trough - 1.0 / (1.0 + g)).abs() < 1e-9,
            "trough {k}: {trough}"
        );
    }
    for w in [0.013, 0.4, 1.0, 2.2, 3.0] {
        let want = 1.0 / (1.0 - 2.0 * g * (d as f64 * w).cos() + g * g).sqrt();
        assert!((dtft_magnitude(&h, w) - want).abs() < 1e-9, "w = {w}");
    }
}

/// A feedforward comb `1 + g z^-D` has `|H| = sqrt(1 + 2 g cos(D w) + g^2)`: `1 + g` at the
/// multiples of `fs / D` and `1 - g` at the odd multiples of `fs / 2D`, which swap for a negative
/// gain.
#[test]
fn a_feedforward_comb_has_the_magnitude_of_one_plus_g_times_a_delay() {
    let d = 10usize;
    for g in [0.9, -0.5] {
        let h = comb(CombForm::Feedforward, d, g, d + 1);
        for k in 0..=4 {
            let odd = dtft_magnitude(&h, TAU * f64::from(2 * k + 1) / (2 * d) as f64);
            assert!((odd - (1.0 - g)).abs() < 1e-12, "g {g}, odd {k}: {odd}");
            let even = dtft_magnitude(&h, TAU * f64::from(k) / d as f64);
            assert!((even - (1.0 + g)).abs() < 1e-12, "g {g}, even {k}: {even}");
        }
        for w in [0.013, 0.4, 1.0, 2.2, 3.0] {
            let want = (1.0 + 2.0 * g * (d as f64 * w).cos() + g * g).sqrt();
            assert!(
                (dtft_magnitude(&h, w) - want).abs() < 1e-12,
                "g {g}, w = {w}"
            );
        }
    }
}

/// The impulse responses are the difference equations' taps: the feedforward comb is 1 at frame
/// 0 and `g` at `D`; the feedback comb is `g^(k-1)` at `k D` for `k >= 1` and zero elsewhere.
#[test]
fn the_comb_impulse_responses_are_the_difference_equations_taps() {
    let ff = comb(CombForm::Feedforward, 5, 0.5, 40);
    for (n, &y) in ff.iter().enumerate() {
        let want = match n {
            0 => 1.0,
            5 => 0.5,
            _ => 0.0,
        };
        assert_eq!(y, want, "feedforward frame {n}");
    }
    let fb = comb(CombForm::Feedback, 5, 0.5, 40);
    for (n, &y) in fb.iter().enumerate() {
        let want = if n >= 5 && n % 5 == 0 {
            0.5f64.powi((n / 5) as i32 - 1)
        } else {
            0.0
        };
        assert_eq!(y, want, "feedback frame {n}");
    }
}

/// A feedback comb falls 60 dB in `-3 D / log10 g` frames (Schroeder's reverberation time of a
/// comb, PASP "Feedback Comb Filters"): its echoes are `g^(k-1)`, and the first one under 1e-3 of
/// the first is at the trip `ceil(-3 / log10 g) + 1`, within one trip of the formula, for gains
/// from 0.5 to 0.99.
#[test]
fn a_feedback_comb_falls_sixty_decibels_in_minus_three_d_over_log10_g_frames() {
    let d = 17usize;
    for g in [0.5, 0.84, 0.9, 0.99] {
        let t60 = -3.0 * d as f64 / g.log10();
        let len = (t60 as usize) + 4 * d;
        let h = comb(CombForm::Feedback, d, g, len);
        let first_below = (1..len / d)
            .find(|&k| h[k * d].abs() < 1e-3 * h[d].abs())
            .expect("the comb decays");
        // The first echo is at `D` and echo `k` is `k - 1` trips on.
        let measured = ((first_below - 1) * d) as f64;
        assert!(
            (measured - t60).abs() <= d as f64,
            "g {g}: measured {measured} frames, formula {t60}"
        );
    }
}

/// The loop's damping is the one-pole `s[n] = (1 - d) y[n] + d s[n - 1]` of the comb's output
/// `y[n] = v[n - L]`, with `v[n] = x[n] + g s[n]`. An impulse comes back at `L`, and echo `k >= 2`
/// at `k L + m` is `(g (1 - d))^(k-1) C(m + k - 2, m) d^m`, the `k - 1` fold convolution of the
/// one-pole's `(1 - d) d^m` (a negative binomial). The echoes overlap once `m` reaches `L`, and
/// add.
fn damped_comb_response(len: usize, l: usize, g: f64, d: f64) -> Vec<f64> {
    let mut h = vec![0.0; len];
    for k in 1..=len / l {
        for m in 0..len.saturating_sub(k * l) {
            h[k * l + m] += if k == 1 {
                f64::from(m == 0)
            } else {
                let choose = (0..m).fold(1.0f64, |c, i| {
                    c * (k as f64 - 2.0 + (i + 1) as f64) / (i + 1) as f64
                });
                (g * (1.0 - d)).powi(k as i32 - 1) * choose * d.powi(m as i32)
            };
        }
    }
    h
}

/// The damping pole `d` as a one-pole: `c = 1 - d` of the distance each step.
fn damping<F: Real>(d: f64) -> OnePole<F> {
    OnePole::from_coefficient(1.0 - d)
}

/// A feedback comb with damping is the comb of its definition: taps at the multiples of its length
/// with the one-pole applied in the loop (the negative-binomial echoes). At damping 0 that is
/// `g^(k-1)` at `k L` and nothing between. Freeverb's combs are these at their own lengths.
#[test]
fn a_damped_feedback_comb_is_the_comb_of_its_definition() {
    for (l, g, d) in [
        (100usize, 0.84f64, 0.0f64),
        (97, 0.9, 0.2),
        (64, 0.7, 0.4),
        (200, 0.98, 0.1),
        (50, 0.9, 0.7),
    ] {
        let mut comb = CombFilter::<f32>::new(CombForm::Feedback, non_zero(l), bipolar(g));
        comb.retarget_damping(damping(d));
        let len = 6 * l + 3;
        let mut y = impulse::<f32>(len);
        comb.process(&mut y);
        let want = damped_comb_response(len, l, g, d);
        for (n, (&got, &w)) in y.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(got) - w).abs() < 1e-5,
                "L {l}, g {g}, d {d}, frame {n}: {got} vs {w}"
            );
        }
        if d == 0.0 {
            let loud = |n: usize| n.is_multiple_of(l) && n >= l;
            assert!((0..len).filter(|&n| !loud(n)).all(|n| y[n] == 0.0), "L {l}");
        }
    }
}

/// An `f64` damped feedback comb is its difference equation on the wide signal, `y[n] = v[n - L]`,
/// `s[n] = (1 - d) y[n] + d s[n - 1]`, `v[n] = x[n] + g s[n]`, to `2^-45`, with coefficients an `f32`
/// cannot hold.
#[test]
fn an_f64_damped_comb_is_its_difference_equation() {
    let (l, len) = (7usize, 300usize);
    let (g, d) = (0.123_456_789_012_345_f64, 0.234_567_890_123_456_f64);
    let x = wide_signal(len);
    let (mut v, mut y, mut s) = (vec![0.0f64; len], vec![0.0f64; len], 0.0f64);
    for n in 0..len {
        y[n] = n.checked_sub(l).map_or(0.0, |k| v[k]);
        s = y[n] * (1.0 - d) + s * d;
        v[n] = x[n] + s * g;
    }
    let mut comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(l), bipolar(g));
    comb.retarget_damping(damping(d));
    let got: Vec<f64> = x.iter().map(|&x| comb.tick(x)).collect();
    assert_close(&got, &y, 2.0f64.powi(-45));
}

/// The damping smears each echo over about `1 / (1 - p)` frames, so a damped loop rings past the
/// undamped figure: the tail covers the worst input of peak 1 (the signs of the response reversed, which
/// holds the whole absolute mass of the response past the tail at the first frame past it) and an
/// impulse. The rows are the ones that overran the figure without the damping term (D = 1 to 20, poles
/// from 0.95 to 0.99).
#[test]
fn the_tail_of_a_damped_comb_covers_the_ring_out() {
    for (d, g, p) in [
        (20, 0.7, 0.98),
        (20, 0.9, 0.98),
        (20, 0.99, 0.99),
        (5, 0.9, 0.95),
        (1, 0.9, 0.95),
    ] {
        let mut filter = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(g));
        filter.retarget_damping(damping(p));
        let Tail::Finite(tail) = filter.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let tail = tail.get();
        let run = |x: &[f64]| {
            let mut comb = filter.clone();
            comb.reset();
            let mut y = x.to_vec();
            comb.process(&mut y);
            vec![y]
        };
        let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
        assert_tail_covers(
            &format!("D {d} g {g} p {p}"),
            &[1.0],
            tail,
            TAIL_FLOOR,
            &[&h],
        );
        assert_tail_covers_worst_input(
            &format!("D {d} g {g} p {p}"),
            &[&h],
            tail,
            TAIL_FLOOR,
            tail,
            run,
        );
        // The figure is an upper bound that is not absurd: within four times the frame from which
        // the response's absolute values sum to under the floor.
        let mut past = 0.0;
        let needed = h
            .iter()
            .rposition(|y| {
                past += y.abs();
                past > 1e-3
            })
            .unwrap();
        assert!(tail < 4 * needed, "D {d} g {g} p {p}: {needed} vs {tail}");
    }
}

/// A feedforward comb is not recursive and is not reset: the poisoned frame leaves the output
/// `D` frames later, exactly where `x[n - D]` was not finite, and the next block of zeros is
/// clean from there.
#[test]
fn a_feedforward_comb_passes_a_non_finite_frame_on_and_clears_after_d_frames() {
    let d = 6usize;
    let mut comb = CombFilter::<f32>::new(CombForm::Feedforward, non_zero(d), bipolar(0.5));
    let mut x = vec![0.5f32; 10];
    x[8] = f32::NAN;
    comb.process(&mut x);
    assert!(comb.is_finite(), "a feedforward comb has no loop to reset");
    let mut y = vec![0.0f32; 12];
    comb.process(&mut y);
    // The NaN entered at global frame 8 and leaves `D = 6` frames later, at global frame 14: frame
    // 4 of the second block.
    for (n, v) in y.iter().enumerate() {
        assert_eq!(v.is_nan(), n == 4, "frame {n}: {v}");
    }
}

#[test]
fn tick_at_reads_between_frames() {
    let x = wide_signal(100);
    let mut comb = CombFilter::<f64>::new(CombForm::Feedforward, non_zero(20), bipolar(-0.4));
    let at = ReadPosition::from_samples(Samples::new(7)).saturating_add_frames(0.25);
    for (n, &x0) in x.iter().enumerate() {
        let past = |k: usize| if n >= k { x[n - k] } else { 0.0 };
        let want = x0 - 0.4 * (0.75 * past(7) + 0.25 * past(8));
        let got = comb.tick_at(x0, at);
        assert!(
            (got - want).abs() < 1e-12,
            "frame {n}: {got} against {want}"
        );
    }
}

/// A one-frame loop is one frame: a `NonZeroUsize` has no zero to refuse. The feedback comb of
/// one frame is `z^-1 / (1 - g z^-1)`: `h[0] = 0`, `h[n] = g^(n-1)`.
#[test]
fn a_one_frame_loop_has_its_closed_form() {
    let g = 0.5;
    let comb = CombFilter::<f64>::new(CombForm::Feedback, NonZeroUsize::MIN, bipolar(g));
    assert_eq!(comb.delay(), NonZeroUsize::MIN);
    let h = response(comb, 5);
    for (n, got) in h.iter().enumerate() {
        let want = if n == 0 { 0.0 } else { g.powi(n as i32 - 1) };
        assert!((got - want).abs() < 1e-15, "h[{n}] = {got}, want {want}");
    }
}

/// Freeverb at 44.1 kHz, left channel: eight damped combs of 1116, 1188, 1277, 1356, 1422, 1491,
/// 1557 and 1617 frames, summed, then four Freeverb all-passes of 556, 441, 341 and 225 frames,
/// the input scaled by `FIXED_GAIN = 0.015`. An impulse of the wide signal's first value `x0` is
/// silent until the shortest comb has gone round; then each of the combs of 1116, 1188 and 1277
/// frames returns `x0 * FIXED_GAIN` before any all-pass echo or the next comb, and each of the
/// four all-passes passes a first sample as `-x`, so the four make `+x`: exactly, in `f64`.
#[test]
fn a_freeverb_chain_returns_the_fixed_gain_times_the_input_at_each_comb_length() {
    const COMBS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
    const ALL_PASSES: [usize; 4] = [556, 441, 341, 225];
    let fixed_gain = 0.015f64;
    let x0 = wide_signal(1)[0];
    let mut combs: Vec<CombFilter<f64>> = COMBS
        .iter()
        .map(|&l| {
            let mut c = CombFilter::new(CombForm::Feedback, non_zero(l), bipolar(0.84));
            c.retarget_damping(damping(0.2));
            c
        })
        .collect();
    let mut all_passes: Vec<AllPassFilter<f64>> = ALL_PASSES
        .iter()
        .map(|&l| AllPassFilter::new(AllPassForm::Freeverb, non_zero(l), coefficient(0.5)))
        .collect();
    let out: Vec<f64> = (0..1_300)
        .map(|n| {
            let x = if n == 0 { x0 * fixed_gain } else { 0.0 };
            let sum: f64 = combs.iter_mut().map(|c| c.tick(x)).sum();
            all_passes.iter_mut().fold(sum, |y, ap| ap.tick(y))
        })
        .collect();
    let mut want = vec![0.0f64; 1_300];
    for at in [1_116, 1_188, 1_277] {
        want[at] = x0 * fixed_gain;
    }
    assert_close(&out, &want, 0.0);
}

/// A driven coefficient is clamped by the comb's form: a feedforward comb's inside `-1..=1`, a
/// feedback comb's inside `0..=MAX_STABLE`, bounds included; a coefficient inside is unchanged. A
/// cell holds any float, so the hostile values arrive through `Bipolar::clamped`.
#[test]
fn a_driven_coefficient_is_clamped_to_the_range_of_what_the_filter_realizes() {
    let clamped = |form: CombForm, g: f64| form.clamp(Bipolar::clamped(g)).get();
    for form in [CombForm::Feedforward, CombForm::Feedback] {
        assert_eq!(clamped(form, f64::NAN), 0.0);
        assert_eq!(clamped(form, 0.0), 0.0);
        assert_eq!(clamped(form, 0.5), 0.5);
        assert_eq!(clamped(form, 0.99), 0.99);
    }
    assert_eq!(clamped(CombForm::Feedforward, f64::INFINITY), 1.0);
    assert_eq!(clamped(CombForm::Feedforward, f64::NEG_INFINITY), -1.0);
    assert_eq!(
        clamped(CombForm::Feedback, f64::INFINITY),
        Feedback::MAX_STABLE.get()
    );
    assert_eq!(clamped(CombForm::Feedback, f64::NEG_INFINITY), 0.0);
    for (g, ff) in [(-0.5, -0.5), (-1.0, -1.0), (-3.0, -1.0), (3.0, 1.0)] {
        assert_eq!(clamped(CombForm::Feedforward, g), ff, "feedforward {g}");
    }
    assert_eq!(clamped(CombForm::Feedback, -0.5), 0.0);
    assert_eq!(clamped(CombForm::Feedback, 3.0), Feedback::MAX_STABLE.get());

    // Retargeted live, the clamped coefficient is what recirculates.
    let mut fb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(2), bipolar(0.5));
    fb.retarget(Bipolar::MAX);
    assert_eq!(fb.tick(1.0), 0.0);
    let echoes: Vec<f64> = (0..4).map(|_| fb.tick(0.0)).collect();
    assert_eq!(echoes[0], 0.0);
    assert_eq!(echoes[1], 1.0);
    assert_eq!(echoes[3], Feedback::MAX_STABLE.get());
}

/// The declared tail covers the ring-out to the floor for every input of peak 1: the feedback comb's
/// echo `k` is `g^(k-1)`, and an input of one sign adds every echo, so the frame past the tail holds
/// the sum of the echoes past it, `g^n / (1 - g)` (a full-scale step through a comb of gain 0.99
/// reads 100 times its peak). The figure is the first echo and the `n` trips where that sum is at the
/// floor, and no more than `1.5 n D` for a loop of 7 frames or more. A feedforward comb's is its delay.
#[test]
fn the_tail_covers_the_ring_out_to_the_floor() {
    for (d, g) in [
        (1usize, 0.5),
        (7, 0.9),
        (100, 0.9),
        (100, 0.99),
        (3, 0.0),
        (50, Feedback::MAX_STABLE.get()),
    ] {
        let filter = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(g));
        let Tail::Finite(tail) = filter.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let tail = tail.get();
        let run = |x: &[f64]| {
            let mut comb = filter.clone();
            comb.reset();
            let mut y = x.to_vec();
            comb.process(&mut y);
            vec![y]
        };
        let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
        assert_tail_covers(&format!("D {d} g {g}"), &[1.0], tail, TAIL_FLOOR, &[&h]);
        if g == 0.0 {
            // No echo past the first: no input holds anything past the tail.
            assert_eq!(tail, d + 2);
            continue;
        }
        assert_tail_covers_worst_input(&format!("D {d} g {g}"), &[&h], tail, TAIL_FLOOR, tail, run);
        if d >= 7 {
            // The least trips whose remainder is at the floor: the figure is no more than 1.5 of them.
            let n = ((1e-3 * (1.0 - g)).ln() / g.ln()).ceil() as usize;
            assert!(tail <= 3 * n * d / 2, "D {d} g {g}: {tail} vs {n} trips");
        }
    }
    let ff = CombFilter::<f64>::new(CombForm::Feedforward, non_zero(100), bipolar(0.9));
    assert_eq!(ff.tail(TAIL_FLOOR), Tail::Finite(Samples::new(100)));
}

/// The damping lengthens the figure, and more the closer its pole is to one, and the figure is no
/// shorter than the undamped trips each lengthened by the damping's group delay at DC
/// (`ceil(p / (1 - p))`, which is 3 at `p = 3/4`): Chernoff's bound is proven where that figure is not.
#[test]
fn the_damping_lengthens_the_figure_past_its_group_delay_per_trip() {
    let mut filter = CombFilter::<f64>::new(CombForm::Feedback, non_zero(20), bipolar(0.5));
    let Tail::Finite(plain) = filter.tail(TAIL_FLOOR) else {
        panic!("finite");
    };
    let mut last = plain;
    for p in [0.5, 0.75, 0.9, 0.98] {
        filter.retarget_damping(damping(p));
        let Tail::Finite(damped) = filter.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let group = (p / (1.0 - p)).ceil();
        assert!(damped > last, "pole {p}");
        assert!(
            damped >= echo_train_to_input(20.0 + group, 2, 1, 0.5, TAIL_FLOOR),
            "pole {p}"
        );
        last = damped;
    }
    // A feedforward comb has no loop filter: the damping changes nothing.
    let mut ff = CombFilter::<f64>::new(CombForm::Feedforward, non_zero(20), bipolar(0.5));
    let before = ff.tail(TAIL_FLOOR);
    ff.retarget_damping(damping(0.75));
    assert_eq!(ff.tail(TAIL_FLOOR), before);
}

/// The damping's end of the range, a one-pole that never moves (`c = 0`, a pole of 1), set while the
/// comb sounds: the loop filter's value must still leave it, or `g s` is written into the line for
/// ever, a constant in silence.
#[test]
fn a_damping_of_one_set_while_sounding_lets_the_loop_fall_silent() {
    fn check<F: tutti_units::Real>() {
        let mut comb = CombFilter::<F>::new(CombForm::Feedback, non_zero(10), bipolar(0.99));
        let one = OnePole::from_coefficient(0.0);
        for _ in 0..200 {
            comb.tick(F::from_design(0.5));
        }
        comb.retarget_damping(one);
        // The pole stops at 0.99, so the constant leaves at `c (1 - g) = 1e-4` a frame: 1e-19
        // of full scale, `negligible` in `f32`, is under half a million frames off.
        let mut last = F::ZERO;
        for _ in 0..600_000 {
            last = comb.tick(F::ZERO);
        }
        let level = Into::<f64>::into(last).abs();
        assert!(level < 1e-19, "a constant {level} stays in silence");
    }
    check::<f32>();
    check::<f64>();
}

/// A damping pole over [`Feedback::MAX_STABLE`] is that pole, the ceiling of the loop's gain too.
#[test]
fn the_damping_pole_stops_at_the_stable_gain() {
    let run = |damping: OnePole<f64>| {
        let mut comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(4), bipolar(0.9));
        comb.retarget_damping(damping);
        response(comb, 200)
    };
    let most = run(OnePole::from_coefficient(1.0 - Feedback::MAX_STABLE.get()));
    assert_eq!(run(OnePole::from_coefficient(0.0)), most);
    assert_eq!(run(OnePole::HOLD), most);
    assert_eq!(run(OnePole::from_coefficient(1e-6)), most);
    assert_ne!(run(OnePole::from_coefficient(0.02)), most);
}

/// With its pole under 1 every damped comb has a figure, and the figure covers the ring-out
/// for every input of peak 1 at the far ends of both: a gain and a damping at their most, on the
/// shortest loop and a longer one.
#[test]
fn a_comb_at_every_damping_has_a_tail_that_covers_it() {
    for d in [1usize, 10, 1_000, 100_000] {
        for g in [0.0, 1e-9, 0.5, 0.99] {
            for one in [0.0, 1e-30, 0.25, 0.5, 0.9, 0.99, 1.0] {
                let mut comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(g));
                comb.retarget_damping(OnePole::from_coefficient(1.0 - one));
                assert!(
                    matches!(comb.tail(TAIL_FLOOR), Tail::Finite(_)),
                    "D {d} g {g} damping {one}"
                );
            }
        }
    }
    for d in [1usize, 10] {
        let mut filter = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(0.99));
        filter.retarget_damping(OnePole::HOLD);
        let Tail::Finite(tail) = filter.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let tail = tail.get();
        let run = |x: &[f64]| {
            let mut comb = filter.clone();
            let mut y = x.to_vec();
            comb.process(&mut y);
            vec![y]
        };
        let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
        assert_tail_covers_worst_input(&format!("D {d}"), &[&h], tail, TAIL_FLOOR, tail, run);
    }
}

/// Each depth of floor has its own figure, damped or not: at the most gain, on the shortest loop
/// and a longer one, the frames past it hold less than that floor for every input of peak 1. A
/// deeper floor is a longer figure. A feedforward comb's is its delay at any floor.
#[test]
fn the_tail_covers_the_ring_out_at_every_floor() {
    for d in [1usize, 13] {
        for pole in [0.0, 0.5, 0.99] {
            let mut filter = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(0.99));
            filter.retarget_damping(OnePole::from_coefficient(1.0 - pole));
            let mut last = 0;
            for floor in [0.0, -20.0, -60.0, -120.0].map(Db::new) {
                let Tail::Finite(tail) = filter.tail(floor) else {
                    panic!("finite");
                };
                let tail = tail.get();
                assert!(tail > last, "D {d} pole {pole}: {floor:?} {tail}");
                last = tail;
                let run = |x: &[f64]| {
                    let mut comb = filter.clone();
                    let mut y = x.to_vec();
                    comb.process(&mut y);
                    vec![y]
                };
                let what = format!("D {d} pole {pole} {floor:?}");
                let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
                assert_tail_covers_worst_input(&what, &[&h], tail, floor, tail, run);
            }
        }
    }
    let ff = CombFilter::<f64>::new(CombForm::Feedforward, non_zero(7), bipolar(0.9));
    assert_eq!(ff.tail(Db::new(-120.0)), Tail::Finite(Samples::new(7)));
}

/// Retargeting the coefficient moves the response.
#[test]
fn retargeting_the_coefficient_moves_the_response() {
    let comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(3), bipolar(0.5));
    let mut moved = comb.clone();
    moved.retarget(bipolar(0.9));
    assert_ne!(response(moved, 20), response(comb, 20));
}

/// A NaN or an infinity does not latch in a feedback comb (with damping): one at frame `k` of a
/// block, then a block of zeros, gives the second block a fresh comb's output bit for bit. The
/// block that wrote it is passed on.
#[test]
fn a_non_finite_input_does_not_latch_in_a_loop() {
    let new = || {
        let mut c = CombFilter::<f32>::new(CombForm::Feedback, non_zero(5), bipolar(0.7));
        c.retarget_damping(damping(0.3));
        c
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut filter = new();
        let mut first = vec![0.25f32; 24];
        first[7] = bad;
        filter.process(&mut first);
        assert!(
            !first[7..].iter().all(|y| y.is_finite()),
            "the block is passed on as written"
        );
        let mut second = vec![0.0f32; 40];
        filter.process(&mut second);
        // A fresh comb fed the same zeros, with the same coefficient.
        let mut fresh = new();
        let mut want = vec![0.0f32; 40];
        fresh.process(&mut want);
        assert_eq!(
            second.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
            "{bad}"
        );
    }
}

/// A comb of the delay it is given.
type WithDelay = fn(usize) -> CombFilter<f64>;

/// A comb read at the whole delay it was built with is `tick`, bit for bit, in both forms; one built
/// for more frames and read at fewer is the comb of fewer frames.
#[test]
fn tick_at_is_the_filter_of_the_delay_it_reads() {
    let x = wide_signal(300);
    let at =
        |frames: f64| ReadPosition::from_samples(Samples::new(0)).saturating_add_frames(frames);
    let forms: [(&str, WithDelay); 2] = [
        ("feedback", |d| {
            CombFilter::new(CombForm::Feedback, non_zero(d), bipolar(0.7))
        }),
        ("feedforward", |d| {
            CombFilter::new(CombForm::Feedforward, non_zero(d), bipolar(-0.4))
        }),
    ];
    for (name, filter_with_delay) in forms {
        let (mut plain, mut ticked) = (filter_with_delay(11), filter_with_delay(11));
        let (mut roomy, mut exact) = (filter_with_delay(30), filter_with_delay(11));
        for (n, &x) in x.iter().enumerate() {
            let want = plain.tick(x);
            assert_eq!(ticked.tick_at(x, at(11.0)), want, "{name} {n}");
            assert_eq!(
                roomy.tick_at(x, at(11.0)),
                exact.tick(x),
                "{name} {n}, roomy"
            );
        }
    }
}

/// A frozen feedback comb is the lossless loop: an impulse comes back at every multiple of `D` with
/// amplitude exactly one, at any gain and damping it was given, and a thaw restores the gain and the
/// damping kept (the loop then decays at `g` a trip).
#[test]
fn a_frozen_feedback_comb_recirculates_at_gain_one_and_a_thaw_restores_the_loop() {
    let d = 7;
    let mut comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(0.3));
    comb.retarget_damping(OnePole::Decay(0.5));
    comb.set_frozen(true);
    assert!(comb.is_frozen());
    comb.retarget(bipolar(0.4));
    let mut y = impulse::<f64>(1_000 * d + 1);
    comb.process(&mut y);
    for k in 1..=1_000 {
        assert_eq!(y[k * d], 1.0, "echo {k}");
    }
    assert_eq!(comb.tail(TAIL_FLOOR), Tail::Unbounded);
    // Thawed, the gain taken while frozen (0.4) is in force and the loop is undamped by the thaw's own
    // state: a fresh loop at 0.4 with the same damping has the same echoes.
    comb.set_frozen(false);
    assert!(!comb.is_frozen());
    assert!(matches!(comb.tail(TAIL_FLOOR), Tail::Finite(_)));
    comb.reset();
    let mut fresh = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(0.4));
    fresh.retarget_damping(OnePole::Decay(0.5));
    let h = response(comb, 40 * d);
    assert_eq!(h, response(fresh, 40 * d));
}

/// A freeze is a feedback comb's only way past `MAX_STABLE`: a frozen feedforward comb is the plain
/// one, and an unfrozen feedback comb stays clamped.
#[test]
fn only_a_frozen_feedback_comb_passes_the_stable_gain() {
    let mut ff = CombFilter::<f64>::new(CombForm::Feedforward, non_zero(5), bipolar(0.5));
    ff.set_frozen(true);
    assert_eq!(response(ff, 10)[5], 0.5);
    let h = comb(CombForm::Feedback, 3, 1.0, 301);
    assert!((h[300] - Feedback::MAX_STABLE.get().powi(99)).abs() < 1e-12);
}

/// The feedback comb under the delay that reads the largest value it holds, every frame: `|v|`
/// reaches `1 / (1 - g)` and no more, damped or not, and the comb is under the floor after `tail`.
#[test]
fn a_swept_comb_at_its_worst_stays_within_its_bound_and_its_tail() {
    let (frames, g) = (7usize, 0.99);
    let back = |k: usize| ReadPosition::from_samples(Samples::new(k));
    for damping in [0.0, 0.7] {
        let mut comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(frames), bipolar(g));
        comb.retarget_damping(OnePole::from_coefficient(1.0 - damping));
        let tail = comb.tail(TAIL_FLOOR).samples().unwrap().get();
        let stops = 40_000;
        let mut most = 0.0f64;
        for n in 0..stops + tail + 2_000 {
            let (k, _) = (0..frames)
                .map(|k| (k, comb.read(back(k), InterpolationMode::Nearest).abs()))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let x = if n < stops { 1.0 } else { 0.0 };
            let y = comb.tick_at(x, back(k + 1));
            most = most.max(comb.read(back(0), InterpolationMode::Nearest).abs());
            if n >= stops + tail {
                assert!(
                    y.abs() <= TAIL_FLOOR.to_amplitude().get(),
                    "damping {damping}: {y} at {}",
                    n - stops
                );
            }
        }
        let bound = 1.0 / (1.0 - g);
        assert!(most <= bound * (1.0 + 1e-12), "damping {damping}: {most}");
        assert!(most > 0.999 * bound, "damping {damping}: {most}");
    }
}

/// The coefficient of a unit filter is taken at once, and what the loop built up at the one before
/// is still in it.
#[test]
fn the_tail_counts_what_an_earlier_higher_coefficient_left_in_the_loop() {
    let floor = TAIL_FLOOR.to_amplitude().get();
    for (high, low) in [(0.9, 0.5), (0.99, 0.8)] {
        let mut comb = CombFilter::<f64>::new(CombForm::Feedback, non_zero(100), bipolar(high));
        for _ in 0..100_000 {
            comb.tick(1.0);
        }
        comb.retarget(bipolar(low));
        let tail = comb.tail(TAIL_FLOOR).samples().unwrap().get();
        let mut last = 0;
        for n in 0..4 * tail {
            if comb.tick(0.0).abs() > floor {
                last = n + 1;
            }
        }
        assert!(last <= tail, "{high} to {low}: {last} against {tail}");
        comb.process(&mut vec![0.0; 1_000_000]);
        let fresh = CombFilter::<f64>::new(CombForm::Feedback, non_zero(100), bipolar(low));
        assert_eq!(comb.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
        // Input again after the silence, block by block.
        let mut again = comb.clone();
        again.process(&mut [1.0; 8]);
        assert_eq!(again.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
        // And frame by frame after a coefficient taken at rest.
        comb.retarget(bipolar(low));
        comb.tick(1.0);
        assert_eq!(comb.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    }
}

/// Input added to a frozen loop piles up there, so the figure after the thaw counts the floor from
/// how far the loop is past that input, until the loop is silent.
#[test]
fn the_tail_counts_what_a_frozen_loop_piled_up() {
    let floor = TAIL_FLOOR.to_amplitude().get();
    let fresh = CombFilter::<f64>::new(CombForm::Feedback, non_zero(100), bipolar(0.5));
    let mut comb = fresh.clone();
    comb.set_frozen(true);
    for _ in 0..100_000 {
        comb.tick(1.0);
    }
    comb.set_frozen(false);
    let tail = comb.tail(TAIL_FLOOR).samples().unwrap().get();
    let mut last = 0;
    for n in 0..4 * tail {
        if comb.tick(0.0).abs() > floor {
            last = n + 1;
        }
    }
    assert!(last <= tail, "{last} against {tail}");
    // Silent again, the figure is the coefficient's.
    comb.process(&mut vec![0.0; 1_000_000]);
    let mut again = comb.clone();
    again.process(&mut [1.0; 8]);
    assert_eq!(again.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    comb.retarget(bipolar(0.5));
    comb.tick(1.0);
    assert_eq!(comb.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    // A freeze fed silence only turns what the loop holds.
    comb.set_frozen(true);
    comb.process(&mut [0.0; 1_000]);
    comb.set_frozen(false);
    assert_eq!(comb.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
}
