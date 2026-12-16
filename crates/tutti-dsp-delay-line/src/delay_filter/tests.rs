use super::*;
use crate::echo_train;
use core::f64::consts::{PI, TAU};
use tutti_dsp_fixtures::{assert_close, dtft, dtft_magnitude, impulse, wide_signal};

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn bipolar(g: f64) -> Bipolar {
    Bipolar::new(g).unwrap()
}

fn coefficient(g: f64) -> AllPassCoefficient {
    AllPassCoefficient::new(g).unwrap()
}

/// The impulse response of `filter`, `len` frames long.
fn response(mut filter: DelayFilter<f64>, len: usize) -> Vec<f64> {
    let mut h = impulse::<f64>(len);
    filter.process(&mut h);
    h
}

fn comb(form: CombForm, delay: usize, gain: f64, len: usize) -> Vec<f64> {
    response(DelayFilter::comb(form, nz(delay), bipolar(gain)), len)
}

fn lattice(delay: usize, gain: f64, len: usize) -> Vec<f64> {
    response(
        DelayFilter::allpass(AllPassForm::Lattice, nz(delay), coefficient(gain)),
        len,
    )
}

fn freeverb(delay: usize, gain: f64, len: usize) -> Vec<f64> {
    response(
        DelayFilter::allpass(AllPassForm::Freeverb, nz(delay), coefficient(gain)),
        len,
    )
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

/// The lattice all-pass has `|H| = 1` at every frequency, for any coefficient inside `-1..1`.
#[test]
fn the_lattice_all_pass_has_unit_magnitude_at_every_frequency() {
    for (d, g) in [(7usize, 0.7), (3, -0.4), (11, 0.95)] {
        let h = lattice(d, g, 4_000 * d);
        for w in [0.0, 0.013, 0.4, TAU / 7.0, 1.0, 2.0, 3.0, PI] {
            let m = dtft_magnitude(&h, w);
            assert!((m - 1.0).abs() < 1e-9, "D {d}, g {g}, w = {w}: {m}");
        }
    }
}

/// The lattice impulse response is `-g` at frame 0 and `(1 - g^2) g^(k-1)` at `k D`, from
/// `H(z) = (z^-D - g) / (1 - g z^-D)`, and zero elsewhere.
#[test]
fn the_lattice_impulse_response_is_minus_g_then_one_minus_g_squared_times_powers() {
    let (d, g) = (6usize, 0.6);
    let h = lattice(d, g, 8 * d + 1);
    assert_eq!(h[0], -g);
    for k in 1..=8usize {
        let want = (1.0 - g * g) * g.powi(k as i32 - 1);
        assert!((h[k * d] - want).abs() < 1e-15, "frame {}", k * d);
    }
    assert!((0..h.len()).filter(|n| n % d != 0).all(|n| h[n] == 0.0));
}

/// At DC the group delay of the lattice is `D (1 + g) / (1 - g)` frames: the response's phase
/// slope `-d arg H / d w`, by a symmetric difference of the DTFT's phase about 0.
#[test]
fn the_lattice_group_delay_at_dc_is_d_times_one_plus_g_over_one_minus_g() {
    let (d, g) = (5usize, 0.5);
    let h = lattice(d, g, 200 * d);
    let phase = |w: f64| {
        let (re, im) = dtft(&h, w);
        im.atan2(re)
    };
    let eps = 1e-4;
    let delay = -(phase(eps) - phase(-eps)) / (2.0 * eps);
    let want = d as f64 * (1.0 + g) / (1.0 - g);
    // The central difference errs by `tau'' eps^2 / 6`, 3e-6 here.
    assert!((delay - want).abs() < 1e-5, "{delay} vs {want}");
}

/// Freeverb's all-pass is `H(z) = ((1 + g) z^-D - 1) / (1 - g z^-D)`: `-1` at frame 0 and
/// `g^(k-1)` at `k D`, with the magnitude `|(1 + g) e^{-jDw} - 1| / |1 - g e^{-jDw}|` that is 1
/// at DC for `g = 1/2` and `(2 + g) / (1 + g)` where `D w = pi`.
#[test]
fn freeverbs_all_pass_is_its_transfer_function() {
    let (d, g) = (8usize, 0.5);
    let h = freeverb(d, g, 80 * d + 1);
    assert_eq!(h[0], -1.0);
    for k in 1..=80usize {
        assert!(
            (h[k * d] - g.powi(k as i32 - 1)).abs() < 1e-15,
            "frame {}",
            k * d
        );
    }
    assert!((0..h.len()).filter(|n| n % d != 0).all(|n| h[n] == 0.0));
    assert!((dtft_magnitude(&h, 0.0) - 1.0).abs() < 1e-12);
    assert!((dtft_magnitude(&h, PI / d as f64) - (2.0 + g) / (1.0 + g)).abs() < 1e-12);
    for w in [0.3, 1.1, 2.9] {
        let a = d as f64 * w;
        let num = ((1.0 + g) * a.cos() - 1.0).hypot(-(1.0 + g) * a.sin());
        let den = (1.0 - g * a.cos()).hypot(g * a.sin());
        assert!((dtft_magnitude(&h, w) - num / den).abs() < 1e-12, "w = {w}");
    }
}

/// A one-frame loop is one frame: a `NonZeroUsize` has no zero to refuse. The feedback comb of
/// one frame is `z^-1 / (1 - g z^-1)`: `h[0] = 0`, `h[n] = g^(n-1)`; the lattice all-pass of one
/// frame at `g = 1/2` is `-1/2, 3/4, 3/8, 3/16`.
#[test]
fn a_one_frame_loop_has_its_closed_form() {
    let g = 0.5;
    let comb = DelayFilter::<f64>::comb(CombForm::Feedback, NonZeroUsize::MIN, bipolar(g));
    assert_eq!(comb.delay(), NonZeroUsize::MIN);
    let h = response(comb, 5);
    for (n, got) in h.iter().enumerate() {
        let want = if n == 0 { 0.0 } else { g.powi(n as i32 - 1) };
        assert!((got - want).abs() < 1e-15, "h[{n}] = {got}, want {want}");
    }
    let h = lattice(1, g, 4);
    for (n, (got, want)) in h.iter().zip([-0.5, 0.75, 0.375, 0.1875]).enumerate() {
        assert!((got - want).abs() < 1e-15, "h[{n}] = {got}, want {want}");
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
        let mut comb = DelayFilter::<f32>::comb(CombForm::Feedback, nz(l), bipolar(g));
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
    let mut comb = DelayFilter::<f64>::comb(CombForm::Feedback, nz(l), bipolar(g));
    comb.retarget_damping(damping(d));
    let got: Vec<f64> = x.iter().map(|&x| comb.tick(x)).collect();
    assert_close(&got, &y, 2.0f64.powi(-45));
}

/// An `f64` Freeverb all-pass is its difference equation on the wide signal, `y[n] = b[n - D] -
/// x[n]`, `b[n] = x[n] + a b[n - D]`, with an `a` an `f32` cannot hold, to `2^-45`; and the lattice is
/// `y[n] = b[n - D] - a b[n]`.
#[test]
fn an_f64_all_pass_is_its_difference_equation() {
    let (d, len) = (5usize, 300usize);
    let a = 0.618_033_988_749_894_9_f64;
    let x = wide_signal(len);
    let (mut b, mut free, mut lat) = (vec![0.0f64; len], vec![0.0f64; len], vec![0.0f64; len]);
    for n in 0..len {
        let old = n.checked_sub(d).map_or(0.0, |k| b[k]);
        b[n] = x[n] + a * old;
        free[n] = old - x[n];
        lat[n] = old - a * b[n];
    }
    for (form, want) in [(AllPassForm::Freeverb, &free), (AllPassForm::Lattice, &lat)] {
        let mut ap = DelayFilter::<f64>::allpass(form, nz(d), coefficient(a));
        let mut got = x.clone();
        ap.process(&mut got);
        assert_close(&got, want, 2.0f64.powi(-45));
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
    let mut combs: Vec<DelayFilter<f64>> = COMBS
        .iter()
        .map(|&l| {
            let mut c = DelayFilter::comb(CombForm::Feedback, nz(l), bipolar(0.84));
            c.retarget_damping(damping(0.2));
            c
        })
        .collect();
    let mut all_passes: Vec<DelayFilter<f64>> = ALL_PASSES
        .iter()
        .map(|&l| DelayFilter::allpass(AllPassForm::Freeverb, nz(l), coefficient(0.5)))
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

/// A driven coefficient is held by the comb's form: a feedforward comb's inside `-1..=1`, a
/// feedback comb's inside `0..=MAX_STABLE`, bounds included; a coefficient inside is unchanged. A
/// cell holds any float, so the hostile values arrive through `Bipolar::clamped`. An all-pass's
/// coefficient is held inside `-1..1`, where the loop decays.
#[test]
fn a_driven_coefficient_is_held_to_the_range_of_what_the_filter_realizes() {
    let held = |form: CombForm, g: f64| form.clamp(Bipolar::clamped(g)).get();
    for form in [CombForm::Feedforward, CombForm::Feedback] {
        assert_eq!(held(form, f64::NAN), 0.0);
        assert_eq!(held(form, 0.0), 0.0);
        assert_eq!(held(form, 0.5), 0.5);
        assert_eq!(held(form, 0.99), 0.99);
    }
    assert_eq!(held(CombForm::Feedforward, f64::INFINITY), 1.0);
    assert_eq!(held(CombForm::Feedforward, f64::NEG_INFINITY), -1.0);
    assert_eq!(
        held(CombForm::Feedback, f64::INFINITY),
        Feedback::MAX_STABLE.get()
    );
    assert_eq!(held(CombForm::Feedback, f64::NEG_INFINITY), 0.0);
    for (g, ff) in [(-0.5, -0.5), (-1.0, -1.0), (-3.0, -1.0), (3.0, 1.0)] {
        assert_eq!(held(CombForm::Feedforward, g), ff, "feedforward {g}");
    }
    assert_eq!(held(CombForm::Feedback, -0.5), 0.0);
    assert_eq!(held(CombForm::Feedback, 3.0), Feedback::MAX_STABLE.get());

    // Retargeted live, the held coefficient is what recirculates.
    let mut fb = DelayFilter::<f64>::comb(CombForm::Feedback, nz(2), bipolar(0.5));
    fb.retarget_comb(Bipolar::MAX);
    assert_eq!(fb.tick(1.0), 0.0);
    let echoes: Vec<f64> = (0..4).map(|_| fb.tick(0.0)).collect();
    assert_eq!(echoes[0], 0.0);
    assert_eq!(echoes[1], 1.0);
    assert_eq!(echoes[3], Feedback::MAX_STABLE.get());
    // An all-pass at the end of the range still decays: its tail is finite.
    let mut ap = DelayFilter::<f64>::allpass(AllPassForm::Lattice, nz(3), coefficient(0.5));
    ap.retarget_allpass(AllPassCoefficient::MAX);
    assert!(matches!(ap.tail(), Tail::Finite(_)));
}

/// The declared tail covers the ring-out to the floor: the feedback comb's echo `k` is `g^(k-1)`,
/// under 1e-3 of the first by the tail, and the lattice all-pass's `(1 - g^2) g^(k-1)` is under
/// 1e-3 of its peak; a feedforward comb's is its delay.
#[test]
fn the_tail_covers_the_ring_out_to_the_floor() {
    let (d, g) = (100usize, 0.9);
    let cases = [
        (
            CombForm::Feedback,
            DelayFilter::<f64>::comb(CombForm::Feedback, nz(d), bipolar(g)),
        ),
        (
            CombForm::Feedforward,
            DelayFilter::comb(CombForm::Feedforward, nz(d), bipolar(g)),
        ),
    ];
    for (form, filter) in cases {
        let Tail::Finite(tail) = filter.tail() else {
            panic!("finite");
        };
        if form == CombForm::Feedforward {
            assert_eq!(tail, Samples::new(d));
            continue;
        }
        let h = response(filter, tail.get() + d);
        let last = h.iter().rposition(|&y| y.abs() >= 1e-3).unwrap();
        assert!(last < tail.get(), "{last} vs {}", tail.get());
    }
    let ap = DelayFilter::<f64>::allpass(AllPassForm::Lattice, nz(d), coefficient(g));
    let Tail::Finite(tail) = ap.tail() else {
        panic!("finite");
    };
    let h = response(ap, tail.get() + d);
    let peak = h.iter().fold(0.0f64, |p, y| p.max(y.abs()));
    let last = h.iter().rposition(|&y| y.abs() >= 1e-3 * peak).unwrap();
    assert!(last < tail.get(), "{last} vs {}", tail.get());
}

/// The damping smears each echo over about `1 / (1 - p)` frames, so a damped loop rings past the
/// undamped figure: the tail still covers the last frame at 1e-3 of the first echo. The rows are
/// the ones that overran the figure without the damping term (D = 1 to 20, poles from 0.95 to 0.99).
#[test]
fn the_tail_of_a_damped_comb_covers_the_ring_out() {
    for (d, g, p) in [
        (20, 0.7, 0.98),
        (20, 0.9, 0.98),
        (20, 0.99, 0.99),
        (5, 0.9, 0.95),
        (1, 0.9, 0.95),
    ] {
        let mut filter = DelayFilter::<f64>::comb(CombForm::Feedback, nz(d), bipolar(g));
        filter.retarget_damping(damping(p));
        let Tail::Finite(tail) = filter.tail() else {
            panic!("finite");
        };
        let h = response(filter, tail.get() + 10 * d);
        let last = h.iter().rposition(|&y| y.abs() >= 1e-3).unwrap();
        assert!(
            last < tail.get(),
            "D {d} g {g} p {p}: {last} vs {}",
            tail.get()
        );
        // The figure is an upper bound that is not absurd: within four times the ring-out.
        assert!(
            tail.get() < 4 * last,
            "D {d} g {g} p {p}: {last} vs {}",
            tail.get()
        );
    }
}

/// The damping adds exactly its group delay at DC, `ceil(p / (1 - p))`, to every trip of the figure,
/// and none to a form that has no loop filter.
#[test]
fn the_damping_adds_its_group_delay_to_each_trip() {
    let mut filter = DelayFilter::<f64>::comb(CombForm::Feedback, nz(20), bipolar(0.5));
    let Tail::Finite(plain) = filter.tail() else {
        panic!("finite");
    };
    filter.retarget_damping(damping(0.75));
    // p / (1 - p) = 3 exactly at p = 3/4.
    let group = 3usize;
    let Tail::Finite(damped) = filter.tail() else {
        panic!("finite");
    };
    assert_eq!(damped, echo_train(20 + group, 0.5));
    assert!(damped > plain);
    // A feedforward comb and an all-pass have no loop filter: the damping changes nothing.
    let mut ff = DelayFilter::<f64>::comb(CombForm::Feedforward, nz(20), bipolar(0.5));
    let before = ff.tail();
    ff.retarget_damping(damping(0.75));
    assert_eq!(ff.tail(), before);
    let mut ap = DelayFilter::<f64>::allpass(AllPassForm::Lattice, nz(20), coefficient(0.5));
    let before = ap.tail();
    ap.retarget_damping(damping(0.75));
    assert_eq!(ap.tail(), before);
}

/// Each realization takes only its own coefficient: a comb ignores an all-pass coefficient and an
/// all-pass a comb's, so a call for the wrong one leaves the response as it was.
#[test]
fn a_coefficient_for_the_other_realization_changes_nothing() {
    let comb = DelayFilter::<f64>::comb(CombForm::Feedback, nz(3), bipolar(0.5));
    let mut moved = comb.clone();
    moved.retarget_allpass(coefficient(0.9));
    assert_eq!(response(moved, 20), response(comb.clone(), 20));
    let mut moved = comb.clone();
    moved.retarget_comb(bipolar(0.9));
    assert_ne!(response(moved, 20), response(comb, 20));

    let ap = DelayFilter::<f64>::allpass(AllPassForm::Lattice, nz(3), coefficient(0.5));
    let mut moved = ap.clone();
    moved.retarget_comb(bipolar(0.9));
    assert_eq!(response(moved, 20), response(ap.clone(), 20));
    let mut moved = ap.clone();
    moved.retarget_allpass(coefficient(0.9));
    assert_ne!(response(moved, 20), response(ap, 20));
}

/// A NaN or an infinity does not latch in a loop: one at frame `k` of a block, then a block of
/// zeros, gives the second block a fresh filter's output bit for bit, for the feedback comb (with
/// damping), the lattice and Freeverb all-passes. The block that wrote it is passed on.
#[test]
fn a_non_finite_input_does_not_latch_in_a_loop() {
    let make: [(&str, fn() -> DelayFilter<f32>); 3] = [
        ("feedback comb", || {
            let mut c = DelayFilter::comb(CombForm::Feedback, nz(5), bipolar(0.7));
            c.retarget_damping(damping(0.3));
            c
        }),
        ("lattice", || {
            DelayFilter::allpass(AllPassForm::Lattice, nz(5), coefficient(0.6))
        }),
        ("freeverb", || {
            DelayFilter::allpass(AllPassForm::Freeverb, nz(5), coefficient(0.6))
        }),
    ];
    for (name, new) in make {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut filter = new();
            let mut first = vec![0.25f32; 24];
            first[7] = bad;
            filter.process(&mut first);
            assert!(
                !first[7..].iter().all(|y| y.is_finite()),
                "{name}: the block is passed on as written"
            );
            let mut second = vec![0.0f32; 40];
            filter.process(&mut second);
            // A fresh filter fed the same zeros, with the same coefficient.
            let mut fresh = new();
            let mut want = vec![0.0f32; 40];
            fresh.process(&mut want);
            assert_eq!(
                second.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
                "{name}, {bad}"
            );
        }
    }
}

/// A feedforward comb is not recursive and is not reset: the poisoned frame leaves the output
/// `D` frames later, exactly where `x[n - D]` was not finite, and the next block of zeros is
/// clean from there.
#[test]
fn a_feedforward_comb_passes_a_non_finite_frame_on_and_clears_after_d_frames() {
    let d = 6usize;
    let mut comb = DelayFilter::<f32>::comb(CombForm::Feedforward, nz(d), bipolar(0.5));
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

/// The read tap sees the loop signal `v[n] = x[n] + g v[n - D]` that the all-pass forms read their
/// output from: after frame `n`, `read(k)` is `v[n - k]` for `k` below `D`, and a fractional
/// position is the line between the two frames around it.
#[test]
fn the_read_tap_is_the_loop_signal_k_frames_back() {
    let (d, g) = (7usize, 0.6);
    let x = wide_signal(200);
    let mut v = vec![0.0f64; x.len()];
    for n in 0..x.len() {
        let old = if n >= d { v[n - d] } else { 0.0 };
        v[n] = x[n] + g * old;
    }
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        let mut filter = DelayFilter::<f64>::allpass(form, nz(d), coefficient(g));
        for (n, &x) in x.iter().enumerate() {
            filter.tick(x);
            for k in 0..d.min(n + 1) {
                let at = ReadPosition::from_samples(Samples::new(k));
                let got = filter.read(at, InterpolationMode::Nearest);
                assert_eq!(got, v[n - k], "frame {n}, tap {k}");
            }
            if n >= d {
                let half = ReadPosition::from_samples(Samples::new(2)).saturating_add_frames(0.25);
                let want = 0.75 * v[n - 2] + 0.25 * v[n - 3];
                let got = filter.read(half, InterpolationMode::Linear);
                assert!(
                    (got - want).abs() < 1e-12,
                    "frame {n}: {got} against {want}"
                );
            }
        }
    }
}

/// A filter read at the whole delay it was built with is `tick`, bit for bit, in every form; one built
/// for more frames and read at fewer is the filter of fewer frames; and a feedforward comb read at a
/// fraction of a frame is the line read between its two frames, `y[n] = x[n] + g (0.75 x[n - 7] + 0.25
/// x[n - 8])` at 7.25.
#[test]
fn tick_at_is_the_filter_of_the_delay_it_reads() {
    let x = wide_signal(300);
    let at =
        |frames: f64| ReadPosition::from_samples(Samples::new(0)).saturating_add_frames(frames);
    let forms: [(&str, fn(usize) -> DelayFilter<f64>); 4] = [
        ("lattice", |d| {
            DelayFilter::allpass(AllPassForm::Lattice, nz(d), coefficient(0.6))
        }),
        ("freeverb", |d| {
            DelayFilter::allpass(AllPassForm::Freeverb, nz(d), coefficient(0.6))
        }),
        ("feedback", |d| {
            DelayFilter::comb(CombForm::Feedback, nz(d), bipolar(0.7))
        }),
        ("feedforward", |d| {
            DelayFilter::comb(CombForm::Feedforward, nz(d), bipolar(-0.4))
        }),
    ];
    for (name, make) in forms {
        let (mut plain, mut ticked) = (make(11), make(11));
        let (mut roomy, mut exact) = (make(30), make(11));
        for (n, &x) in x.iter().enumerate() {
            let want = plain.tick(x);
            assert_eq!(
                ticked.tick_at(x, at(11.0), InterpolationMode::Nearest),
                want,
                "{name} {n}"
            );
            assert_eq!(
                roomy.tick_at(x, at(11.0), InterpolationMode::Nearest),
                exact.tick(x),
                "{name} {n}, roomy"
            );
        }
    }
}

#[test]
fn tick_at_reads_between_frames() {
    let x = wide_signal(100);
    let mut comb = DelayFilter::<f64>::comb(CombForm::Feedforward, nz(20), bipolar(-0.4));
    let at = ReadPosition::from_samples(Samples::new(7)).saturating_add_frames(0.25);
    for (n, &x0) in x.iter().enumerate() {
        let past = |k: usize| if n >= k { x[n - k] } else { 0.0 };
        let want = x0 - 0.4 * (0.75 * past(7) + 0.25 * past(8));
        let got = comb.tick_at(x0, at, InterpolationMode::Linear);
        assert!(
            (got - want).abs() < 1e-12,
            "frame {n}: {got} against {want}"
        );
    }
}
