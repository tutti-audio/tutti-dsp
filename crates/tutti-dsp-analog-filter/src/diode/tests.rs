use num_complex::Complex64;
use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{dtft, impulse, noise, render, sine};
use tutti_dsp_section::Filter;
use tutti_units::{Samples, Tail};

use super::*;
use crate::testing::{RATE, magnitude};

fn controls(cutoff: f64, resonance: f64, saturation: DiodeSaturation) -> DiodeLadderControls {
    DiodeLadderControls {
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(resonance).unwrap(),
        drive: Drive::UNITY,
        saturation,
    }
}

fn set(cutoff: f64, resonance: f64, saturation: DiodeSaturation) -> DiodeLadderCoefficients<f64> {
    DiodeLadderCoefficients::new(&controls(cutoff, resonance, saturation), RATE).unwrap()
}

/// The analog diode ladder `1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)` (Zavalishin, equation 5.29) at
/// `s = j tan(pi f / fs) / tan(pi fc / fs)`, the bilinear transform with its corner prewarped at the
/// cutoff, times `drive`.
fn analog(cutoff: f64, resonance: f64, drive: f64, f: f64) -> Complex64 {
    let warp = |hz: f64| (std::f64::consts::PI * hz / RATE.get()).tan();
    let s = Complex64::new(0.0, warp(f) / warp(cutoff));
    let p = Complex64::new(1.0, 0.0) + s;
    let p2 = p * p;
    drive / (8.0 * p2 * p2 - 8.0 * p2 + 1.0 + 17.0 * resonance)
}

fn impulse_response(c: &DiodeLadderCoefficients<f64>, frames: usize) -> Vec<f64> {
    let mut filter = Filter::new(ChannelCount::MONO, *c, Samples::new(1));
    filter.jump_to_target();
    render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &impulse::<f64>(frames),
        4_096,
        |_, b| filter.process(b).unwrap(),
    )
}

/// **The linear render is the analog diode ladder under the prewarped bilinear transform.** The DTFT of the
/// rendered impulse response matches `1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)` (equation 5.29) to 1e-9 of
/// its size at cutoffs from 500 Hz to 12 kHz, resonances from 0 to 0.9 (which is `k` up to 15.3) and six
/// frequencies from 37 Hz to 23 kHz, with a drive of 1.7. The corner is the
/// prewarped one: without the prewarp the response at 12 kHz is off by several percent.
#[test]
fn the_linear_response_is_the_analog_transfer_function() {
    for cutoff in [500.0, 3_000.0, 12_000.0] {
        for resonance in [0.0, 0.4, 0.9] {
            let mut c = set(cutoff, resonance, DiodeSaturation::Linear);
            c.drive = 1.7;
            let h = impulse_response(&c, 80_000);
            for f in [37.0, 400.0, 1_800.0, 6_000.0, 15_000.0, 23_000.0] {
                let w = std::f64::consts::TAU * f / RATE.get();
                let (re, im) = dtft(&h, w);
                let want = analog(cutoff, resonance, 1.7, f);
                let err = magnitude(Complex64::new(re, im) - want);
                assert!(
                    err <= 1e-9 * magnitude(want).max(1.0),
                    "fc {cutoff} res {resonance} at {f}: {err:e} off {want}"
                );
            }
        }
    }
}

/// The DC gain is one (equation 5.27, and the 1/2 gains' purpose): a constant input comes to rest at its own
/// value at resonance 0, and at `1 / (1 + k)` with the loop closed.
#[test]
fn the_dc_gain_is_one_over_one_plus_k() {
    for resonance in [0.0, 0.3, 0.8] {
        let c = set(2_000.0, resonance, DiodeSaturation::Linear);
        let mut state = DiodeLadderState::default();
        let last = (0..20_000).map(|_| c.tick(&mut state, 1.0)).last().unwrap();
        let want = 1.0 / (1.0 + 17.0 * resonance);
        assert!(
            (last - want).abs() < 1e-9,
            "res {resonance}: {last} against {want}"
        );
    }
}

/// **Resonance self-oscillates at `k = 17`, at `1 / sqrt(2)` of the cutoff.** At a resonance of 1 the
/// poles are on the unit circle to 1e-12 and the impulse response does not decay (its energy in the
/// last second is that of the second before to 1e-3: the rounding of the loop solve leaves a drift of 5e-5
/// a second, and a pole at 0.99 would have lost every bit of it) and rings at the frequency where `tan(w / 2) = g /
/// sqrt(2)`, measured from its zero crossings to 1e-4; at 0.99 it decays, and at 17 times 1.01 it
/// grows (the linear model is unstable past the boundary).
#[test]
fn it_self_oscillates_at_a_resonance_of_one() {
    let cutoff = 1_000.0;
    let g = (std::f64::consts::PI * cutoff / RATE.get()).tan();
    let c = set(cutoff, 1.0, DiodeSaturation::Linear);
    let radii: Vec<f64> = c.poles().iter().map(|p| magnitude(*p)).collect();
    assert_eq!(
        radii.iter().filter(|&&r| (r - 1.0).abs() < 1e-12).count(),
        2,
        "{radii:?}"
    );
    assert!(radii.iter().filter(|&&r| r < 0.999).count() == 2);
    let h = impulse_response(&c, 192_000);
    let energy = |from: usize| h[from..from + 48_000].iter().map(|v| v * v).sum::<f64>();
    // After the decaying pair has gone (it is 1e-100 down by frame 96 000).
    assert!((energy(144_000) / energy(96_000) - 1.0).abs() < 1e-3);
    // The frequency from the upward zero crossings of the last second.
    let tail = &h[144_000..];
    let times: Vec<f64> = (0..tail.len() - 1)
        .filter(|&n| tail[n] <= 0.0 && tail[n + 1] > 0.0)
        .map(|n| n as f64 + (-tail[n]) / (tail[n + 1] - tail[n]))
        .collect();
    let measured = (times.len() - 1) as f64 / (times[times.len() - 1] - times[0]) * RATE.get();
    let expected = 2.0 * (g / 2f64.sqrt()).atan() * RATE.get() / std::f64::consts::TAU;
    assert!(
        (measured / expected - 1.0).abs() < 1e-4,
        "{measured} Hz against {expected}"
    );
    // About 707 Hz of a 1000 Hz cutoff (the analog ratio, a little less once prewarped).
    assert!((expected / cutoff - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01);

    assert!(set(cutoff, 0.99, DiodeSaturation::Linear).spectral_radius() < 1.0);
    let mut over = set(cutoff, 1.0, DiodeSaturation::Linear);
    over.k = 17.0 * 1.01;
    assert!(over.spectral_radius() > 1.0);
}

/// The poles are the roots of the characteristic polynomial: `8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k` is zero at
/// the analog pole `s = (z - 1) / (g (z + 1))` of each, and at resonance 0 they are the real
/// `-1 +- sqrt(1/2 +- 1/(2 sqrt 2))` of equation 5.28 mapped through the bilinear transform.
#[test]
fn the_poles_are_the_roots_of_the_characteristic_polynomial() {
    for resonance in [0.0, 0.2, 0.7, 1.0] {
        let c = set(900.0, resonance, DiodeSaturation::Linear);
        for z in c.poles() {
            let s = (z - 1.0) / (c.g * (z + 1.0));
            let p = Complex64::new(1.0, 0.0) + s;
            let residual = magnitude(8.0 * p * p * p * p - 8.0 * p * p + 1.0 + c.k);
            assert!(residual < 1e-9, "res {resonance}: {residual:e} at {z}");
        }
    }
    let c = set(900.0, 0.0, DiodeSaturation::Linear);
    // Equation 5.28: `-1 +- sqrt(1/2 +- 1/(2 sqrt 2))`, the roots of `T4`, less one.
    let roots = [
        (0.5 + 0.5 / 2f64.sqrt()).sqrt(),
        (0.5 - 0.5 / 2f64.sqrt()).sqrt(),
    ];
    for s in [
        -1.0 + roots[0],
        -1.0 - roots[0],
        -1.0 + roots[1],
        -1.0 - roots[1],
    ] {
        let z = (1.0 + c.g * s) / (1.0 - c.g * s);
        assert!(
            c.poles().iter().any(|p| magnitude(*p - z) < 1e-12),
            "pole {s}"
        );
    }
}

/// The saturated model reduces to the linear one for a small signal: a sine of amplitude `1e-4` through
/// the `tanh` model is the linear model's to a relative `1e-6` (the `tanh` takes `A^2 / 3` of the
/// amplitude, `3e-9`).
#[test]
fn the_tanh_model_is_linear_for_a_small_signal() {
    let x: Vec<f64> = sine(4_800, Hz::new(300.0), RATE)
        .iter()
        .map(|v| 1e-4 * v)
        .collect();
    for resonance in [0.0, 0.6, 0.95] {
        let linear = set(800.0, resonance, DiodeSaturation::Linear);
        let tanh = set(800.0, resonance, DiodeSaturation::Tanh);
        let (mut a, mut b) = (DiodeLadderState::default(), DiodeLadderState::default());
        for &v in &x {
            let (ya, yb) = (linear.tick(&mut a, v), tanh.tick(&mut b, v));
            assert!(
                (ya - yb).abs() <= 1e-6 * ya.abs().max(1e-4),
                "res {resonance}: {ya} {yb}"
            );
        }
    }
}

/// **A hot signal matches the continuous diode ladder's differential equation.** The nonlinear ladder of
/// Zavalishin's equation set of section 6.9, driven by a sine of amplitude 6 at 200 Hz with
/// `fc = 300 Hz` and `k = 6` (resonance 0.35), integrated by Radau IIA at 64 times the rate
/// (a step `w h < 1e-3`: exact to its tolerance), against the discrete `tanh` model at the audio rate:
/// the trapezoidal rule's error is `O((w h)^2)` with `w h = 0.039`, so the two agree to 2e-3 of the output's
/// peak over 480 frames. A model that dropped a `tanh`, the 1/2 of an element or the loop's sign is
/// off by tenths.
#[test]
fn a_hot_sine_matches_the_continuous_ode() {
    use tutti_dsp_fixtures::radau5_step;
    let (fc, resonance, amplitude, f) = (300.0, 0.35, 6.0, 200.0);
    let (w, k) = (std::f64::consts::TAU * fc, 17.0 * resonance);
    let x = |t: f64| amplitude * (std::f64::consts::TAU * f * t).sin();
    let rhs = |t: f64, y: &[f64; 4]| -> [f64; 4] {
        let (t12, t23, t34) = (
            (y[0] - y[1]).tanh(),
            (y[1] - y[2]).tanh(),
            (y[2] - y[3]).tanh(),
        );
        [
            w * ((x(t) - k * y[3]).tanh() - t12),
            0.5 * w * (t12 - t23),
            0.5 * w * (t23 - t34),
            0.5 * w * (t34 - y[3].tanh()),
        ]
    };
    let jac = |t: f64, y: &[f64; 4]| -> [[f64; 4]; 4] {
        let sech2 = |v: f64| 1.0 - v.tanh() * v.tanh();
        let (a, b12, b23, b34, b4) = (
            sech2(x(t) - k * y[3]),
            sech2(y[0] - y[1]),
            sech2(y[1] - y[2]),
            sech2(y[2] - y[3]),
            sech2(y[3]),
        );
        [
            [-w * b12, w * b12, 0.0, -w * k * a],
            [0.5 * w * b12, -0.5 * w * (b12 + b23), 0.5 * w * b23, 0.0],
            [0.0, 0.5 * w * b23, -0.5 * w * (b23 + b34), 0.5 * w * b34],
            [0.0, 0.0, 0.5 * w * b34, -0.5 * w * (b34 + b4)],
        ]
    };
    let c = set(fc, resonance, DiodeSaturation::Tanh);
    let (n, h, substeps) = (480usize, 1.0 / RATE.get(), 64);
    let mut state = DiodeLadderState::default();
    let got: Vec<f64> = (0..n)
        .map(|i| c.tick(&mut state, x(i as f64 * h)))
        .collect();
    let mut y = [0.0f64; 4];
    let mut want = Vec::new();
    for i in 0..n {
        for m in 0..substeps {
            let t = i as f64 * h + f64::from(m) * h / f64::from(substeps);
            y = radau5_step(&rhs, &jac, t, &y, h / f64::from(substeps));
        }
        want.push(y[3]);
    }
    // The discrete output at frame `i` is the ladder after the input of frame `i` (at t = i h), the
    // reference's `y(t)` after the substeps of frame `i - 1`: they differ by a frame, so compare the
    // reference one frame back.
    let peak = want.iter().fold(0.0f64, |p, v| p.max(v.abs()));
    assert!(peak > 0.1, "the output sounds: {peak}");
    let worst = (1..n)
        .map(|i| (got[i] - want[i - 1]).abs())
        .fold(0.0, f64::max);
    assert!(worst < 2e-3 * peak, "worst {worst:e} of a peak {peak}");
}

/// Four Newton steps leave the saturated loop converged: the output of a hot, resonant, fast-moving
/// input through four steps is that through twenty to 1e-9.
#[test]
fn four_newton_steps_converge() {
    let c = set(3_000.0, 0.9, DiodeSaturation::Tanh);
    let x: Vec<f64> = noise(4_000, 21).iter().map(|v| 6.0 * v).collect();
    let (mut a, mut b) = (DiodeLadderState::default(), DiodeLadderState::default());
    for &v in &x {
        let ya = c.tick_tanh(&mut a, v);
        let start = c.linear(&b.0, v);
        let (y, _) = c.saturated::<20>(c.g, &b.0, v, start);
        let yb = DiodeLadderCoefficients::<f64>::finish(&mut b, y);
        assert!((ya - yb).abs() < 1e-9, "{ya} {yb}");
    }
}

/// The identity set returns its input, and a retarget from it is a blend of gains.
#[test]
fn the_identity_passes_its_input() {
    let mut state = DiodeLadderState::<f64>::default();
    for x in noise(64, 4) {
        assert_eq!(
            <DiodeLadderCoefficients<f64> as Section>::IDENTITY.tick(&mut state, x),
            x
        );
    }
}

/// A resonance of 1 has an unbounded tail and a lower one a finite tail that covers the ring-out; a
/// cutoff outside (0, Nyquist) is refused by name.
#[test]
fn the_tail_covers_the_ring_out_and_a_bad_cutoff_is_refused() {
    use tutti_dsp_fixtures::assert_tail_covers;
    assert_eq!(
        <DiodeLadderCoefficients<f64> as Section>::tail(
            &set(800.0, 1.0, DiodeSaturation::Linear),
            Db::new(-60.0)
        ),
        Tail::Unbounded
    );
    let c =
        DiodeLadderCoefficients::<f32>::new(&controls(900.0, 0.6, DiodeSaturation::Linear), RATE)
            .unwrap();
    let Tail::Finite(frames) = Section::tail(&c, tutti_dsp_lti::TAIL_FLOOR) else {
        panic!("finite")
    };
    let mut filter = Filter::new(ChannelCount::MONO, c, Samples::new(1));
    filter.jump_to_target();
    let out = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &impulse::<f32>(120_000),
        4_096,
        |_, b| filter.process(b).unwrap(),
    );
    assert_tail_covers(
        "diode ladder",
        &[1.0],
        frames.get(),
        tutti_dsp_lti::TAIL_FLOOR,
        &[&out],
    );
    let run = |x: &[f32]| {
        let mut filter = Filter::new(ChannelCount::MONO, c, Samples::new(1));
        filter.jump_to_target();
        vec![render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            x,
            4_096,
            |_, b| filter.process(b).unwrap(),
        )]
    };
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        "diode ladder",
        &[&out],
        frames.get(),
        tutti_dsp_lti::TAIL_FLOOR,
        frames.get(),
        run,
    );
    for cutoff in [0.0, -1.0, 24_000.0, f64::NAN] {
        assert!(
            DiodeLadderCoefficients::<f64>::new(
                &controls(cutoff, 0.5, DiodeSaturation::Linear),
                RATE
            )
            .is_err()
        );
    }
}

/// A NaN in the input reaches the output and the state, and a `Filter` resets the channel after
/// the block: the next block is the response of a fresh filter.
#[test]
fn a_non_finite_input_is_reset_after_its_block() {
    for saturation in [DiodeSaturation::Linear, DiodeSaturation::Tanh] {
        let c =
            DiodeLadderCoefficients::<f64>::new(&controls(700.0, 0.5, saturation), RATE).unwrap();
        let mut filter = Filter::new(ChannelCount::MONO, c, Samples::new(1));
        filter.jump_to_target();
        let mut x = noise(512, 6);
        x[100] = f64::NAN;
        let run = |filter: &mut Filter<DiodeLadderCoefficients<f64>>, x: &[f64]| {
            render(ChannelCount::MONO, ChannelCount::MONO, x, 512, |_, b| {
                filter.process(b).unwrap();
            })
        };
        assert!(run(&mut filter, &x).iter().any(|v| v.is_nan()));
        let after = noise(512, 7);
        let mut fresh = Filter::new(ChannelCount::MONO, c, Samples::new(1));
        fresh.jump_to_target();
        assert_eq!(run(&mut filter, &after), run(&mut fresh, &after));
    }
}

/// Every frame of the saturated loop solves its four equations, at cutoffs, resonances and drives
/// over the whole working range with a loud input, in the float `F`. The stage outputs are read back
/// as half the sum of the stored values before and after.
fn solves_every_frame<F: Real>(limit: f64) {
    let x = noise(1_024, 11);
    for cutoff in [
        100.0, 4_000.0, 12_000.0, 16_000.0, 20_000.0, 23_000.0, 23_952.0,
    ] {
        for resonance in [0.0, 0.5, 0.9, 1.0] {
            for drive in [1.0, 10.0, 1_000.0] {
                let controls = DiodeLadderControls {
                    drive: Drive::new(drive),
                    ..controls(cutoff, resonance, DiodeSaturation::Tanh)
                };
                let c = DiodeLadderCoefficients::<F>::new(&controls, RATE).unwrap();
                let (g, k): (f64, f64) = (c.g.into(), c.k.into());
                let mut state = DiodeLadderState::default();
                for (i, &v) in x.iter().enumerate() {
                    let before: [f64; 4] = state.get().map(Into::into);
                    c.tick(&mut state, F::from_design(v));
                    let after: [f64; 4] = state.get().map(Into::into);
                    let y = [0, 1, 2, 3].map(|n| 0.5 * (before[n] + after[n]));
                    let driven: f64 = (F::from_design(v) * c.drive).into();
                    let t = [y[0] - y[1], y[1] - y[2], y[2] - y[3], y[3]].map(f64::tanh);
                    let rate = [
                        (driven - k * y[3]).tanh() - t[0],
                        0.5 * (t[0] - t[1]),
                        0.5 * (t[1] - t[2]),
                        0.5 * (t[2] - t[3]),
                    ];
                    for n in 0..4 {
                        let miss = (y[n] - before[n] - g * rate[n]).abs();
                        assert!(
                            miss <= limit,
                            "{cutoff} Hz res {resonance} drive {drive} frame {i} stage {n}: {miss:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_saturated_loop_is_solved_at_every_frame_in_f32() {
    // The stored values and the read-back round to `f32`, which at a state of some hundreds is
    // some `1e-5` in each, times the loop's gain in the first equation.
    solves_every_frame::<f32>(3e-2);
}

#[test]
fn the_saturated_loop_is_solved_at_every_frame_in_f64() {
    solves_every_frame::<f64>(1.1e-3);
}
