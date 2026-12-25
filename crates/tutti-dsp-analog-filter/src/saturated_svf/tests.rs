use num_complex::Complex64;
use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{assert_tail_covers, dtft, impulse, noise, radau5_step, render, sine};
use tutti_dsp_section::Filter;
use tutti_units::{Samples, Tail};

use super::*;
use crate::testing::{RATE, analog_s, crossing_frequency, impulse_response, magnitude};

fn controls(
    output: SaturatedSvfOutput,
    cutoff: f64,
    resonance: f64,
    saturation: SaturatedSvfDamping,
) -> SaturatedSvfControls {
    SaturatedSvfControls {
        output,
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(resonance).unwrap(),
        drive: Drive::UNITY,
        saturation,
    }
}

fn set(
    output: SaturatedSvfOutput,
    cutoff: f64,
    resonance: f64,
    saturation: SaturatedSvfDamping,
) -> SaturatedSvfCoefficients<f64> {
    SaturatedSvfCoefficients::new(&controls(output, cutoff, resonance, saturation), RATE).unwrap()
}

fn morph(m: f64) -> SaturatedSvfOutput {
    SaturatedSvfOutput::Morph(Mix::new(m).unwrap())
}

/// The analog response of an output (section 4.1 for the low-pass `1 / D` and the high-pass `s^2 / D`, `D =
/// s^2 + 2 R s + 1`, `R = 1 - resonance`; the normalized band-pass `2 R s / D`; the morph's weights
/// `min(1, 2 (1 - m))` of the low-pass and `min(1, 2 m)` of the high-pass), times `drive`.
fn analog(
    output: SaturatedSvfOutput,
    cutoff: f64,
    resonance: f64,
    drive: f64,
    f: f64,
) -> Complex64 {
    let s = analog_s(cutoff, f);
    let r = 1.0 - resonance;
    let den = s * s + 2.0 * r * s + 1.0;
    let h = match output {
        SaturatedSvfOutput::Morph(m) => {
            let m = m.get();
            ((2.0 * (1.0 - m)).min(1.0) + (2.0 * m).min(1.0) * s * s) / den
        }
        SaturatedSvfOutput::BandPass => 2.0 * r * s / den,
    };
    h * drive
}

/// **The linear render is the analog state-variable filter under the prewarped bilinear transform.** The DTFT
/// of the rendered impulse response is the analog response to 1e-9 of its size for the low-pass (morph 0),
/// a morph of 0.25, the notch (0.5), the high-pass (1) and the normalized band-pass, at cutoffs from 500 Hz to
/// 12 kHz, resonances 0 to 0.9 and six frequencies from 37 Hz to 23 kHz, with a drive of 1.7.
#[test]
fn the_linear_response_is_the_analog_transfer_function() {
    let outputs = [
        morph(0.0),
        morph(0.25),
        morph(0.5),
        morph(1.0),
        SaturatedSvfOutput::BandPass,
    ];
    for output in outputs {
        for cutoff in [500.0, 3_000.0, 12_000.0] {
            for resonance in [0.0, 0.4, 0.9] {
                let mut c = set(output, cutoff, resonance, SaturatedSvfDamping::Linear);
                c.drive = 1.7;
                let h = impulse_response(c, 80_000);
                for f in [37.0, 400.0, 1_800.0, 6_000.0, 15_000.0, 23_000.0] {
                    let w = std::f64::consts::TAU * f / RATE.get();
                    let (re, im) = dtft(&h, w);
                    let want = analog(output, cutoff, resonance, 1.7, f);
                    let err = magnitude(Complex64::new(re, im) - want);
                    assert!(
                        err <= 1e-9 * magnitude(want).max(1.0),
                        "{output:?} fc {cutoff} res {resonance} at {f}: {err:e} off {want}"
                    );
                }
            }
        }
    }
}

/// The notch of the morph at 1/2 is a zero at the cutoff: the response there is under 1e-9 at any resonance.
#[test]
fn the_notch_is_a_zero_at_the_cutoff() {
    for resonance in [0.0, 0.5, 0.9] {
        let h = impulse_response(
            set(morph(0.5), 2_000.0, resonance, SaturatedSvfDamping::Linear),
            80_000,
        );
        let (re, im) = dtft(&h, std::f64::consts::TAU * 2_000.0 / RATE.get());
        assert!(re.hypot(im) < 1e-9, "res {resonance}: {re} {im}");
    }
}

/// The three outputs add to the input in both models: with the weights of the low-pass, the high-pass and
/// the normalized band-pass all one the output is the input, to 1e-12, through the antisaturator too
/// (`y_HP + y_BP1 + y_LP = x`, section 6.11).
#[test]
fn the_three_outputs_add_to_the_input() {
    let x: Vec<f64> = noise(4_000, 3).iter().map(|v| 5.0 * v).collect();
    for saturation in [SaturatedSvfDamping::Linear, SaturatedSvfDamping::Sinh] {
        let mut c = set(morph(0.0), 1_500.0, 0.8, saturation);
        (c.low, c.high, c.band) = (1.0, 1.0, 1.0);
        let mut state = SaturatedSvfState::default();
        for &v in &x {
            let y = c.tick(&mut state, v);
            assert!(
                (y - v).abs() < 1e-12 * v.abs().max(1.0),
                "{saturation:?}: {y} {v}"
            );
        }
    }
}

/// **Resonance self-oscillates at `R = 0`, at the cutoff.** At a resonance of 1 the poles are on the unit
/// circle to 1e-12 and the linear impulse response does not decay (the energy of the last second is the
/// one before's to 1e-3) and rings at the cutoff to 1e-4; at 0.99 the poles are inside.
#[test]
fn it_self_oscillates_at_a_resonance_of_one() {
    let cutoff = 1_000.0;
    let c = set(morph(0.0), cutoff, 1.0, SaturatedSvfDamping::Linear);
    for p in c.poles() {
        assert!((magnitude(p) - 1.0).abs() < 1e-12, "{p}");
    }
    let h = impulse_response(c, 192_000);
    let energy = |from: usize| h[from..from + 48_000].iter().map(|v| v * v).sum::<f64>();
    assert!((energy(144_000) / energy(96_000) - 1.0).abs() < 1e-3);
    let f = crossing_frequency(&h[96_000..]);
    assert!((f / cutoff - 1.0).abs() < 1e-4, "{f} Hz");
    assert!(set(morph(0.0), cutoff, 0.99, SaturatedSvfDamping::Linear).spectral_radius() < 1.0);
}

/// **The antisaturator keeps the filter bounded where the linear one explodes.** With a damping of -0.3
/// (the analog filter's poles in the right half-plane, `R < 0`: past the self-oscillation point) a kick
/// grows without bound in the linear model (over 1e6 within 20 000 frames) and stays under 50 with the
/// `sinh` in the damping path (section 6.11: the damping grows exponentially with the band-pass state).
#[test]
fn the_antisaturator_bounds_a_filter_past_self_oscillation() {
    let run = |saturation| {
        let mut c = set(morph(0.0), 1_000.0, 1.0, saturation);
        c.damping = -0.3;
        let mut state = SaturatedSvfState::default();
        let mut peak = 0.0f64;
        for n in 0..20_000 {
            let y = c.tick(&mut state, if n == 0 { 1.0 } else { 0.0 });
            peak = peak.max(y.abs());
        }
        peak
    };
    assert!(run(SaturatedSvfDamping::Linear) > 1e6);
    let bounded = run(SaturatedSvfDamping::Sinh);
    assert!(bounded < 50.0 && bounded > 0.5, "{bounded}");
}

/// The saturated model is the linear one for a small signal: a sine of amplitude `1e-4` through the
/// `sinh` damping (`sinh x = x + x^3 / 6`) agrees with the linear model to a relative `1e-6`.
#[test]
fn the_saturated_model_is_linear_for_a_small_signal() {
    let x: Vec<f64> = sine(4_800, Hz::new(300.0), RATE)
        .iter()
        .map(|v| 1e-4 * v)
        .collect();
    for output in [
        morph(0.0),
        morph(0.5),
        morph(1.0),
        SaturatedSvfOutput::BandPass,
    ] {
        for resonance in [0.0, 0.6, 0.95] {
            let linear = set(output, 800.0, resonance, SaturatedSvfDamping::Linear);
            let hot = set(output, 800.0, resonance, SaturatedSvfDamping::Sinh);
            let (mut a, mut b) = (SaturatedSvfState::default(), SaturatedSvfState::default());
            for &v in &x {
                let (ya, yb) = (linear.tick(&mut a, v), hot.tick(&mut b, v));
                assert!(
                    (ya - yb).abs() <= 1e-6 * ya.abs().max(1e-4),
                    "{output:?} res {resonance}: {ya} {yb}"
                );
            }
        }
    }
}

/// **A hot signal matches the continuous state-variable filter's differential equation.** The filter
/// with the antisaturated damping, `y_B' = w y_H`, `y_L' = w y_B`, `y_H = x - 2 ((R - 1) y_B + sinh y_B) -
/// y_L`, driven by a sine of amplitude 4 at 250 Hz, `fc = 300 Hz`, `R = 0.2`, integrated by Radau IIA
/// at 64 times the rate, against the discrete low-pass at the audio rate: the trapezoid's error is
/// `O((w h)^2)`, `w h = 0.039`, so the two agree to 2e-3 of the peak over 480 frames. A model without the `sinh`, with
/// its slope or with `R` for `R - 1` is off by tenths.
#[test]
fn a_hot_sine_matches_the_continuous_ode() {
    let (fc, resonance, amplitude, f) = (300.0, 0.8, 4.0, 250.0);
    let (w, r) = (std::f64::consts::TAU * fc, 1.0 - resonance);
    let x = |t: f64| amplitude * (std::f64::consts::TAU * f * t).sin();
    let rhs = |t: f64, z: &[f64; 2]| -> [f64; 2] {
        let damp = 2.0 * ((r - 1.0) * z[0] + z[0].sinh());
        [w * (x(t) - damp - z[1]), w * z[0]]
    };
    let jac = |_t: f64, z: &[f64; 2]| -> [[f64; 2]; 2] {
        let d = 2.0 * ((r - 1.0) + z[0].cosh());
        [[-w * d, -w], [w, 0.0]]
    };
    let c = set(morph(0.0), fc, resonance, SaturatedSvfDamping::Sinh);
    let (n, h, substeps) = (480usize, 1.0 / RATE.get(), 64);
    let mut state = SaturatedSvfState::default();
    let got: Vec<f64> = (0..n)
        .map(|i| c.tick(&mut state, x(i as f64 * h)))
        .collect();
    let mut z = [0.0f64; 2];
    let mut want = Vec::new();
    for i in 0..n {
        for m in 0..substeps {
            let t = i as f64 * h + f64::from(m) * h / f64::from(substeps);
            z = radau5_step(&rhs, &jac, t, &z, h / f64::from(substeps));
        }
        want.push(z[1]);
    }
    let peak = want.iter().fold(0.0f64, |p, v| p.max(v.abs()));
    assert!(peak > 0.5, "the output sounds: {peak}");
    let worst = (1..n)
        .map(|i| (got[i] - want[i - 1]).abs())
        .fold(0.0, f64::max);
    assert!(worst < 2e-3 * peak, "worst {worst:e} of a peak {peak}");
}

/// Six Newton steps leave the antisaturated loop converged: hot noise through six steps is that through
/// twenty to 1e-9.
#[test]
fn six_newton_steps_converge() {
    let c = set(morph(0.0), 3_000.0, 0.95, SaturatedSvfDamping::Sinh);
    let x: Vec<f64> = noise(4_000, 21).iter().map(|v| 4.0 * v).collect();
    let (mut a, mut b) = (SaturatedSvfState::default(), SaturatedSvfState::default());
    for &v in &x {
        let ya = c.tick(&mut a, v);
        let y_bp = c.band_pass::<20>(&b.0, v);
        let y_lp = c.g * y_bp + b.0[1];
        b.0[0] = y_bp + y_bp - b.0[0];
        b.0[1] = y_lp + y_lp - b.0[1];
        assert!((ya - y_lp).abs() < 1e-9, "{ya} {y_lp}");
    }
}

/// The identity set returns its input.
#[test]
fn the_identity_passes_its_input() {
    let mut state = SaturatedSvfState::<f64>::default();
    for x in noise(64, 4) {
        assert_eq!(
            <SaturatedSvfCoefficients<f64> as Section>::IDENTITY.tick(&mut state, x),
            x
        );
    }
}

/// A resonance of 1 has an unbounded tail and a lower one a finite tail that covers the ring-out; a cutoff
/// outside (0, Nyquist) is refused by name.
#[test]
fn the_tail_covers_the_ring_out_and_a_bad_cutoff_is_refused() {
    let unbounded = set(morph(0.0), 800.0, 1.0, SaturatedSvfDamping::Linear);
    assert_eq!(Section::tail(&unbounded, Db::new(-60.0)), Tail::Unbounded);
    let c = SaturatedSvfCoefficients::<f32>::new(
        &controls(
            SaturatedSvfOutput::BandPass,
            900.0,
            0.6,
            SaturatedSvfDamping::Linear,
        ),
        RATE,
    )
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
        "sem",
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
        "sem",
        &[&out],
        frames.get(),
        tutti_dsp_lti::TAIL_FLOOR,
        frames.get(),
        run,
    );
    for cutoff in [0.0, -1.0, 24_000.0, f64::NAN] {
        assert!(
            SaturatedSvfCoefficients::<f64>::new(
                &controls(morph(0.0), cutoff, 0.5, SaturatedSvfDamping::Linear),
                RATE
            )
            .is_err()
        );
    }
}

/// A NaN in the input reaches the output and the state, and a `Filter` resets the channel after the
/// block: the next block is the response of a fresh filter.
#[test]
fn a_non_finite_input_is_reset_after_its_block() {
    for saturation in [SaturatedSvfDamping::Linear, SaturatedSvfDamping::Sinh] {
        let c = SaturatedSvfCoefficients::<f64>::new(
            &controls(morph(0.3), 700.0, 0.5, saturation),
            RATE,
        )
        .unwrap();
        let run = |filter: &mut Filter<SaturatedSvfCoefficients<f64>>, x: &[f64]| {
            render(ChannelCount::MONO, ChannelCount::MONO, x, 512, |_, b| {
                filter.process(b).unwrap();
            })
        };
        let mut filter = Filter::new(ChannelCount::MONO, c, Samples::new(1));
        filter.jump_to_target();
        let mut x = noise(512, 6);
        x[100] = f64::NAN;
        assert!(run(&mut filter, &x).iter().any(|v| v.is_nan()));
        let after = noise(512, 7);
        let mut fresh = Filter::new(ChannelCount::MONO, c, Samples::new(1));
        fresh.jump_to_target();
        assert_eq!(run(&mut filter, &after), run(&mut fresh, &after));
    }
}

/// `sinh` and `cosh` are within 4 ulp of the `f64` library's `sinh` and `cosh` in `f32`, and within
/// 4 ulp of `f64` of a series or the exponentials where those are exact to it.
#[test]
fn sinh_and_cosh_are_accurate_at_every_size() {
    let mut worst = [0.0f64; 2];
    // From under the smallest `f32` that matters to past any signal.
    for n in 0..=20_000 {
        let magnitude = 10f64.powf(-30.0 + 31.9 * f64::from(n) / 20_000.0);
        for y in [magnitude, -magnitude] {
            let narrow = y as f32;
            let (sinh, cosh) = super::sinh_cosh(narrow);
            let exact = f64::from(narrow);
            for (got, want) in [(sinh, exact.sinh()), (cosh, exact.cosh())] {
                let ulps = (f64::from(got) - want).abs() / want.abs() / f64::from(f32::EPSILON);
                worst[0] = worst[0].max(ulps);
            }
            // In `f64`: the series under 1, the exponentials above, where neither cancels.
            let square = y * y;
            let series = |first: f64, from: u32| {
                let mut term = first;
                let mut sum = first;
                for k in 1..12 {
                    term *= square / f64::from((2 * k + from) * (2 * k + from - 1));
                    sum += term;
                }
                sum
            };
            let want = if magnitude < 1.0 {
                [series(y, 1), series(1.0, 0)]
            } else {
                [(y.exp() - (-y).exp()) / 2.0, (y.exp() + (-y).exp()) / 2.0]
            };
            let (sinh, cosh) = super::sinh_cosh(y);
            for (got, want) in [sinh, cosh].into_iter().zip(want) {
                worst[1] = worst[1].max((got - want).abs() / want.abs() / f64::EPSILON);
            }
        }
    }
    assert!(worst[0] <= 4.0 && worst[1] <= 4.0, "{worst:?} ulp");
}

/// The root of `y slope + 2 g sinh y = rhs` by bisection, the oracle of the loop's solve.
fn bisected(g: f64, slope: f64, rhs: f64) -> f64 {
    let (mut low, mut high) = (0.0f64, (rhs / (2.0 * g)).asinh());
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle * slope + 2.0 * g * middle.sinh() > rhs {
            high = middle;
        } else {
            low = middle;
        }
    }
    low
}

/// The loop's solve reaches the root from a linear solution of any size: cutoffs from 1 Hz to
/// just under Nyquist, dampings 0 to 1 and linear solutions from 0.01 to 1e8, of either sign.
fn solves<F: Real>(within: f64) {
    let gains = (0..48).map(|i| 6.5e-5 * (1.5e4f64 / 6.5e-5).powf(f64::from(i) / 47.0));
    for g in gains.chain([1.0]) {
        for r in [0.0, 0.1, 0.5, 1.0] {
            let slope = 1.0 + g * (2.0 * (r - 1.0) + g);
            for tenth in -20..=80 {
                let linear = 10f64.powf(f64::from(tenth) / 10.0);
                for sign in [1.0, -1.0] {
                    let rhs = linear * (slope + 2.0 * g);
                    let mut c = SaturatedSvfCoefficients::<F>::IDENTITY;
                    c.g = F::from_design(g);
                    c.damping = F::from_design(r);
                    c.saturation = SaturatedSvfDamping::Sinh;
                    let state = [F::from_design(sign * rhs), F::ZERO];
                    let got: f64 = c.band_pass::<NEWTON_STEPS>(&state, F::ZERO).into();
                    let want = sign * bisected(g, slope, rhs);
                    let error = (got - want).abs() / want.abs().max(1.0);
                    assert!(
                        error <= within,
                        "g {g:e} damping {r} linear {linear:e}: {got} for {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_loop_is_solved_however_far_the_linear_solution_is_past_it_in_f32() {
    solves::<f32>(1e-6);
}

#[test]
fn the_loop_is_solved_however_far_the_linear_solution_is_past_it_in_f64() {
    solves::<f64>(1e-14);
}

/// A full-scale sine at a quarter of the rate, driven at [`MAX_DRIVE`](crate::MAX_DRIVE) at each
/// resonance, leaves a finite output whose band-pass state has a `sinh` the float holds.
fn driven_hard_stays_finite<F: Real>() {
    for cutoff in [1.0, 300.0, 12_000.0, 23_999.0] {
        for resonance in [0.0, 0.5, 1.0] {
            let mut controls = controls(morph(0.0), cutoff, resonance, SaturatedSvfDamping::Sinh);
            controls.drive = crate::MAX_DRIVE;
            let c = SaturatedSvfCoefficients::<F>::new(&controls, RATE).unwrap();
            let mut state = SaturatedSvfState::default();
            for n in 0..4_000 {
                let x = F::from_design([0.0, 1.0, 0.0, -1.0][n % 4]);
                let y: f64 = c.tick(&mut state, x).into();
                assert!(
                    y.abs() < 1e5,
                    "cutoff {cutoff} resonance {resonance} frame {n}: {y}"
                );
            }
        }
    }
}

#[test]
fn a_hard_drive_stays_finite_in_both_widths() {
    driven_hard_stays_finite::<f32>();
    driven_hard_stays_finite::<f64>();
}

/// `new` moves a drive past the range into it, as `new_clamped` does.
#[test]
fn new_clamps_the_drive() {
    let with = |drive: f64| {
        let mut c = controls(morph(0.0), 1_000.0, 0.5, SaturatedSvfDamping::Sinh);
        c.drive = Drive::new(drive);
        SaturatedSvfCoefficients::<f64>::new(&c, RATE)
            .unwrap()
            .drive
    };
    assert_eq!(with(1e30), 1000.0);
    assert_eq!(with(-1.0), 0.0);
    assert_eq!(with(f64::NAN), 1.0);
}
