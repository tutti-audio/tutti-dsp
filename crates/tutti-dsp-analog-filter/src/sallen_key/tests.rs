use num_complex::Complex64;
use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{assert_tail_covers, dtft, impulse, noise, radau5_step, render, sine};
use tutti_dsp_section::Filter;
use tutti_units::{Samples, Tail};

use super::*;
use crate::testing::{RATE, analog_s, crossing_frequency, impulse_response, magnitude};

const MODES: [SallenKeyMode; 3] = [
    SallenKeyMode::LowPass,
    SallenKeyMode::BandPass,
    SallenKeyMode::HighPass,
];

fn controls(
    mode: SallenKeyMode,
    cutoff: f64,
    resonance: f64,
    saturation: SallenKeySaturation,
) -> SallenKeyControls {
    SallenKeyControls {
        mode,
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(resonance).unwrap(),
        drive: Drive::UNITY,
        saturation,
    }
}

fn set(
    mode: SallenKeyMode,
    cutoff: f64,
    resonance: f64,
    saturation: SallenKeySaturation,
) -> SallenKeyCoefficients<f64> {
    SallenKeyCoefficients::new(&controls(mode, cutoff, resonance, saturation), RATE).unwrap()
}

fn asinh(linear_part: f64) -> SallenKeySaturation {
    SallenKeySaturation::Asinh {
        linear_part: Normalized::new(linear_part).unwrap(),
    }
}

/// The analog Sallen-Key responses `{1, s, s^2} / (s^2 + (2 - k) s + 1)` (section 5.8, `k = 2 resonance`)
/// at the prewarped `s`, times `drive`.
fn analog(mode: SallenKeyMode, cutoff: f64, resonance: f64, drive: f64, f: f64) -> Complex64 {
    let s = analog_s(cutoff, f);
    let den = s * s + (2.0 - 2.0 * resonance) * s + 1.0;
    let numerator = match mode {
        SallenKeyMode::LowPass => Complex64::new(1.0, 0.0),
        SallenKeyMode::BandPass => s,
        SallenKeyMode::HighPass => s * s,
    };
    numerator / den * drive
}

/// **The linear render is the analog Sallen-Key filter under the prewarped bilinear transform.** The DTFT
/// of the rendered impulse response is `{1, s, s^2} / (s^2 + (2 - k) s + 1)` to 1e-9 of its size for the three
/// modes at cutoffs from 500 Hz to 12 kHz, resonances 0 to 0.9 (`k` to 1.8) and six frequencies
/// from 37 Hz to 23 kHz, with a drive of 1.7.
#[test]
fn the_linear_response_is_the_analog_transfer_function() {
    for mode in MODES {
        for cutoff in [500.0, 3_000.0, 12_000.0] {
            for resonance in [0.0, 0.4, 0.9] {
                let mut c = set(mode, cutoff, resonance, SallenKeySaturation::Linear);
                c.drive = 1.7;
                let h = impulse_response(c, 80_000);
                for f in [37.0, 400.0, 1_800.0, 6_000.0, 15_000.0, 23_000.0] {
                    let w = std::f64::consts::TAU * f / RATE.get();
                    let (re, im) = dtft(&h, w);
                    let want = analog(mode, cutoff, resonance, 1.7, f);
                    let err = magnitude(Complex64::new(re, im) - want);
                    assert!(
                        err <= 1e-9 * magnitude(want).max(1.0),
                        "{mode:?} fc {cutoff} res {resonance} at {f}: {err:e} off {want}"
                    );
                }
            }
        }
    }
}

/// At resonance 0 the low-pass is `1 / (1 + j)^2 = -j / 2` at the cutoff, 6 dB down, and the band-pass has
/// unit gain there at resonance 0 (`s / (1 + s)^2 = 1/2` at `s = j`: a gain of one half).
#[test]
fn the_figures_at_the_cutoff_are_the_analytic_ones() {
    let response_magnitude = |mode| {
        let h = impulse_response(set(mode, 2_000.0, 0.0, SallenKeySaturation::Linear), 40_000);
        let w = std::f64::consts::TAU * 2_000.0 / RATE.get();
        let (re, im) = dtft(&h, w);
        Complex64::new(re, im)
    };
    assert!(
        magnitude(response_magnitude(SallenKeyMode::LowPass) - Complex64::new(0.0, -0.5)) < 1e-9
    );
    assert!(
        magnitude(response_magnitude(SallenKeyMode::BandPass) - Complex64::new(0.5, 0.0)) < 1e-9
    );
    assert!(
        magnitude(response_magnitude(SallenKeyMode::HighPass) - Complex64::new(0.0, 0.5)) < 1e-9
    );
}

/// **Resonance self-oscillates at `k = 2`, at the cutoff.** At a resonance of 1 the poles are on the unit
/// circle to 1e-12 and the impulse response does not decay (the energy of the last second is the
/// one before's to 1e-3) and rings at the cutoff (`tan(w / 2) = g`: `w` is the cutoff's own), measured
/// to 1e-4; at 0.99 the poles are inside and at `k = 2.02` outside.
#[test]
fn it_self_oscillates_at_a_resonance_of_one() {
    let cutoff = 1_000.0;
    let c = set(
        SallenKeyMode::BandPass,
        cutoff,
        1.0,
        SallenKeySaturation::Linear,
    );
    for p in c.poles() {
        assert!((magnitude(p) - 1.0).abs() < 1e-12, "{p}");
    }
    let h = impulse_response(c, 192_000);
    let energy = |from: usize| h[from..from + 48_000].iter().map(|v| v * v).sum::<f64>();
    assert!((energy(144_000) / energy(96_000) - 1.0).abs() < 1e-3);
    let f = crossing_frequency(&h[96_000..]);
    assert!((f / cutoff - 1.0).abs() < 1e-4, "{f} Hz");
    assert!(
        set(
            SallenKeyMode::LowPass,
            cutoff,
            0.99,
            SallenKeySaturation::Linear
        )
        .spectral_radius()
            < 1.0
    );
    let mut over = c;
    over.k = 2.02;
    assert!(over.spectral_radius() > 1.0);
}

/// The poles are the roots of `s^2 + (2 - k) s + 1`: the polynomial vanishes at the analog pole
/// `s = (z - 1) / (g (z + 1))` of each, and at resonance 0 they are the double `s = -1`.
#[test]
fn the_poles_are_the_roots_of_the_characteristic_polynomial() {
    for resonance in [0.0, 0.3, 0.8, 1.0] {
        let c = set(
            SallenKeyMode::LowPass,
            900.0,
            resonance,
            SallenKeySaturation::Linear,
        );
        for z in c.poles() {
            let s = (z - 1.0) / (c.g * (z + 1.0));
            let residual = magnitude(s * s + (2.0 - c.k) * s + 1.0);
            assert!(residual < 1e-9, "res {resonance}: {residual:e} at {z}");
        }
    }
    let c = set(
        SallenKeyMode::LowPass,
        900.0,
        0.0,
        SallenKeySaturation::Linear,
    );
    let z = (1.0 - c.g) / (1.0 + c.g);
    assert!(c.poles().iter().all(|p| magnitude(*p - z) < 1e-12));
}

/// The saturated model is the linear one for a small signal: a sine of amplitude `1e-4` through the
/// `asinh` saturator (`asinh x = x - x^3 / 6`) agrees with the linear model to a relative `1e-6`.
#[test]
fn the_saturated_model_is_linear_for_a_small_signal() {
    let x: Vec<f64> = sine(4_800, Hz::new(300.0), RATE)
        .iter()
        .map(|v| 1e-4 * v)
        .collect();
    for mode in MODES {
        for resonance in [0.0, 0.6, 0.95] {
            let linear = set(mode, 800.0, resonance, SallenKeySaturation::Linear);
            let hot = set(mode, 800.0, resonance, asinh(0.2));
            let (mut a, mut b) = (SallenKeyState::default(), SallenKeyState::default());
            for &v in &x {
                let (ya, yb) = (linear.tick(&mut a, v), hot.tick(&mut b, v));
                assert!(
                    (ya - yb).abs() <= 1e-6 * ya.abs().max(1e-4),
                    "{mode:?} res {resonance}: {ya} {yb}"
                );
            }
        }
    }
}

/// **A hot signal matches the continuous Sallen-Key filter's differential equation.** The low-pass SKF with
/// the saturator `a y + (1 - a) asinh y` in its feedback (`a = 0.2`, `k = 1.8`), `p' = w (x - w_n - p)`,
/// `y' = w (p + w_n - y)` with `w_n = k sat(y)`, driven by a sine of amplitude 5 at 250 Hz, `fc = 300 Hz`,
/// integrated by Radau IIA at 64 times the rate, against the discrete model at the audio rate: the trapezoid's
/// error is `O((w h)^2)`, `w h = 0.039`, so the two agree to 2e-3 of the peak over 480 frames. A model that
/// dropped the saturator, mis-signed the feedback or moved the injection is off by tenths.
#[test]
fn a_hot_sine_matches_the_continuous_ode() {
    let (fc, resonance, amplitude, f, a) = (300.0, 0.9, 5.0, 250.0, 0.2);
    let (w, k) = (std::f64::consts::TAU * fc, 2.0 * resonance);
    let x = |t: f64| amplitude * (std::f64::consts::TAU * f * t).sin();
    let saturate = |y: f64| a * y + (1.0 - a) * y.asinh();
    let dsat = |y: f64| a + (1.0 - a) / (1.0 + y * y).sqrt();
    let rhs = |t: f64, z: &[f64; 2]| -> [f64; 2] {
        let wn = k * saturate(z[1]);
        [w * (x(t) - wn - z[0]), w * (z[0] + wn - z[1])]
    };
    let jac = |_t: f64, z: &[f64; 2]| -> [[f64; 2]; 2] {
        let d = k * dsat(z[1]);
        [[-w, -w * d], [w, w * (d - 1.0)]]
    };
    let c = set(SallenKeyMode::LowPass, fc, resonance, asinh(a));
    let (n, h, substeps) = (480usize, 1.0 / RATE.get(), 64);
    let mut state = SallenKeyState::default();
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
    // The reference after frame `i - 1`'s substeps is the output at time `i h`.
    let worst = (1..n)
        .map(|i| (got[i] - want[i - 1]).abs())
        .fold(0.0, f64::max);
    assert!(worst < 2e-3 * peak, "worst {worst:e} of a peak {peak}");
}

/// Four Newton steps leave the saturated loop converged: a hot noise through four steps is that
/// through twenty to 1e-9, in each mode.
#[test]
fn four_newton_steps_converge() {
    for mode in MODES {
        let c = set(mode, 3_000.0, 0.95, asinh(0.1));
        let x: Vec<f64> = noise(4_000, 21).iter().map(|v| 8.0 * v).collect();
        let (mut a, mut b) = (SallenKeyState::default(), SallenKeyState::default());
        for &v in &x {
            let ya = c.tick(&mut a, v);
            // The same frame with twenty steps: the loop's `w`, then the one-poles.
            let (_, w) = c.output::<20>(&b.0, v);
            let big = c.g / (1.0 + c.g);
            let pole = |s: &mut f64, a: f64| {
                let v = big * (a - *s);
                let lp = *s + v;
                *s = lp + v;
                lp
            };
            let [s1, s2] = &mut b.0;
            let yb = match mode {
                SallenKeyMode::LowPass => {
                    let p = pole(s1, v - w);
                    pole(s2, p + w)
                }
                SallenKeyMode::BandPass => {
                    let p = pole(s1, -w);
                    pole(s2, p + w)
                }
                SallenKeyMode::HighPass => {
                    let p = pole(s1, w - v);
                    let u = p + v;
                    u - pole(s2, u)
                }
            };
            assert!((ya - yb).abs() < 1e-9, "{mode:?}: {ya} {yb}");
        }
    }
}

/// The identity set returns its input.
#[test]
fn the_identity_passes_its_input() {
    let mut state = SallenKeyState::<f64>::default();
    for x in noise(64, 4) {
        assert_eq!(
            <SallenKeyCoefficients<f64> as Section>::IDENTITY.tick(&mut state, x),
            x
        );
    }
}

/// A resonance of 1 has an unbounded tail and a lower one a finite tail that covers the ring-out; a
/// cutoff outside (0, Nyquist) is refused by name.
#[test]
fn the_tail_covers_the_ring_out_and_a_bad_cutoff_is_refused() {
    let unbounded = set(
        SallenKeyMode::LowPass,
        800.0,
        1.0,
        SallenKeySaturation::Linear,
    );
    assert_eq!(Section::tail(&unbounded, Db::new(-60.0)), Tail::Unbounded);
    let c = SallenKeyCoefficients::<f32>::new(
        &controls(
            SallenKeyMode::BandPass,
            900.0,
            0.6,
            SallenKeySaturation::Linear,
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
        "sallen-key",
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
        "sallen-key",
        &[&out],
        frames.get(),
        tutti_dsp_lti::TAIL_FLOOR,
        frames.get(),
        run,
    );
    for cutoff in [0.0, -1.0, 24_000.0, f64::NAN] {
        assert!(
            SallenKeyCoefficients::<f64>::new(
                &controls(
                    SallenKeyMode::LowPass,
                    cutoff,
                    0.5,
                    SallenKeySaturation::Linear
                ),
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
    for saturation in [SallenKeySaturation::Linear, asinh(0.3)] {
        for mode in MODES {
            let c =
                SallenKeyCoefficients::<f64>::new(&controls(mode, 700.0, 0.5, saturation), RATE)
                    .unwrap();
            let run = |filter: &mut Filter<SallenKeyCoefficients<f64>>, x: &[f64]| {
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
            assert_eq!(
                run(&mut filter, &after),
                run(&mut fresh, &after),
                "{mode:?}"
            );
        }
    }
}

/// `asinh` is within 4 ulp at every size: in `f32` of the `f64` library's, in `f64` of the series
/// under 1/2 and of the logarithm above, where it does not cancel.
#[test]
fn asinh_is_accurate_at_every_size() {
    let mut worst = [0.0f64; 2];
    for n in 0..=20_000 {
        let magnitude = 10f64.powf(-30.0 + 36.0 * f64::from(n) / 20_000.0);
        for y in [magnitude, -magnitude] {
            let narrow = y as f32;
            let got = super::asinh(narrow, (1.0 + narrow * narrow).sqrt());
            let want = f64::from(narrow).asinh();
            let ulps = (f64::from(got) - want).abs() / want.abs() / f64::from(f32::EPSILON);
            worst[0] = worst[0].max(ulps);
            let want = if magnitude < 0.5 {
                // `y - y^3/6 + 3 y^5/40 - ...`, the coefficient of each power from the last.
                let (mut term, mut sum) = (y, y);
                for k in 0..30 {
                    let odd = f64::from(2 * k + 1);
                    term *= -y * y * odd * odd / ((odd + 1.0) * (odd + 2.0));
                    sum += term;
                }
                sum
            } else {
                (magnitude + magnitude.hypot(1.0)).ln().copysign(y)
            };
            let got = super::asinh(y, (1.0 + y * y).sqrt());
            worst[1] = worst[1].max((got - want).abs() / want.abs() / f64::EPSILON);
        }
    }
    assert!(worst[0] <= 4.0 && worst[1] <= 4.0, "{worst:?} ulp");
}
