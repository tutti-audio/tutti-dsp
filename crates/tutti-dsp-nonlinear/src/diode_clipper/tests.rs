use tutti_dsp_fixtures::{radau5_step, sine as unit_sine};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::testing;

/// The rate the clipper runs at under the default oversampling: 4 times 48 kHz.
const FS: f64 = 192_000.0;

/// The frames a cutoff or drive takes to arrive: 5 ms at the rate.
const STEPS: usize = 960;

fn rate() -> SampleRate {
    SampleRate::new(FS).expect("a rate")
}

/// A mono clipper at `cutoff` hertz and `drive` decibels, landed.
fn clipper(cutoff: f64, drive: f64) -> DiodeClipper<f64> {
    let mut c = DiodeClipper::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
    c.retarget(&DiodeClipperControls {
        cutoff: Hz::new(cutoff),
        drive: ClipperDrive::new(Db::new(drive)).unwrap(),
    })
    .unwrap();
    c.jump_to_target();
    c
}

fn run(c: &mut DiodeClipper<f64>, x: &[f64]) -> Vec<f64> {
    let (mut out, result) = testing::run(&[x.to_vec()], |block| c.process(block));
    result.unwrap();
    out.remove(0)
}

/// A sine of `frequency` hertz and `amplitude`, `n` frames at the clipper's rate.
fn sine(frequency: f64, amplitude: f64, n: usize) -> Vec<f64> {
    unit_sine(n, Hz::new(frequency), rate())
        .into_iter()
        .map(|v| amplitude * v)
        .collect()
}

/// The magnitude of the Fourier coefficient `2 / N sum y e^(-j w n)` of `y` at `f`, for a window of
/// whole periods of `f`.
fn magnitude(y: &[f64], f: f64) -> f64 {
    tutti_dsp_fixtures::amplitude_at(y, Hz::new(f), rate())
}

/// `sinh` and `cosh` of the oracle, independent of the clipper's own.
fn sinh_cosh(u: f64) -> (f64, f64) {
    (u.sinh(), u.cosh())
}

/// A small signal sees the linear RC low-pass with its corner moved to `(1 + beta) f_c` (the
/// diodes' small-signal conductance is `beta` times the resistor's) and a DC gain of
/// `1 / (1 + beta)`: `A(f) = 1 / (1 + beta) / sqrt(1 + (f / f_eff)^2)`. The trapezoid prewarped at
/// `f_c` differs from the analog circuit by the tangent's warp of the frequency ratio,
/// `delta = tan(pi f / fs) f_eff / (tan(pi f_eff / fs) f) - 1` (about `(pi^2 / 3)(f^2 -
/// f_eff^2) / fs^2`), and the gain moves by at most `max R / (1 + R^2)^(3/2) = 0.385` times it.
/// The sinh's cubic term adds `beta u^2 / 6` relative (under `1e-12` at `-80 dBFS`), and the
/// window of whole periods leaves the rounding of the sum.
#[test]
fn a_minus_80_dbfs_sine_sees_the_linear_rc_low_pass_with_the_diodes_conductance() {
    let (cutoff, window) = (1_000.0, 3_072);
    let f_eff = (1.0 + BETA) * cutoff;
    for f in [250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0] {
        let mut c = clipper(cutoff, 0.0);
        let x = sine(f, 1e-4, 2 * window);
        let y = run(&mut c, &x);
        let gain = magnitude(&y[window..], f) / 1e-4;
        let ratio = f / f_eff;
        let analog = 1.0 / (1.0 + BETA) / (1.0 + ratio * ratio).sqrt();
        let pi = core::f64::consts::PI;
        let warp = ((pi * f / FS).tan() * f_eff / ((pi * f_eff / FS).tan() * f) - 1.0).abs();
        let bound = 0.385 * warp + 1e-12;
        assert!(
            (gain - analog).abs() <= bound,
            "{f} Hz: {gain} vs {analog}, bound {bound:e}"
        );
    }
}

/// At a cutoff far above the signal the capacitor is a short and `x = u + beta sinh u`; with
/// `sinh u ~ e^u / 2` its solution is `u = x - omega(x + ln(beta / 2))`, off by at most `beta / 2`
/// in `u` for `u >= 0`. The lag of the RC at the signal is `w / w_c` of the input's slope (the
/// slope of `u` in `x` is under 1), at most `(f / f_c) A` in `u`; the sum is the bound.
#[test]
fn a_slow_sine_follows_the_wright_omega_static_curve_when_the_cutoff_is_far_above_it() {
    let (f, amplitude_u) = (20.0, 12.0);
    let drive_db = 20.0 * (amplitude_u / SCALE).log10();
    let mut c = clipper(1.0e6, drive_db);
    let x = sine(f, 1.0, 3 * 9_600);
    let y = run(&mut c, &x);
    let cutoff = 0.4 * FS;
    let bound = BETA / 2.0 + f / cutoff * amplitude_u;
    let mut worst = 0.0f64;
    for (&y, &x) in y.iter().zip(&x) {
        let xu = x * amplitude_u;
        let static_u = xu.signum() * (xu.abs() - wright_omega(xu.abs() + (BETA / 2.0).ln()));
        worst = worst.max((y * SCALE - static_u).abs());
    }
    assert!(worst <= bound, "{worst:e} > {bound:e}");
    assert!(worst > 1e-5, "the lag is there to see: {worst:e}");
}

/// Radau IIA of three stages and order 5 on `u' = w (x(t) - u - beta sinh u)`
/// ([`tutti_dsp_fixtures::radau5_step`], stage equations to `1e-13` of the largest slope). Its local error is `O((w h)^6)`, under `1e-15`
/// at `w h = 2.5e-3`, so the reference is exact to the Newton tolerance.
struct Radau {
    w: f64,
    amplitude: f64,
    f: f64,
}

impl Radau {
    fn x(&self, t: f64) -> f64 {
        self.amplitude * (core::f64::consts::TAU * self.f * t).sin()
    }

    fn rhs(&self, t: f64, u: f64) -> f64 {
        self.w * (self.x(t) - u - BETA * u.sinh())
    }

    fn step(&self, t: f64, u: f64, h: f64) -> f64 {
        radau5_step(
            &|t, u: &[f64; 1]| [self.rhs(t, u[0])],
            &|_, u: &[f64; 1]| [[-self.w * (1.0 + BETA * u[0].cosh())]],
            t,
            &[u],
            h,
        )[0]
    }
}

/// A 1 kHz sine at +20 dB into a 5 kHz clipper (`u` swings to about 17 against an input of 220)
/// against the circuit's ODE, integrated at 64 times the clipper's rate. The clipper is the
/// trapezoid of step `h = 1 / fs` on the ODE with the corner `w_c (1 + d)`,
/// `d = (w_c h)^2 / 12` (the prewarp), so its error `e` against the ODE at `w_c` obeys
/// `e' = -lambda e + phi`, `phi = (h^2 / 12) u3 + d u1` (the trapezoid's local error rate and
/// the corner's shift; `u1` and `u3` the first and third derivatives of `u`) and `lambda >= w_c
/// (1 + beta cosh(|u| - 0.5))` while `|e| < 0.5` (the slope of the force; asserted). The
/// envelope `E' = -lambda E + |phi|` bounds `|e|` at every sample, stepped along the reference
/// with `u1` and `u3` from the ODE, and the RMS error over one steady-state period is under the
/// envelope's.
#[test]
fn a_hot_1_khz_sine_matches_the_circuit_ode_integrated_at_64_times_the_rate() {
    let (f, cutoff, drive_db) = (1_000.0, 5_000.0, 20.0);
    let amplitude = (drive_db / 20.0 * core::f64::consts::LN_10).exp() * SCALE;
    let w = core::f64::consts::TAU * cutoff;
    let radau = Radau { w, amplitude, f };
    let period = 192;
    let periods = 6;
    let n = period * periods;
    let mut c = clipper(cutoff, drive_db);
    let y = run(&mut c, &sine(f, 1.0, n));
    let h = 1.0 / FS;
    let substeps = 64;
    let hs = h / f64::from(substeps);
    let d = (w * h) * (w * h) / 12.0;
    let (mut u, mut t, mut envelope) = (0.0, 0.0, 0.0f64);
    let (mut sum, mut sum_envelope, mut worst) = (0.0, 0.0, 0.0f64);
    for (i, &sample) in y.iter().enumerate() {
        // The reference at the sample `i`, then 64 steps to the next.
        if i >= (periods - 1) * period {
            let err = sample * SCALE - u;
            sum += err * err;
            sum_envelope += envelope * envelope;
            worst = worst.max(err.abs());
        }
        for _ in 0..substeps {
            let (sinh, cosh) = sinh_cosh(u);
            let u1 = radau.rhs(t, u);
            let xt = core::f64::consts::TAU * f;
            let x1 = amplitude * xt * (xt * t).cos();
            let x2 = -amplitude * xt * xt * (xt * t).sin();
            let u2 = w * (x1 - (1.0 + BETA * cosh) * u1);
            let u3 = w * (x2 - (1.0 + BETA * cosh) * u2 - BETA * sinh * u1 * u1);
            let phi = (h * h / 12.0) * u3.abs() + d * u1.abs();
            let lambda = w * (1.0 + BETA * (u.abs() - 0.5).max(0.0).cosh());
            let decay = (-lambda * hs).exp();
            envelope = envelope * decay + phi * (1.0 - decay) / lambda;
            u = radau.step(t, u, hs);
            t += hs;
        }
    }
    let rms = (sum / period as f64).sqrt();
    let bound = (sum_envelope / period as f64).sqrt();
    assert!(worst < 0.5, "the envelope's premise: {worst}");
    assert!(rms <= bound, "rms {rms:e} > bound {bound:e}");
    assert!(
        rms > bound / 10.0,
        "the bound is tight to a decade: rms {rms:e}, bound {bound:e}"
    );
}

/// The trapezoid's discretized equation `u[n] - u[n-1] = g (F[n-1] + F[n])`, `F = x - u - beta
/// sinh u`, read back from the clipper's own outputs and inputs. Its residual after the cap is
/// the arithmetic's: the cap leaves a Newton error under `1e-24` (see the module), so the
/// residual is the sum of the roundings of the terms, `8 eps` of their sum of magnitudes.
/// Over the drive range, at the default oversampling's rate, at low, mid and the highest
/// cutoff (`g` from `3e-3` to 3), and at `-60 dB` where `u` is near 0, `1e-12` above the
/// floor were the cap one step.
#[test]
fn the_residual_of_the_trapezoid_equation_after_the_cap_is_rounding() {
    let eps = f64::EPSILON;
    for cutoff in [200.0, 5_000.0, 40_000.0, 0.4 * FS] {
        let g = (core::f64::consts::PI * cutoff / FS).tan();
        for drive_db in [-60.0, -20.0, 0.0, 20.0, 40.0, 60.0] {
            let amplitude = 10f64.powf(drive_db / 20.0);
            let gain = amplitude * SCALE;
            for f in [100.0, 3_000.0, 12_000.0] {
                let mut c = clipper(cutoff, drive_db);
                let x_in = sine(f, 1.0, 2_000);
                let y = run(&mut c, &x_in);
                let x: Vec<f64> = x_in.iter().map(|v| v * gain).collect();
                let u: Vec<f64> = y.iter().map(|v| v * SCALE).collect();
                let force = |n: usize| x[n] - u[n] - BETA * u[n].sinh();
                for n in 1..x.len() {
                    let rho = u[n] - u[n - 1] - g * (force(n - 1) + force(n));
                    let size = u[n].abs()
                        + u[n - 1].abs()
                        + g * (x[n].abs()
                            + x[n - 1].abs()
                            + u[n].abs()
                            + u[n - 1].abs()
                            + BETA
                                * (u[n].sinh().abs()
                                    + u[n - 1].sinh().abs()
                                    + u[n].cosh() * u[n].abs()
                                    + u[n - 1].cosh() * u[n - 1].abs()));
                    assert!(
                        rho.abs() <= 8.0 * eps * size,
                        "fc {cutoff}, {drive_db} dB, {f} Hz, n {n}: {rho:e} vs {:e}",
                        8.0 * eps * size
                    );
                }
            }
        }
    }
}

/// The antiparallel pair is odd: a negated input gives exactly the negated output, bit for
/// bit (every step of the solve is odd in its input), over a two-tone hot signal.
#[test]
fn a_negated_input_gives_the_negated_output_bit_for_bit() {
    let x: Vec<f64> = sine(700.0, 0.9, 4_000)
        .iter()
        .zip(sine(4_300.0, 0.4, 4_000))
        .map(|(a, b)| a + b)
        .collect();
    let negated: Vec<f64> = x.iter().map(|v| -v).collect();
    let y = run(&mut clipper(3_000.0, 30.0), &x);
    let z = run(&mut clipper(3_000.0, 30.0), &negated);
    assert!(y.iter().zip(&z).all(|(a, b)| *a == -*b));
    assert!(y.iter().any(|v| v.abs() > 0.1), "the signal is there");
}

/// A sine's steady state is odd under a half period (`u(t + T / 2) = -u(t)`), so it has no
/// even harmonics; the transient decays as `e^(-w_c t)`, gone in the window, and what remains
/// is rounding, `1e-12` of the fundamental.
#[test]
fn a_hot_sine_has_no_even_harmonics() {
    let (f, window) = (1_000.0, 192 * 8);
    let mut c = clipper(5_000.0, 30.0);
    let y = run(&mut c, &sine(f, 1.0, 2 * window));
    let y = &y[window..];
    let fundamental = magnitude(y, f);
    assert!(
        magnitude(y, 3.0 * f) > 0.01 * fundamental,
        "the odd harmonics are there"
    );
    for k in [2.0, 4.0, 6.0, 8.0, 10.0] {
        assert!(magnitude(y, k * f) <= 1e-12 * fundamental, "harmonic {k}");
    }
}

/// With `g <= 1` the linear stage's response is a positive kernel (`(1 - g) / (1 + g) >= 0`)
/// of unit sum, so it never exceeds the input's peak, and the diodes only draw current away.
/// The output is the input's drive times the signal's peak, to the rounding of the scaling,
/// over a sine and a square wave (a step is the worst case for a trapezoid).
#[test]
fn the_output_never_exceeds_the_inputs_peak_when_the_prewarp_is_at_most_one() {
    for cutoff in [500.0, 5_000.0, 40_000.0] {
        for drive_db in [-20.0, 0.0, 20.0, 40.0] {
            let amplitude = 10f64.powf(drive_db / 20.0);
            let sine_wave = sine(1_500.0, 0.8, 3_000);
            let square: Vec<f64> = (0..3_000)
                .map(|i| if (i / 96) % 2 == 0 { 0.8 } else { -0.8 })
                .collect();
            for x in [sine_wave, square] {
                let y = run(&mut clipper(cutoff, drive_db), &x);
                let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                assert!(
                    peak <= amplitude * 0.8 * (1.0 + 8.0 * f64::EPSILON),
                    "{cutoff} Hz {drive_db} dB: {peak}"
                );
            }
        }
    }
}

/// The output decays to the tail floor within `tail` frames of the input stopping: a
/// signal that has reached steady state at DC decays as `c^n`, `c = (1 - g') / (1 + g')`, from
/// `u / (1 + g')`, and `tail` is `ceil(ln floor / ln c) + 1`.
#[test]
fn the_tail_is_the_frames_the_linear_decay_takes_to_reach_the_floor() {
    let controls = DiodeClipperControls {
        cutoff: Hz::new(300.0),
        drive: ClipperDrive::MIN,
    };
    let mut c = clipper(300.0, -60.0);
    let steady = run(&mut c, &vec![1.0; 20_000]);
    let steady_level = *steady.last().unwrap();
    let Tail::Finite(tail) = c.tail_at(&controls, TAIL_FLOOR) else {
        panic!("a finite tail");
    };
    let tail = tail.get();
    let silent = run(&mut c, &vec![0.0; tail]);
    let floor = TAIL_FLOOR.to_amplitude().get();
    assert!(
        silent[tail - 1].abs() <= floor * steady_level.abs(),
        "{} vs {}",
        silent[tail - 1],
        floor * steady_level
    );
    assert!(
        silent[tail / 2].abs() > floor * steady_level.abs(),
        "the floor is not reached in half the tail"
    );
}

/// A cutoff past 0.4 of the rate is limited there and one below the lowest at the lowest; one that is
/// not finite is refused by name, and the clipper is as it was.
#[test]
fn the_cutoff_is_limited_in_its_documented_range_and_refused_when_not_finite() {
    let limited = |cutoff: f64| {
        DiodeClipperControls {
            cutoff: Hz::new(cutoff),
            ..DiodeClipperControls::DEFAULT
        }
        .clamped_cutoff(rate())
        .map(Hz::get)
    };
    assert_eq!(limited(1.0e9), Ok(0.4 * FS));
    assert_eq!(limited(-5.0), Ok(20.0));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = limited(bad).unwrap_err();
        assert_eq!(error.control, "cutoff");
        assert_eq!(error.value.to_bits(), bad.to_bits());
    }
    let mut c = DiodeClipper::<f64>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
    let before = (c.cutoff.target(), c.drive.target());
    let bad = DiodeClipperControls {
        cutoff: Hz::new(f64::NAN),
        drive: ClipperDrive::MAX,
    };
    assert!(c.retarget(&bad).is_err());
    assert_eq!((c.cutoff.target(), c.drive.target()), before);
    assert_eq!(c.tail_at(&bad, TAIL_FLOOR), Tail::Unknown);
}

/// **The drive runs from -60 dB to +60 dB**, the range the solver's residual is stated over:
/// both ends are valid, and a value past either, or not a number, is refused.
#[test]
fn a_drive_takes_exactly_the_documented_range() {
    check_range_contract(&RangeContract {
        new: ClipperDrive::new,
        get: ClipperDrive::get,
        valid: &[Db::new(-60.0), Db::new(12.0), Db::new(60.0)],
        invalid: &[
            Db::new(-60.001),
            Db::new(60.001),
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
    let clamped = |db: f64| ClipperDrive::clamped(Db::new(db)).get().get();
    assert_eq!(clamped(1.0e9), 60.0);
    assert_eq!(clamped(f64::INFINITY), 60.0);
    assert_eq!(clamped(-1.0e9), -60.0);
    assert_eq!(clamped(f64::NEG_INFINITY), -60.0);
    assert_eq!(clamped(f64::NAN), 12.0);
    assert_eq!(clamped(-17.5), -17.5);
}

#[test]
fn a_block_of_another_width_is_refused_before_a_sample_is_touched() {
    let mut c = DiodeClipper::<f64>::new(ChannelCount::STEREO, rate(), Samples::new(STEPS));
    let (out, result) = testing::run(&[vec![0.5f64; 4]], |block| c.process(block));
    assert!(
        matches!(result, Err(BlockMismatch::Input { .. })),
        "{result:?}"
    );
    assert_eq!(out[0], [0.0; 4]);
}

/// The root `u` of the circuit's static equation `u + beta sinh u = x`, by bisection of an
/// increasing function over `0..=x` (`u <= x` since `beta sinh u >= 0`), to the width of `f64`.
fn static_root(x: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, x.abs());
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid + BETA * mid.sinh() < x.abs() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    x.signum() * 0.5 * (lo + hi)
}

/// The frames a constant input runs for to reach `u` at the cutoff: the trapezoid's pole at the
/// operating point is `(1 - g') / (1 + g')` with `g' = g (1 + beta cosh u)`, `-1 + 2 / g'` for a
/// large `g'`, which rings out as `|pole|^n`; `n = 28 / (2 / g')` takes it under `1e-12` of the step.
fn warmup(cutoff: f64, u: f64) -> usize {
    let g = (core::f64::consts::PI * cutoff / FS).tan() * (1.0 + BETA * u.cosh());
    (14.0 * g) as usize + 2_000
}

/// The DC transfer curve. A constant input converges to `u[n] = u[n-1]`, so the force is zero and the
/// trapezoid's solution is the root of `x = u + beta sinh u` exactly, at every cutoff; and with
/// `sinh u ~ e^u / 2` that root is `u = x - omega(x + ln(beta / 2))` (Wright omega), off by at most
/// `beta / 2` (the dropped half of `sinh`, which the solution of the same equation
/// moves by under `beta / 2` for `u >= 0`). Over `x` from `-3` to `19` in `u` units, at three
/// cutoffs.
#[test]
fn the_dc_transfer_curve_is_the_static_diode_equation_and_its_wright_omega_form() {
    for cutoff in [2_000.0, 40_000.0] {
        for want_u in [-12.0, -3.0, -0.5, 0.01, 0.4, 1.0, 3.0, 8.0, 12.0, 19.0] {
            let x_u = want_u + BETA * f64::sinh(want_u);
            // 0 dB drive is one unit of signal at `SCALE` units of `u`: the input is `x_u / SCALE`.
            let mut c = clipper(cutoff, 0.0);
            let n = warmup(cutoff, want_u);
            let y = run(&mut c, &vec![x_u / SCALE; n]);
            let u = y[n - 1] * SCALE;
            assert!(
                (u - want_u).abs() <= 1e-9 * want_u.abs().max(1e-3),
                "cutoff {cutoff}, u {want_u}: {u}"
            );
            let omega_form =
                x_u.signum() * (x_u.abs() - wright_omega(x_u.abs() + (BETA / 2.0).ln()));
            assert!(
                (u - omega_form).abs() <= BETA / 2.0,
                "cutoff {cutoff}, u {want_u}: {u} against the closed form {omega_form}"
            );
        }
    }
    // The helper agrees with the construction it checks.
    assert!((static_root(1.0 + BETA * 1.0f64.sinh()) - 1.0).abs() < 1e-12);
}

/// A NaN, an infinity or a negative infinity inside a block is passed on in that block and
/// forgotten after it: a block of zeros after it is a fresh clipper's, bit for bit.
#[test]
fn a_non_finite_input_does_not_latch() {
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c = clipper(5_000.0, 20.0);
        let mut x = sine(900.0, 0.5, 64);
        x[20] = poison;
        let heard = run(&mut c, &x);
        assert!(heard[20..].iter().any(|v| !v.is_finite()), "{poison}");
        let zeros = vec![0.0; 256];
        let after = run(&mut c, &zeros);
        let fresh = run(&mut clipper(5_000.0, 20.0), &zeros);
        assert!(
            after
                .iter()
                .zip(&fresh)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "after {poison}"
        );
    }
}

/// The render does not depend on where blocks fall: a cutoff and drive in flight give the same
/// bits cut at 1, 7, 16 and 100 frames.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let x = sine(1_300.0, 0.7, 500);
    let render = |cuts: usize| {
        let mut c = clipper(800.0, 0.0);
        c.retarget(&DiodeClipperControls {
            cutoff: Hz::new(9_000.0),
            drive: ClipperDrive::new(Db::new(30.0)).unwrap(),
        })
        .unwrap();
        x.chunks(cuts)
            .flat_map(|piece| run(&mut c, piece))
            .collect::<Vec<f64>>()
    };
    let whole = render(500);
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

/// The cutoff and the drive arrive in `steps` frames and stay: after them a retargeted clipper is
/// one landed on the same controls, bit for bit from the next chunk on.
#[test]
fn a_retarget_arrives_in_its_steps() {
    let mut moved = clipper(800.0, 0.0);
    moved
        .retarget(&DiodeClipperControls {
            cutoff: Hz::new(6_000.0),
            drive: ClipperDrive::new(Db::new(24.0)).unwrap(),
        })
        .unwrap();
    let _ = run(&mut moved, &vec![0.0; STEPS]);
    moved.reset();
    let x = sine(1_000.0, 0.6, 200);
    let landed = run(&mut clipper(6_000.0, 24.0), &x);
    let after = run(&mut moved, &x);
    assert!(
        landed
            .iter()
            .zip(&after)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the controls arrived"
    );
}

/// The declared tail covers the ring-out of a full-scale impulse, burst of noise and step over the
/// cutoffs from 20 Hz to the highest the clipper holds and the drives from -40 dB to +60 dB, at
/// -60 dB and at -120 dB: the last frame above the floor of the render's peak is within the tail.
/// At a hot drive and a high cutoff the pair rings in the trapezoid's stiff mode for tens of
/// frames beyond the linear circuit's pole (measured 43 frames against 11 at 0.4 of the rate and
/// +60 dB), which the tail counts.
#[test]
fn the_tail_covers_the_ring_out() {
    use tutti_dsp_fixtures::tail_stimuli;
    for floor_db in [TAIL_FLOOR, Db::new(-120.0)] {
        for cutoff in [
            20.0,
            100.0,
            300.0,
            1_000.0,
            5_000.0,
            7_000.0,
            10_000.0,
            14_000.0,
            20_000.0,
            40_000.0,
            0.4 * FS,
        ] {
            for drive in [-40.0, 0.0, 12.0, 20.0, 30.0, 40.0, 50.0, 60.0] {
                let c = clipper(cutoff, drive);
                let Tail::Finite(tail) = c.tail(floor_db) else {
                    panic!("a finite tail");
                };
                for (what, x) in tail_stimuli(3_000) {
                    let mut c = clipper(cutoff, drive);
                    let mut padded: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
                    let n = padded.len();
                    padded.resize(n + 2 * tail.get() + 400, 0.0);
                    let out = run(&mut c, &padded);
                    let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    let floor = floor_db.to_amplitude().get() * peak;
                    let last = out.iter().rposition(|v| v.abs() > floor).unwrap();
                    assert!(
                        last <= n - 1 + tail.get(),
                        "{what} at {cutoff} Hz, {drive} dB, floor {floor_db:?}: rings to frame {last}, input ends at {}, tail {}",
                        n - 1,
                        tail.get()
                    );
                }
            }
        }
    }
}

/// The tail moves with the cutoff and the drive it is aimed at, and `tail_at` answers for controls
/// not yet taken without touching the clipper.
#[test]
fn the_tail_is_that_of_the_controls_it_is_aimed_at() {
    let mut c = clipper(300.0, 0.0);
    let slow = DiodeClipperControls {
        cutoff: Hz::new(300.0),
        drive: ClipperDrive::new(Db::new(0.0)).unwrap(),
    };
    assert_eq!(c.tail(TAIL_FLOOR), c.tail_at(&slow, TAIL_FLOOR));
    let fast_hot = DiodeClipperControls {
        cutoff: Hz::new(8_000.0),
        drive: ClipperDrive::MAX,
    };
    let fast_quiet = DiodeClipperControls {
        drive: ClipperDrive::MIN,
        ..fast_hot
    };
    let frames = |t: Tail| t.samples().unwrap().get();
    assert!(frames(c.tail_at(&fast_quiet, TAIL_FLOOR)) < frames(c.tail(TAIL_FLOOR)));
    assert!(frames(c.tail_at(&fast_hot, TAIL_FLOOR)) > frames(c.tail_at(&fast_quiet, TAIL_FLOOR)));
    c.retarget(&fast_hot).unwrap();
    assert_eq!(c.tail(TAIL_FLOOR), c.tail_at(&fast_hot, TAIL_FLOOR));
    // A deeper floor takes longer, and `tail_at` is the tail at that floor.
    let deep = Db::new(-120.0);
    assert!(frames(c.tail(deep)) > frames(c.tail(TAIL_FLOOR)));
    assert_eq!(c.tail(deep), c.tail_at(&fast_hot, deep));
}

/// **`retarget_clamped` reads every cutoff**: a finite one as `retarget` does, an infinity as the
/// bound on its side, a NaN as the default cutoff; the clipper then runs as if built from the
/// limited value, and the checked form still refuses what is not finite.
#[test]
fn retarget_clamped_takes_every_cutoff() {
    let controls_with = |cutoff: f64| DiodeClipperControls {
        cutoff: Hz::new(cutoff),
        drive: ClipperDrive::MAX,
    };
    let target = |controls: &DiodeClipperControls| {
        let mut c = DiodeClipper::<f64>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
        c.retarget_clamped(controls);
        (c.cutoff.target(), c.drive.target())
    };
    let top = DiodeClipperControls::MAX_CUTOFF_FRACTION * FS;
    assert_eq!(
        target(&controls_with(1_000.0)),
        (1_000.0, target(&controls_with(1.0e3)).1)
    );
    assert_eq!(target(&controls_with(f64::INFINITY)).0, top);
    assert_eq!(target(&controls_with(1.0e9)).0, top);
    assert_eq!(target(&controls_with(f64::NEG_INFINITY)).0, 20.0);
    assert_eq!(target(&controls_with(-5.0)).0, 20.0);
    assert_eq!(
        target(&controls_with(f64::NAN)).0,
        DiodeClipperControls::DEFAULT.cutoff.get()
    );
    assert_eq!(top, 0.4 * FS);
    // What the checked form takes, the clamped form takes the same.
    let mut checked = DiodeClipper::<f64>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
    checked.retarget(&controls_with(300.0)).unwrap();
    assert_eq!(
        (checked.cutoff.target(), checked.drive.target()),
        target(&controls_with(300.0))
    );
    assert!(checked.retarget(&controls_with(f64::INFINITY)).is_err());
}

/// Solves `u + beta sinh u = x` by bisection: the circuit's equilibrium, from the figures of the
/// 1N4148 fit of Yeh, Abel and Smith (2007) as the module states them (`I_s` 2.52 nA, `n` 1.752, a
/// thermal voltage of 25.85 mV at 300 K) and `R` 2.2 kOhm, typed here and not read from the module.
/// Returns `(volts, beta)` for a source of `volts_in`.
fn equilibrium(volts_in: f64) -> (f64, f64) {
    let (i_s, n, v_t, r) = (2.52e-9, 1.752, 0.025_85, 2_200.0);
    let nvt = n * v_t;
    let beta = 2.0 * r * i_s / nvt;
    let x = volts_in / nvt;
    let (mut lo, mut hi) = (0.0f64, x);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid + beta * mid.sinh() > x {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    (0.5 * (lo + hi) * nvt, beta)
}

/// The doc's `beta` of about `2.4e-4`, and the equilibrium the 1N4148 fit gives: a constant input
/// converges to the root of `u + beta sinh u = x`, at -60 dB (1 mV, a DC gain of `1 / (1 + beta)`), at
/// 0 dB, and at +12 dB (4 V in). `n`, `I_s` and `R` each move one of these: 1.9 for `n`, 5 nA for
/// `I_s` and 3.3 kOhm for `R` all fail.
#[test]
fn a_constant_input_converges_to_the_1n4148_equilibrium() {
    let (_, beta) = equilibrium(1.0);
    assert!((beta - 2.4e-4).abs() < 0.1e-4, "the doc's beta: {beta}");
    for (drive, volts_in) in [(-60.0, 1.0e-3), (0.0, 1.0), (12.0, 3.981_071_705_534_972_5)] {
        let mut c = clipper(5_000.0, drive);
        let out = run(&mut c, &vec![1.0; 4_096]);
        let (want, _) = equilibrium(volts_in);
        let got = out[4_095];
        assert!(
            (got - want).abs() < 1e-8 * want.max(1.0e-3),
            "{drive} dB: {got} against {want}"
        );
    }
    // The diodes hold a 4 V source to about 0.6 V.
    let (v, _) = equilibrium(3.981_071_705_534_972_5);
    assert!(v > 0.5 && v < 0.7, "{v}");
}

/// At -60 dB the pair is off and the circuit is the one-pole low-pass of the trapezoid with
/// `g' = (1 + beta) tan(pi f_c / f_s)`: `H(z) = b0 (1 + z^-1) / (1 - p z^-1)`, `b0 = g / (1 + g')`, `p = (1 - g') / (1 + g')`, so `h[0] = b0` and `h[n] = 2 b0 p^(n-1) / (1 + g')` after it. The geometric decay
/// to the floor takes `k = ceil(ln 1e-3 / ln |p|)` frames; the tail counts them, one frame for the
/// first frame of the response, which is not on the decay, and one for the stiff mode of a pair
/// that conducts at all. It covers the last frame of the response above the floor.
#[test]
fn the_tail_of_the_linear_circuit_is_its_impulse_response_to_the_floor() {
    for cutoff in [20.0, 100.0, 1_000.0, 5_000.0, 20_000.0, 0.4 * FS] {
        let beta = 2.0 * 2_200.0 * 2.52e-9 / (1.752 * 0.025_85);
        let g = (core::f64::consts::PI * cutoff / FS).tan();
        let gp = (1.0 + beta) * g;
        let (b0, p) = (g / (1.0 + gp), (1.0 - gp) / (1.0 + gp));
        let h = |n: usize| match n {
            0 => b0,
            n => 2.0 * b0 * p.abs().powi(n as i32 - 1) / (1.0 + gp),
        };
        let floor = 1e-3 * h(0).max(h(1));
        let last = (0..40_000).rev().find(|&n| h(n) > floor).unwrap();
        let k = (1e-3f64.ln() / p.abs().ln()).ceil() as usize;
        let c = clipper(cutoff, -60.0);
        assert_eq!(
            c.tail(TAIL_FLOOR),
            Tail::Finite(Samples::new(k + 2)),
            "{cutoff} Hz: the decay is {k} frames"
        );
        assert!(
            k + 2 >= last,
            "{cutoff} Hz: the response rings to frame {last}"
        );
        // The response measured on the render is that response.
        let mut c = clipper(cutoff, -60.0);
        let mut x = vec![0.0; 20_000];
        x[0] = 1.0 / 0.001; // 1 mV after the drive's -60 dB
        let out = run(&mut c, &x);
        let top = out.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let measured_last = out.iter().rposition(|y| y.abs() > 1e-3 * top).unwrap();
        assert!(
            measured_last.abs_diff(last) <= 1,
            "{cutoff} Hz: {measured_last} against {last}"
        );
    }
}

/// The `f32` clipper follows the `f64` one: over a loud sine the two agree to `2e-5` of the output's
/// peak at 20 Hz and +12 dB and to `3e-4` at 0.4 of the rate and +40 dB, where the prewarp
/// `tan(pi f_c / f_s)` near the Nyquist frequency is the least conditioned step (measured `1.7e-5`
/// and `3.0e-4`; the bounds are twice them).
#[test]
fn the_f32_clipper_follows_the_f64_one() {
    for (cutoff, drive, bound) in [
        (20.0, 12.0, 4e-5),
        (5_000.0, 12.0, 1e-6),
        (0.4 * FS, 40.0, 6e-4),
    ] {
        let x = sine(1_000.0, 0.9, 4_800);
        let want = run(&mut clipper(cutoff, drive), &x);
        let mut narrow = DiodeClipper::<f32>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
        narrow
            .retarget(&DiodeClipperControls {
                cutoff: Hz::new(cutoff),
                drive: ClipperDrive::new(Db::new(drive)).unwrap(),
            })
            .unwrap();
        narrow.jump_to_target();
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let (got, result) = testing::run(&[x32], |block| narrow.process(block));
        result.unwrap();
        let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = got[0]
            .iter()
            .zip(&want)
            .fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - w).abs()));
        assert!(
            worst < bound * peak,
            "{cutoff} Hz, {drive} dB: {} of the peak",
            worst / peak
        );
    }
}

/// `reset` clears the signal and ends the glide: a clipper that ran sound, was reset and skipped is one
/// that ran as many frames of silence and jumped to its target there, bit for bit, wherever in a
/// chunk the reset falls.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x = sine(1_000.0, 0.6, 400);
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 301)] {
        let moving = || {
            let mut s = clipper(800.0, 0.0);
            s.retarget(&DiodeClipperControls {
                cutoff: Hz::new(6_000.0),
                drive: ClipperDrive::new(Db::new(24.0)).unwrap(),
            })
            .unwrap();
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

/// Runs `x`, then silence, and returns the frames past `x` the output stays over `floor` of the
/// steady level a constant full-scale input has at `controls`, beside the tail stated as `x` ends.
fn rung_past(
    mut c: DiodeClipper<f64>,
    x: &[f64],
    then: Option<DiodeClipperControls>,
    reference: f64,
    floor: Db,
) -> (usize, usize) {
    run(&mut c, x);
    if let Some(controls) = then {
        c.retarget(&controls).unwrap();
    }
    let stated = c.tail(floor).samples().expect("a finite tail").get();
    let silent = run(&mut c, &vec![0.0; 40_000]);
    let level = floor.to_amplitude().get() * reference;
    let rung = silent
        .iter()
        .rposition(|v| v.abs() > level)
        .map_or(0, |last| last + 1);
    (rung, stated)
}

/// The output of a constant full-scale input once it is steady.
fn steady_level(cutoff: f64, drive: f64) -> f64 {
    let y = run(&mut clipper(cutoff, drive), &vec![1.0; 100_000]);
    y.last().copied().unwrap().abs()
}

/// A full-scale input that alternates each frame winds the trapezoid's state up at a hot drive and
/// a high cutoff, and it unwinds over hundreds of frames.
#[test]
fn the_tail_covers_the_alternating_mode_of_an_alternating_input() {
    let x: Vec<f64> = (0..6_000)
        .map(|n| if n % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let cutoff = 0.4 * FS;
    let reference = steady_level(cutoff, 60.0);
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let (rung, stated) = rung_past(clipper(cutoff, 60.0), &x, None, reference, floor);
        assert!(rung <= stated, "{floor:?}: {rung} against {stated}");
        assert!(stated <= 2 * rung, "{floor:?}: {stated} for {rung}");
    }
}

/// What an earlier harder drive and higher cutoff left in the state is counted while the ramps move
/// to a soft drive and a low cutoff.
#[test]
fn the_tail_counts_what_an_earlier_drive_left_while_the_controls_ramp() {
    let soft = DiodeClipperControls {
        cutoff: Hz::new(300.0),
        drive: ClipperDrive::new(Db::new(-40.0)).unwrap(),
    };
    let x = vec![1.0; 3_000];
    let reference = steady_level(300.0, -40.0);
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let (rung, stated) = rung_past(clipper(300.0, 40.0), &x, Some(soft), reference, floor);
        assert!(rung <= stated, "{floor:?}: {rung} against {stated}");
    }
}

/// A figure kept from an ask over a small state is not given for a larger one made later.
#[test]
fn the_figure_kept_for_a_small_state_is_not_given_for_a_larger_one() {
    let at = |drive: f64| DiodeClipperControls {
        cutoff: Hz::new(300.0),
        drive: ClipperDrive::new(Db::new(drive)).unwrap(),
    };
    let reference = steady_level(300.0, -40.0);
    let mut c = clipper(300.0, -20.0);
    run(&mut c, &vec![1.0; 3_000]);
    c.retarget(&at(-40.0)).unwrap();
    let small = c.tail(TAIL_FLOOR).samples().unwrap().get();
    c.retarget(&at(40.0)).unwrap();
    let (rung, stated) = rung_past(c, &vec![1.0; 3_000], Some(at(-40.0)), reference, TAIL_FLOOR);
    assert!(rung > small, "{rung} is within {small}");
    assert!(rung <= stated, "{rung} against {stated}");
}

/// Finite input gives finite output, at the largest drive and the top of each float.
#[test]
fn a_finite_input_however_loud_gives_a_finite_output() {
    fn run_at<F: Float>(level: f64) {
        let mut c = DiodeClipper::<F>::new(ChannelCount::MONO, rate(), Samples::new(STEPS));
        c.retarget(&DiodeClipperControls {
            cutoff: Hz::new(19_200.0),
            drive: ClipperDrive::MAX,
        })
        .unwrap();
        c.jump_to_target();
        let x: Vec<F> = (0..256)
            .map(|i| F::from_design(if i / 3 % 2 == 0 { level } else { -level }))
            .collect();
        let (out, result) = testing::run(&[x], |block| c.process(block));
        result.unwrap();
        assert!(
            out[0].iter().all(|y| y.is_finite()),
            "{level:e} gives a non-finite sample"
        );
    }
    for level in [1e15, 1e24, 3e38] {
        run_at::<f32>(level);
    }
    for level in [1e150, 1e200, 1e308] {
        run_at::<f64>(level);
    }
}

/// The channels of a clipper are independent: each channel of several is a mono clipper of that
/// channel, bit for bit, with the controls still and ramping, over blocks of odd sizes, through a
/// NaN in one channel and after it.
#[test]
fn each_channel_of_a_clipper_is_a_mono_clipper() {
    for width in [2, 3, 5] {
        let count = ChannelCount::clamped(width);
        let new = |width| DiodeClipper::<f64>::new(width, rate(), Samples::new(48));
        let mut wide = new(count);
        let mut mono = vec![new(ChannelCount::MONO); width];
        for (block, &n) in [1, 15, 33, 7, 65].iter().enumerate() {
            if block == 1 || block == 4 {
                let controls = DiodeClipperControls {
                    cutoff: Hz::new(900.0 * block as f64),
                    drive: ClipperDrive::new(Db::new(6.0 * block as f64)).unwrap(),
                };
                wide.retarget(&controls).unwrap();
                mono.iter_mut().for_each(|c| c.retarget(&controls).unwrap());
            }
            let mut x: Vec<f64> = (0..width)
                .flat_map(|c| sine(700.0 * (c + 1) as f64, 0.8, n + block).split_off(block))
                .collect();
            if block == 2 {
                x[(width - 2) * n + n / 3] = f64::NAN;
            }
            let through = |c: &mut DiodeClipper<f64>, x: &[f64], width| {
                let mut y = vec![0.0; x.len()];
                let mut block = Block::new(
                    Planes::new(x, width).unwrap(),
                    PlanesMut::new(&mut y, width).unwrap(),
                )
                .unwrap();
                c.process(&mut block).unwrap();
                y.iter().map(|y| y.to_bits()).collect::<Vec<_>>()
            };
            let got = through(&mut wide, &x, count);
            for (c, mono) in mono.iter_mut().enumerate() {
                let range = c * n..(c + 1) * n;
                let alone = through(mono, &x[range.clone()], ChannelCount::MONO);
                assert_eq!(got[range], alone, "channel {c} of {width}, block {block}");
            }
        }
    }
}

/// A cutoff passed through while silence runs holds the state back as one in force does: the tail
/// counts it, also after the cutoff has moved up again.
#[test]
fn the_tail_counts_a_cutoff_passed_through_in_silence() {
    let rate = SampleRate::HZ_48000;
    let controls = |cutoff: f64| DiodeClipperControls {
        cutoff: Hz::new(cutoff),
        drive: ClipperDrive::new(Db::new(20.0)).unwrap(),
    };
    let floor = Db::new(-60.0);
    let mut c = DiodeClipper::<f64>::new(ChannelCount::MONO, rate, Samples::new(1));
    c.retarget(&controls(278.9)).unwrap();
    c.jump_to_target();
    run(&mut c, &[1.0; 100]);
    c.retarget(&controls(27.6)).unwrap();
    run(&mut c, &[0.0; 256]);
    c.retarget(&controls(300.0)).unwrap();
    // As a skipper asks: the whole tail, against all the silent frames so far.
    let mut silent = 320;
    run(&mut c, &[0.0; 64]);
    while c.tail(floor).samples().expect("a figure").get() > silent {
        run(&mut c, &[0.0; 64]);
        silent += 64;
    }
    let after = run(&mut c, &[0.0; 4_096]);
    let most = after.iter().fold(0.0f64, |most, y| most.max(y.abs()));
    assert!(most <= floor.to_amplitude().get(), "{most} after {silent}");
}
