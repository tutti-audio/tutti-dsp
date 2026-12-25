use std::f64::consts::{PI, TAU};

use tutti_dsp_fixtures::amplitude_at;
use tutti_units::{Hz, Normalized, PhaseStep, RunningPhase, SampleRate};

use super::*;

const WAVES: [UnisonWave; 4] = [
    UnisonWave::Sine,
    UnisonWave::Saw,
    UnisonWave::Pulse,
    UnisonWave::Triangle,
];

/// `2^32`, the counts of a cycle.
const CYCLE: f64 = 4_294_967_296.0;

fn copies(n: u8) -> UnisonCopies {
    UnisonCopies::new(n).unwrap()
}

fn step(hz: f64, rate: f64) -> OscillatorStep<f32> {
    OscillatorStep::new(Hz::new(hz), SampleRate::new(rate).unwrap())
}

fn width(w: f64) -> PulseWidth {
    PulseWidth::new(Normalized::new(w).unwrap())
}

/// The phases that start the copies at `cycles` times `2^-32` cycles.
fn at_counts(counts: [u32; 8]) -> [RunningPhase; 8] {
    counts.map(|c| RunningPhase::ZERO.wrapping_add(PhaseStep::new(u64::from(c) << 32)))
}

/// A step up of 1 at 0 convolved with the triangle of half width one sample, at `x` samples: the
/// band-limited step of PolyBLEP (Välimäki and Huovilainen).
fn smoothed_step(x: f64) -> f64 {
    match x {
        x if x <= -1.0 => 0.0,
        x if x < 0.0 => (x + 1.0) * (x + 1.0) / 2.0,
        x if x < 1.0 => 1.0 - (1.0 - x) * (1.0 - x) / 2.0,
        _ => 1.0,
    }
}

/// A corner of slope 1 at 0 convolved with the same triangle, less the sharp corner (Esqueda,
/// Välimäki and Bilbao).
fn smoothed_corner_excess(x: f64) -> f64 {
    let a = (1.0 - x.abs()).max(0.0);
    a * a * a / 6.0
}

/// The band-limited value of `wave` at the phase `p` in `0..1`, moving `dp` cycles a sample, with
/// a pulse of width `w` less its mean.
fn closed_form(wave: UnisonWave, p: f64, dp: f64, w: f64) -> f64 {
    match wave {
        UnisonWave::Sine => (TAU * p).sin(),
        UnisonWave::Saw => {
            2.0 * p - 1.0 + 2.0 * (1.0 - smoothed_step(p / dp))
                - 2.0 * smoothed_step((p - 1.0) / dp)
        }
        UnisonWave::Pulse => {
            let pulses: f64 = (-2..=2)
                .map(f64::from)
                .map(|k| smoothed_step((p - k) / dp) - smoothed_step((p - w - k) / dp))
                .sum();
            -1.0 + 2.0 * pulses - (2.0 * w - 1.0)
        }
        UnisonWave::Triangle => {
            let naive = 1.0 - 4.0 * (p - 0.5).abs();
            let corner = |at: f64| smoothed_corner_excess((p - at) / dp);
            naive + 8.0 * dp * (corner(0.0) + corner(1.0) - corner(0.5))
        }
    }
}

/// The largest error of a sample against its closed form, per unit of gain.
const SAMPLE_ERROR: f64 = 4e-7;

/// Every frame of 1, 3 and 8 copies is the sum of the closed forms of the copies, each at its own
/// phase `start + n step` and gain, added to what was in the outputs. The steps are the nearest
/// 32-bit counts, and the copies past the count take no part whatever they are set to.
#[test]
fn the_copies_sum_the_closed_form_of_each() {
    let starts = [
        0,
        3_000_000_000,
        77,
        1 << 31,
        123_456_789,
        4_294_900_000,
        1 << 30,
        999,
    ];
    // Rate, the first copy's frequency, the ratio between neighbours.
    let settings = [
        (48_000.0, 1_234.5, 1.013),
        (192_000.0, 20.0, 1.007),
        (48_000.0, 9_000.0, 1.11),
    ];
    for (rate, hz, ratio) in settings {
        for n in [1u8, 3, 8] {
            for wave in WAVES {
                let w = 0.2;
                let mut target = UnisonTarget {
                    width: width(w),
                    ..UnisonTarget::default()
                };
                let mut counts = [0u32; 8];
                for i in 0..8 {
                    let f = hz * f64::powi(ratio, i as i32);
                    target.steps[i] = step(f, rate);
                    counts[i] = (f / rate * CYCLE).round() as u32;
                    target.left[i] = Gain::new(1.0 / (1.0 + i as f64));
                    target.right[i] = Gain::new(0.125 * i as f64);
                }
                let mut oscillator = UnisonOscillator::new(copies(n));
                oscillator.set(&target);
                oscillator.restart(at_counts(starts));
                let (mut left, mut right) = (vec![0.25f32; 8_192], vec![-0.5f32; 8_192]);
                oscillator.mix_into(wave, &mut left, &mut right);
                let mut mono = UnisonOscillator::new(copies(n));
                mono.set(&target);
                mono.restart(at_counts(starts));
                let mut one = vec![0.0f32; 8_192];
                mono.mix_mono_into(wave, &mut one);
                for frame in 0..left.len() {
                    let (mut l, mut r) = (0.25, -0.5);
                    for i in 0..usize::from(n) {
                        let phase = starts[i].wrapping_add(counts[i].wrapping_mul(frame as u32));
                        let y = closed_form(
                            wave,
                            f64::from(phase) / CYCLE,
                            f64::from(counts[i]) / CYCLE,
                            w,
                        );
                        l += y / (1.0 + i as f64);
                        r += y * 0.125 * i as f64;
                    }
                    // Gains sum to at most 3.5 a side, and the outputs add their own rounding.
                    let bound = SAMPLE_ERROR * 4.0;
                    let at = (rate, n, wave, frame);
                    assert!((f64::from(left[frame]) - l).abs() < bound, "{at:?} left");
                    assert!((f64::from(right[frame]) - r).abs() < bound, "{at:?} right");
                    assert!(
                        (f64::from(one[frame]) - (l - 0.25)).abs() < bound,
                        "{at:?} mono"
                    );
                }
            }
        }
    }
}

/// The stated accuracy, at the longest cycle it is stated for: over a second at 20 Hz and
/// 192 kHz every sample is within 3e-7 of the wave of the nearest 32-bit step, and a narrow
/// pulse, whose falling edge is at a whole count, within 1.2e-6.
#[test]
fn a_second_at_20_hz_and_192_khz_is_within_the_stated_error() {
    let count = (20.0 / 192_000.0 * CYCLE).round() as u32;
    for (wave, w, bound) in [
        (UnisonWave::Sine, 0.5, 3e-7),
        (UnisonWave::Saw, 0.5, 3e-7),
        (UnisonWave::Triangle, 0.5, 3e-7),
        (UnisonWave::Pulse, 0.013, 1.2e-6),
    ] {
        let mut target = UnisonTarget {
            width: width(w),
            ..UnisonTarget::default()
        };
        target.steps[0] = step(20.0, 192_000.0);
        target.left[0] = Gain::UNITY;
        let mut oscillator = UnisonOscillator::new(copies(1));
        oscillator.set(&target);
        let mut out = vec![0.0f32; 192_000];
        oscillator.mix_mono_into(wave, &mut out);
        let mut worst = 0.0f64;
        for (n, &y) in out.iter().enumerate() {
            let p = f64::from(count.wrapping_mul(n as u32)) / CYCLE;
            let expected = closed_form(wave, p, f64::from(count) / CYCLE, w);
            worst = worst.max((f64::from(y) - expected).abs());
        }
        assert!(worst <= bound, "{wave:?}: {worst:e}");
    }
}

/// One copy at a gain of 1 and `k` cycles in 65536 frames, at 65536 Hz, so that the harmonic `m`
/// is the line `m k` Hz of the whole render.
fn periodic(wave: UnisonWave, k: u32, w: f64) -> Vec<f32> {
    let mut target = UnisonTarget {
        width: width(w),
        ..UnisonTarget::default()
    };
    target.steps[0] = step(f64::from(k), 65_536.0);
    target.left[0] = Gain::UNITY;
    let mut oscillator = UnisonOscillator::new(copies(1));
    oscillator.set(&target);
    let mut out = vec![0.0; 65_536];
    oscillator.mix_mono_into(wave, &mut out);
    out
}

/// The amplitude of the harmonic `m` of the plain wave: the Fourier series of the saw
/// `2 / (pi m)`, of the pulse `(4 / (pi m)) |sin(pi m w)|`, of the triangle `8 / (pi m)^2` for
/// odd `m`.
fn series(wave: UnisonWave, m: u32, w: f64) -> f64 {
    let m_f = f64::from(m);
    match wave {
        UnisonWave::Sine => f64::from(u8::from(m == 1)),
        UnisonWave::Saw => 2.0 / (PI * m_f),
        UnisonWave::Pulse => 4.0 / (PI * m_f) * (PI * m_f * w).sin().abs(),
        UnisonWave::Triangle => f64::from(m % 2) * 8.0 / (PI * m_f).powi(2),
    }
}

/// The response of the two-sample polynomial kernel at `f` cycles a sample, `sinc(f)^2`.
fn kernel_response(f: f64) -> f64 {
    let x = PI * f;
    (x.sin() / x).powi(2)
}

fn line(x: &[f32], hz: u32) -> f64 {
    amplitude_at(
        x,
        Hz::new(f64::from(hz)),
        SampleRate::new(65_536.0).unwrap(),
    )
}

#[test]
fn the_low_harmonics_are_the_fourier_series_through_the_kernel() {
    let (k, w) = (331, 0.3);
    for wave in WAVES {
        let out = periodic(wave, k, w);
        for m in 1..=12 {
            // A sine has no edge, so no kernel passes over it.
            let response = match wave {
                UnisonWave::Sine => 1.0,
                _ => kernel_response(f64::from(m * k) / 65_536.0),
            };
            let expected = series(wave, m, w) * response;
            let got = line(&out, m * k);
            assert!(
                (got - expected).abs() < 2e-6,
                "{wave:?} {m}: {got} {expected}"
            );
        }
        let mean = out.iter().map(|&x| f64::from(x)).sum::<f64>() / 65_536.0;
        assert!(mean.abs() < 1e-6, "{wave:?} {mean}");
    }
}

/// A partial above half the sample rate folds back. The plain wave folds it at its whole
/// amplitude; the corrected one at that amplitude times the kernel's response where it stood.
#[test]
fn a_folded_partial_is_the_plain_waves_times_the_kernel() {
    let (k, w) = (4_999, 0.3);
    for wave in [UnisonWave::Saw, UnisonWave::Pulse, UnisonWave::Triangle] {
        let out = periodic(wave, k, w);
        for m in 7..=40 {
            let at = (m * k) % 65_536;
            let folded = at.min(65_536 - at);
            let plain = series(wave, m, w);
            let expected = plain * kernel_response(f64::from(m * k) / 65_536.0);
            let got = line(&out, folded);
            assert!(
                (got - expected).abs() < 2e-6,
                "{wave:?} {m}: {got} {expected}"
            );
            assert!(got <= 0.36 * plain + 2e-6, "{wave:?} {m}: {got} {plain}");
        }
    }
}

/// The pulse has no mean at any width, narrow ones included.
#[test]
fn the_pulse_has_no_mean_at_any_width() {
    for w in [0.0, 0.01, 0.2, 0.5, 0.731, 0.99, 1.0] {
        let mut target = UnisonTarget {
            width: width(w),
            ..UnisonTarget::default()
        };
        // 64 frames a cycle.
        target.steps[0] = step(750.0, 48_000.0);
        target.left[0] = Gain::UNITY;
        let mut oscillator = UnisonOscillator::new(copies(1));
        oscillator.set(&target);
        let mut out = [0.0f32; 64 * 8];
        oscillator.mix_mono_into(UnisonWave::Pulse, &mut out);
        let mean = out.iter().map(|&x| f64::from(x)).sum::<f64>() / out.len() as f64;
        assert!(mean.abs() < 1e-7, "{w}: {mean}");
    }
}

/// While the width and the gain ramp, every frame `n < N` holds `a + n (b - a) / N` and every
/// later one `b`: the pulse less its mean at that width, times that gain. So the mean over the
/// ramp is the analytic one and nothing of `2w - 1` is left in it.
#[test]
fn a_ramp_of_width_and_gain_holds_each_frames_values() {
    const N: usize = 640;
    let steps = 1u32 << 26;
    let (w0, w1, g0, g1) = (0.05, 0.85, 0.25, 1.5);
    let target = |w, g| {
        let mut t = UnisonTarget {
            width: width(w),
            ..UnisonTarget::default()
        };
        t.steps[0] = step(750.0, 48_000.0);
        t.left[0] = Gain::new(g);
        t.right[0] = Gain::new(2.0 - g);
        t
    };
    let mut oscillator = UnisonOscillator::new(copies(1));
    oscillator.set(&target(w0, g0));
    oscillator.ramp_to(&target(w1, g1), Samples::new(N));
    let (mut left, mut right) = ([0.0f32; N + 128], [0.0f32; N + 128]);
    oscillator.mix_into(UnisonWave::Pulse, &mut left, &mut right);
    let (mut got, mut expected) = (0.0, 0.0);
    for n in 0..left.len() {
        let t = n.min(N) as f64 / N as f64;
        let (w, g) = (w0 + t * (w1 - w0), g0 + t * (g1 - g0));
        let p = f64::from(steps.wrapping_mul(n as u32)) / CYCLE;
        let y = closed_form(UnisonWave::Pulse, p, f64::from(steps) / CYCLE, w);
        // The width moves in whole counts, so it is within `N` counts of the line, and the gain
        // adds up in `f32`.
        assert!((f64::from(left[n]) - g * y).abs() < 1e-5, "{n}");
        assert!((f64::from(right[n]) - (2.0 - g) * y).abs() < 1e-5, "{n}");
        got += f64::from(left[n]);
        expected += g * y;
    }
    assert!(
        (got - expected).abs() / (left.len() as f64) < 1e-6,
        "{got} {expected}"
    );
}

/// The step of frame `n < N` of a ramp is `a + n ((b - a) / N)` in whole counts, rounded towards
/// zero, and `b` from the frame `N`: the phase is the sum of the steps before it.
#[test]
fn a_ramp_of_steps_holds_each_frames_step() {
    const N: usize = 1_000;
    for (from, to) in [(200.0, 2_345.6), (2_345.6, 200.0)] {
        let target = |hz| {
            let mut t = UnisonTarget::default();
            t.steps[0] = step(hz, 48_000.0);
            t.left[0] = Gain::UNITY;
            t
        };
        let mut oscillator = UnisonOscillator::new(copies(1));
        oscillator.set(&target(from));
        oscillator.ramp_to(&target(to), Samples::new(N));
        let mut out = [0.0f32; N + 500];
        oscillator.mix_mono_into(UnisonWave::Sine, &mut out);
        let count = |hz: f64| (hz / 48_000.0 * CYCLE).round() as i64;
        let change = (count(to) - count(from)) / N as i64;
        let mut phase = 0u32;
        for (n, &y) in out.iter().enumerate() {
            let expected = (TAU * f64::from(phase) / CYCLE).sin();
            assert!((f64::from(y) - expected).abs() < SAMPLE_ERROR, "{n}");
            let step = if n < N {
                count(from) + n as i64 * change
            } else {
                count(to)
            };
            phase = phase.wrapping_add(step as u32);
        }
    }
}

#[test]
fn a_ramp_of_no_frames_is_at_once_and_a_step_backwards_stops() {
    let mut target = UnisonTarget::default();
    target.left[0] = Gain::UNITY;
    target.steps[0] = step(12_000.0, 48_000.0);
    let mut oscillator = UnisonOscillator::new(copies(1));
    oscillator.ramp_to(&target, Samples::new(0));
    let mut out = [0.0f32; 2];
    oscillator.mix_mono_into(UnisonWave::Sine, &mut out);
    assert_eq!(out, [0.0, 1.0]);
    target.steps[0] = OscillatorStep::signed(Hz::new(-12_000.0), SampleRate::HZ_48000);
    oscillator.set(&target);
    let mut still = [0.0f32; 4];
    oscillator.mix_mono_into(UnisonWave::Sine, &mut still);
    // Half a cycle in, where the two frames left it.
    assert!(still.iter().all(|x| x.abs() < 1e-6), "{still:?}");
}

/// The frames of a render are the same however they are cut into calls, through a ramp and past
/// its end.
#[test]
fn the_cuts_of_a_render_change_nothing() {
    let mut from = UnisonTarget::default();
    let mut to = UnisonTarget {
        width: width(0.9),
        ..UnisonTarget::default()
    };
    for i in 0..8 {
        from.steps[i] = step(300.0 + 7.0 * i as f64, 48_000.0);
        to.steps[i] = step(2_000.0 + 111.0 * i as f64, 48_000.0);
        (from.left[i], from.right[i]) = (Gain::new(0.1), Gain::new(0.3));
        (to.left[i], to.right[i]) = (Gain::new(0.7 - 0.05 * i as f64), Gain::new(0.01));
    }
    for n in [1u8, 8] {
        for wave in WAVES {
            let render = |cuts: &[usize]| {
                let mut oscillator = UnisonOscillator::new(copies(n));
                oscillator.set(&from);
                oscillator.ramp_to(&to, Samples::new(100));
                let (mut left, mut right) = ([0.0f32; 300], [0.0f32; 300]);
                let mut at = 0;
                for &cut in cuts.iter().cycle() {
                    let end = (at + cut).min(300);
                    oscillator.mix_into(wave, &mut left[at..end], &mut right[at..end]);
                    at = end;
                    if at == 300 {
                        break;
                    }
                }
                [left, right].map(|side| side.map(f32::to_bits))
            };
            let whole = render(&[300]);
            for cuts in [&[1][..], &[16], &[15, 0, 17], &[99, 2, 1]] {
                assert_eq!(render(cuts), whole, "{wave:?} {n} {cuts:?}");
            }
        }
    }
}
