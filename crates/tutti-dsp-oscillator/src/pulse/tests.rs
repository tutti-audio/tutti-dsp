use tutti_units::{Hz, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn width(d: f64) -> Normalized {
    Normalized::new(d).unwrap()
}

fn render(hz: f64, len: usize, mut width: impl FnMut(usize) -> f64) -> Vec<f64> {
    let mut oscillator = PulseOscillator::new();
    let step = OscillatorStep::<f64>::new(Hz::new(hz), RATE);
    (0..len)
        .map(|n| oscillator.tick(step, self::width(width(n))))
        .collect()
}

/// The pulse at the same phase and width with no correction: the figure aliasing is measured
/// against.
fn naive(hz: f64, len: usize, d: f64) -> Vec<f64> {
    let inc = hz / RATE.get();
    (0..len)
        .map(|n| {
            let p = (n as f64 * inc).fract();
            if p < d { 1.0 } else { -1.0 }
        })
        .collect()
}

/// **The mean over whole cycles is `2d - 1`.** At 1 kHz (48 samples a cycle) the corrected pulse
/// of each width, whether its edges fall on samples or between them, has that mean: the kernel
/// of the correction is a two-sample triangle, which has no energy at the sample rate, so the
/// sampled sum of a cycle is the area exactly. The ends read -1 and +1.
#[test]
fn the_mean_is_twice_the_duty_cycle_less_one() {
    for d in [0.0, 0.02, 0.1, 0.25, 0.3, 0.5, 0.6180339887, 0.9, 0.98, 1.0] {
        let out = render(1_000.0, 48 * 50, |_| d);
        let mean = out.iter().sum::<f64>() / out.len() as f64;
        assert!((mean - (2.0 * d - 1.0)).abs() < 1e-9, "{d}: {mean}");
    }
}

/// A width of 0 or 1 has no edge: every sample is exactly -1 or +1, at any frequency.
#[test]
fn the_ends_have_no_edge() {
    for hz in [1_000.0, 7_654.3, 23_000.0] {
        assert!(render(hz, 480, |_| 0.0).iter().all(|&y| y == -1.0));
        assert!(render(hz, 480, |_| 1.0).iter().all(|&y| y == 1.0));
    }
}

/// A pulse is high for the first `d` of the cycle and low for the rest: with edges away from the
/// frame it holds exactly +1 and -1.
#[test]
fn a_pulse_is_high_for_its_width_and_low_for_the_rest() {
    let out = render(1_000.0, 48, |_| 0.25);
    for &y in &out[1..11] {
        assert!((y - 1.0).abs() < 1e-12, "{y}");
    }
    for &y in &out[13..47] {
        assert!((y + 1.0).abs() < 1e-12, "{y}");
    }
}

/// At a width of one half the pulse is the plain oscillator's square, sample for sample.
#[test]
fn half_is_the_square() {
    use crate::{Oscillator, OscillatorWave};
    let mut square = Oscillator::new(OscillatorWave::Square);
    let step = OscillatorStep::<f64>::new(Hz::new(1_234.5), RATE);
    let mut pulse = PulseOscillator::new();
    for n in 0..4_800 {
        let (a, b) = (pulse.tick(step, width(0.5)), square.tick(step));
        assert!((a - b).abs() < 1e-12, "sample {n}: {a} {b}");
    }
}

/// The power of the lines of the 48-sample window that are not harmonics of 5 kHz, which the 5
/// kHz pulse at 9.6 samples a cycle repeats in exactly (five cycles): what has folded back.
fn alias_power(x: &[f64]) -> f64 {
    let window = &x[x.len() - 48..];
    (1..24)
        .filter(|k| k % 5 != 0)
        .map(|k| {
            let w = core::f64::consts::TAU * k as f64 / 48.0;
            let (re, im) = window
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(re, im), (n, &v)| {
                    (
                        re + v * libm::cos(w * n as f64),
                        im - v * libm::sin(w * n as f64),
                    )
                });
            (re * re + im * im) / (24.0 * 24.0)
        })
        .sum()
}

/// **The correction removes the aliasing.** A 5 kHz pulse at several widths, whose harmonics fold
/// onto the lines between its own: the corrected pulse puts under a tenth of the plain pulse's
/// power there, 10 dB or more less.
#[test]
fn the_edges_fold_back_much_less_than_the_plain_pulse() {
    for d in [0.1, 0.25, 0.5, 0.7] {
        let plain = alias_power(&naive(5_000.0, 480, d));
        let band_limited = alias_power(&render(5_000.0, 480, |_| d));
        assert!(
            plain > 0.01,
            "{d}: the plain pulse is expected to alias: {plain}"
        );
        assert!(
            band_limited < 0.1 * plain,
            "{d}: {band_limited} against {plain}"
        );
    }
}

/// A width that moves on every sample: a slow sweep from 0.1 to 0.9 (a ramp of 4800 frames) has
/// the mean of its width, `2 mean(d) - 1 = 0` over the whole ramp, and stays within `-1..=1`: a
/// correction moves a sample toward the other level, never past it.
#[test]
fn a_swept_width_moves_the_mean_and_stays_bounded() {
    let sweep = |n: usize| 0.1 + 0.8 * n as f64 / 4_800.0;
    let out = render(1_000.0, 4_800, sweep);
    let mean = out.iter().sum::<f64>() / out.len() as f64;
    assert!(mean.abs() < 2e-2, "{mean}");
    assert!(out.iter().all(|y| y.abs() <= 1.0 + 1e-9));
}

#[test]
fn restart_returns_the_phase_to_zero() {
    let mut oscillator = PulseOscillator::new();
    oscillator.tick(
        OscillatorStep::<f32>::new(Hz::new(1_000.0), RATE),
        width(0.3),
    );
    oscillator.restart();
    assert_eq!(oscillator, PulseOscillator::new());
}

/// A frequency that is not finite holds the phase, as the oscillator's does.
#[test]
fn a_frequency_that_is_not_finite_holds_the_phase() {
    let mut oscillator = PulseOscillator::new();
    oscillator.tick(
        OscillatorStep::<f32>::new(Hz::new(1_000.0), RATE),
        width(0.3),
    );
    let copy = oscillator;
    oscillator.tick(
        OscillatorStep::<f32>::new(Hz::new(f64::NAN), RATE),
        width(0.3),
    );
    assert_eq!(oscillator, copy);
}
