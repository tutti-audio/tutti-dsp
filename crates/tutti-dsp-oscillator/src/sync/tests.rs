use tutti_units::{Hz, SampleRate};

use super::*;
use crate::Oscillator;

const RATE: SampleRate = SampleRate::HZ_48000;
const CYCLE_F: f64 = core::f64::consts::TAU;

fn step(hz: f64) -> OscillatorStep<f64> {
    OscillatorStep::new(Hz::new(hz), RATE)
}

fn render(wave: OscillatorWave, master: f64, slave: f64, len: usize) -> Vec<f64> {
    let mut oscillator = SyncedOscillator::new(wave);
    let (m, s) = (step(master), step(slave));
    (0..len).map(|_| oscillator.tick(m, s)).collect()
}

/// The ideal wave of the slave at `phase` cycles.
fn wave_at(wave: OscillatorWave, phase: f64) -> f64 {
    match wave {
        OscillatorWave::Sine => libm::sin(CYCLE_F * phase),
        OscillatorWave::Saw => 2.0 * phase - 1.0,
        OscillatorWave::Square => {
            if phase < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
        OscillatorWave::Triangle => 1.0 - 4.0 * (phase - 0.5).abs(),
    }
}

/// The hard-synced wave with no correction, from its definition: the slave's phase is the time since
/// the master's last wrap, in slave cycles. The reset times are `k / f_master`, between samples.
fn naive(wave: OscillatorWave, master: f64, slave: f64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|n| {
            let master_cycles = n as f64 * master / RATE.get();
            let since = master_cycles.fract() / master; // seconds since the last wrap
            wave_at(wave, (since * slave).fract())
        })
        .collect()
}

const WAVES: [OscillatorWave; 4] = [
    OscillatorWave::Sine,
    OscillatorWave::Saw,
    OscillatorWave::Square,
    OscillatorWave::Triangle,
];

/// **The slave restarts at the master's period.** A saw at 3.3 kHz synced to a master at 1.1 kHz
/// (a reset every 43.6 samples, between samples) is, at every sample more than a sample and a half
/// from a reset and from the saw's own wrap, `2 frac(f_slave * t) - 1` with `t` the time since the
/// last reset: the formula of the definition, not of the code.
#[test]
fn the_slave_restarts_at_each_wrap_of_the_master() {
    let (master, slave) = (1_100.0, 3_300.0);
    let out = render(OscillatorWave::Saw, master, slave, 4_800);
    let want = naive(OscillatorWave::Saw, master, slave, 4_800);
    let mut checked = 0;
    for n in 2..4_800 {
        let nf = n as f64;
        let to_reset = |m: f64| {
            let cycles = nf * m / RATE.get();
            (cycles.fract().min(1.0 - cycles.fract())) / m * RATE.get()
        };
        let own_wrap = (nf * slave / RATE.get()).fract();
        let own = own_wrap.min(1.0 - own_wrap) * RATE.get() / slave;
        if to_reset(master) > 1.5 && own > 1.5 {
            assert!(
                (out[n] - want[n]).abs() < 1e-9,
                "sample {n}: {} {}",
                out[n],
                want[n]
            );
            checked += 1;
        }
    }
    assert!(checked > 3_000, "{checked}");
}

/// The output repeats at the master's period whatever the slave's: master 5 kHz is 9.6 samples, so
/// every 48 samples the output repeats, to the round-off of the phase count.
#[test]
fn the_output_repeats_at_the_masters_period() {
    for wave in WAVES {
        let out = render(wave, 5_000.0, 11_500.0, 48 * 4);
        for n in 48..48 * 3 {
            assert!((out[n] - out[n + 48]).abs() < 1e-9, "{wave:?} sample {n}");
        }
    }
}

/// **The mean over a master period is the area of the waves' pieces.** Master 1 kHz and slave 2.8 kHz:
/// each period holds 2.8 slave cycles, and the reset cuts the third at 0.8. The mean of the
/// corrected output over whole periods is the mean of the ideal wave over 2.8 cycles: the
/// correction of the jump and of the corner is the kernel that leaves the area as it was, so the
/// mean is exact to `f64` for the waves made of straight pieces (the sine is not: its sampled sum over
/// a part of a cycle is not its area). Figures (areas of the last 0.8 of a cycle over 2.8): saw
/// -0.8 * 0.2 / 2.8, square (0.5 - 0.3) / 2.8, triangle 0.12 / 2.8.
#[test]
fn the_mean_over_a_period_is_the_mean_of_the_ideal_wave() {
    for (wave, mean) in [
        (OscillatorWave::Saw, -0.8 * 0.2 / 2.8),
        (OscillatorWave::Square, (0.5 - 0.3) / 2.8),
        (OscillatorWave::Triangle, 0.12 / 2.8),
    ] {
        let out = render(wave, 1_000.0, 2_800.0, 48 * 100);
        // Skip the first period, which starts both phases together.
        let got = out[48..].iter().sum::<f64>() / (out.len() - 48) as f64;
        assert!((got - mean).abs() < 1e-6, "{wave:?}: {got} against {mean}");
    }
}

/// The 48-sample window's power at the lines that are not harmonics of the master (5 kHz, 9.6
/// samples a period, so five periods): what has folded back below Nyquist.
fn alias_power(x: &[f64]) -> f64 {
    let window = &x[x.len() - 48..];
    (1..24)
        .filter(|k| k % 5 != 0)
        .map(|k| {
            let w = CYCLE_F * k as f64 / 48.0;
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

/// **The correction removes the aliasing of the reset.** At a master of 5 kHz and a slave of 7.3 kHz
/// the plain hard sync folds its jump and corner onto the lines between the master's harmonics; the
/// corrected one puts under a tenth of the plain one's power there, for each wave.
#[test]
fn the_reset_folds_back_less_than_the_plain_sync() {
    for wave in WAVES {
        let plain = alias_power(&naive(wave, 5_000.0, 7_300.0, 480));
        let corrected = alias_power(&render(wave, 5_000.0, 7_300.0, 480));
        assert!(
            plain > 1e-3,
            "{wave:?}: the plain sync is expected to alias: {plain}"
        );
        assert!(
            corrected < 0.1 * plain,
            "{wave:?}: {corrected} against {plain}"
        );
    }
}

/// A master that does not move never resets: the output is the plain oscillator's, bit for bit.
#[test]
fn a_stopped_master_leaves_the_plain_oscillator() {
    for wave in WAVES {
        let synced = render(wave, 0.0, 1_234.5, 4_800);
        let mut plain = Oscillator::new(wave);
        let s = step(1_234.5);
        for (n, &y) in synced.iter().enumerate() {
            assert_eq!(y, plain.tick(s), "{wave:?} sample {n}");
        }
    }
}

/// A frequency that is not finite stops that phase.
#[test]
fn a_frequency_that_is_not_finite_stops_its_phase() {
    let mut oscillator = SyncedOscillator::new(OscillatorWave::Saw);
    oscillator.tick(step(1_000.0), step(2_000.0));
    let copy = oscillator;
    oscillator.tick(step(f64::NAN), step(f64::NAN));
    assert_eq!(oscillator, copy);
}

#[test]
fn restart_returns_both_phases_to_zero() {
    let mut oscillator = SyncedOscillator::new(OscillatorWave::Triangle);
    for _ in 0..100 {
        oscillator.tick(step(1_000.0), step(3_000.0));
    }
    oscillator.restart();
    assert_eq!(oscillator, SyncedOscillator::new(OscillatorWave::Triangle));
    assert_eq!(oscillator.wave(), OscillatorWave::Triangle);
}

/// Master and slave at the same frequency from the same phase never differ from the plain
/// oscillator: the reset lands where the slave wraps, and every wave starts its cycle at the phase
/// 0, so the reset changes nothing (the jump and the corner are 0), up to the round-off of the
/// two phases being one count apart.
#[test]
fn equal_frequencies_change_nothing() {
    for wave in WAVES {
        let synced = render(wave, 1_000.0, 1_000.0, 480);
        let mut plain = Oscillator::new(wave);
        let s = step(1_000.0);
        for (n, &y) in synced.iter().enumerate() {
            let p = plain.tick(s);
            assert!((y - p).abs() < 1e-9, "{wave:?} sample {n}: {y} {p}");
        }
    }
}
