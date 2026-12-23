use core::num::NonZeroUsize;

use tutti_units::{Hz, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn step64(hz: f64) -> OscillatorStep<f64> {
    OscillatorStep::new(Hz::new(hz), RATE)
}

/// A step that rises smoothly over four samples, eight entries to the sample.
fn smooth_table() -> Arc<MinBlepTable> {
    let step: Vec<f64> = (0..=32)
        .map(|j| {
            let x = f64::from(j) / 32.0;
            x * x * (3.0 - 2.0 * x)
        })
        .collect();
    Arc::new(MinBlepTable::new(&step, NonZeroUsize::new(8).unwrap()).unwrap())
}

#[test]
fn the_first_samples_of_a_saw_and_a_square_have_nothing_pending() {
    let mut saw = MinBlepOscillator::new(MinBlepWave::Saw, smooth_table());
    let mut square = MinBlepOscillator::new(MinBlepWave::Square, smooth_table());
    let step = step64(12_000.0);
    let saw: Vec<f64> = (0..3).map(|_| saw.tick(step)).collect();
    assert_eq!(saw, [-1.0, -0.5, 0.0]);
    assert_eq!(square.tick(step), 1.0);
}

/// A free-running saw keeps the naive saw's phase: away from the jump, the span of the table
/// after it, every sample is `2p - 1` for the sample's phase.
#[test]
fn a_free_running_saw_is_the_naive_saw_away_from_its_jumps() {
    let table = smooth_table();
    let span = table.span();
    let mut saw = MinBlepOscillator::new(MinBlepWave::Saw, table);
    let step = step64(1_000.0);
    for n in 0..480usize {
        let y = saw.tick(step);
        let phase = (n % 48) as f64 / 48.0;
        if n % 48 >= span {
            assert!((y - (2.0 * phase - 1.0)).abs() < 1e-12, "{n}: {y}");
        }
    }
}

/// The same for a square, whose edges are at phases 0 and 1/2 of a 48-sample cycle.
#[test]
fn a_free_running_square_is_plus_or_minus_one_away_from_its_edges() {
    let table = smooth_table();
    let span = table.span();
    let mut square = MinBlepOscillator::new(MinBlepWave::Square, table);
    let step = step64(1_000.0);
    for n in 0..480usize {
        let y = square.tick(step);
        let in_cycle = n % 48;
        if in_cycle >= span && in_cycle < 24 {
            assert!((y - 1.0).abs() < 1e-12, "{n}");
        } else if in_cycle >= 24 + span {
            assert!((y + 1.0).abs() < 1e-12, "{n}");
        }
    }
}

/// A jump that falls just before a sample is nearly all taken by then, and one just after the
/// sample before is nearly all still ahead: the band-limited value interpolates the jump.
#[test]
fn a_saw_wrap_places_the_jump_in_the_sample_it_falls_in() {
    // A step of one sample, linear: the correction of the wrap's sample is `-2 (age - 1)`.
    let table = Arc::new(MinBlepTable::new(&[0.0, 1.0], NonZeroUsize::MIN).unwrap());
    let mut saw = MinBlepOscillator::new(MinBlepWave::Saw, table);
    // 0.3 cycles a sample: phases 0, .3, .6, .9, .2 (wrap at 1.0, 1/3 of the way from the
    // sample at .9 to the one at 1.2).
    let step = OscillatorStep::<f64>::new(Hz::new(0.3), SampleRate::new(1.0).unwrap());
    let y: Vec<f64> = (0..5).map(|_| saw.tick(step)).collect();
    // The jump of -2 is `time = (1 - .9) / .3 = 1/3` into the interval, so its age at the wrapped
    // sample is 2/3 and the correction is `-2 (2/3 - 1)`.
    let naive = 2.0 * 0.2 - 1.0;
    assert!((y[4] - (naive + 2.0 / 3.0)).abs() < 1e-9, "{}", y[4]);
    assert!((y[3] - (2.0 * 0.9 - 1.0)).abs() < 1e-9);
}

/// Splitting a run into blocks at any place gives the same bits.
#[test]
fn a_block_split_gives_the_same_samples() {
    let step = step64(1_234.5);
    for wave in [MinBlepWave::Saw, MinBlepWave::Square] {
        let mut whole = MinBlepOscillator::new(wave, smooth_table());
        let mut all = [0.0f64; 500];
        whole.fill(&mut all, step);
        for split in [1, 7, 128, 499] {
            let mut parts = MinBlepOscillator::new(wave, smooth_table());
            let mut out = [0.0f64; 500];
            let (head, tail) = out.split_at_mut(split);
            parts.fill(head, step);
            parts.fill(tail, step);
            assert_eq!(out, all, "{wave:?} split at {split}");
        }
    }
}

/// An independent model of the one-sample linear step: the naive hard-synced saw, and each jump
/// `h` at time `t` adds `h (n - t - 1)` to the sample `n` that follows it within a sample.
fn model(master: f64, slave: f64, frames: usize) -> Vec<f64> {
    // The jumps: the resets at multiples of 1/master, and each wrap of the slave's phase, which
    // restarts from 0 at a reset, between them.
    let mut jumps: Vec<(f64, f64)> = Vec::new();
    let mut resets = Vec::new();
    let mut t = 0.0;
    while t < frames as f64 {
        resets.push(t);
        t += 1.0 / master;
    }
    let phase_at = |time: f64| -> f64 {
        let last = resets.iter().copied().rfind(|&r| r <= time).unwrap();
        ((time - last) * slave).rem_euclid(1.0)
    };
    for (j, &reset) in resets.iter().enumerate().skip(1) {
        let before = ((reset - resets[j - 1]) * slave).rem_euclid(1.0);
        jumps.push((reset, -2.0 * before));
    }
    for (j, &reset) in resets.iter().enumerate() {
        let end = resets.get(j + 1).copied().unwrap_or(frames as f64 + 1.0);
        let mut k = 1.0;
        while reset + k / slave < end {
            jumps.push((reset + k / slave, -2.0));
            k += 1.0;
        }
    }
    (0..frames)
        .map(|n| {
            let time = n as f64;
            let mut y = 2.0 * phase_at(time) - 1.0;
            for &(t, h) in &jumps {
                if t > time - 1.0 && t <= time {
                    y += h * ((time - t) - 1.0);
                }
            }
            y
        })
        .collect()
}

/// The reset is a jump of the wave from its value to -1, placed at the master's wrap, and the
/// slave's own wraps between resets are jumps of -2: against an independent model with a
/// one-sample step.
#[test]
fn a_synced_saw_corrects_the_reset_and_the_slaves_own_wraps() {
    let table = Arc::new(MinBlepTable::new(&[0.0, 1.0], NonZeroUsize::MIN).unwrap());
    let mut oscillator = MinBlepSynced::new(MinBlepWave::Saw, table);
    // The master's period is 4.8 samples and the slave's 3.2258, so no jump falls on a sample.
    let one = SampleRate::new(1.0).unwrap();
    let master = OscillatorStep::<f64>::new(Hz::new(5.0 / 24.0), one);
    let slave = OscillatorStep::<f64>::new(Hz::new(0.31), one);
    let want = model(5.0 / 24.0, 0.31, 120);
    for (n, w) in want.iter().enumerate() {
        let y = oscillator.tick(master, slave);
        assert!((y - w).abs() < 1e-9, "{n}: {y} against {w}");
    }
}

/// With a master that does not move the synced oscillator is the free-running one.
#[test]
fn a_master_that_never_wraps_leaves_the_oscillator_free_running() {
    let step = step64(2_345.0);
    for wave in [MinBlepWave::Saw, MinBlepWave::Square] {
        let mut free = MinBlepOscillator::new(wave, smooth_table());
        let mut synced = MinBlepSynced::new(wave, smooth_table());
        let still = step64(0.0);
        for _ in 0..400 {
            assert_eq!(free.tick(step), synced.tick(still, step));
        }
    }
}

#[test]
fn restart_is_at_phase_0() {
    let step = step64(5_000.0);
    let mut saw = MinBlepOscillator::new(MinBlepWave::Saw, smooth_table());
    let first: Vec<f64> = (0..50).map(|_| saw.tick(step)).collect();
    saw.restart();
    let again: Vec<f64> = (0..50).map(|_| saw.tick(step)).collect();
    assert_eq!(first, again);
}

mod aliasing {
    use core::f64::consts::TAU;

    use tutti_dsp_fir::min_blep_step;

    use super::*;

    const N: usize = 1024;
    /// A frequency of `219 / 1024` cycles a sample (10.27 kHz at 48 kHz): periodic in the window,
    /// and `219` is coprime to `N`, so no folded harmonic falls on another's bin.
    const M: usize = 219;

    fn power(x: &[f64]) -> Vec<f64> {
        (0..N)
            .map(|b| {
                let (mut re, mut im) = (0.0, 0.0);
                for (t, &v) in x.iter().enumerate() {
                    let a = TAU * ((b * t) % N) as f64 / N as f64;
                    re += v * libm::cos(a);
                    im -= v * libm::sin(a);
                }
                re * re + im * im
            })
            .collect()
    }

    /// The power off the harmonics below Nyquist over the power on them, in dB.
    fn alias_db(x: &[f64]) -> f64 {
        let p = power(x);
        let on: Vec<usize> = (1..)
            .map(|h| h * M)
            .take_while(|&b| b < N / 2)
            .flat_map(|b| [b, N - b])
            .collect();
        let signal: f64 = on.iter().map(|&b| p[b]).sum();
        let alias: f64 = (1..N).filter(|b| !on.contains(b)).map(|b| p[b]).sum();
        10.0 * libm::log10(alias / signal)
    }

    fn run(mut tick: impl FnMut() -> f64) -> Vec<f64> {
        for _ in 0..200 {
            tick();
        }
        (0..N).map(|_| tick()).collect()
    }

    /// The naive saw at 10.27 kHz folds its third and higher harmonics (a sum of `1/h^2` of the
    /// power against `1 + 1/4` on the two true ones); minBLEP leaves about -80 dB (the table's 80 dB stopband), 75 dB below the naive saw.
    #[test]
    fn the_saw_aliases_far_less_than_the_naive_saw() {
        let step = step64(M as f64 / N as f64 * 48_000.0);
        let oversampling = NonZeroUsize::new(32).unwrap();
        let designed = min_blep_step(oversampling, NonZeroUsize::new(16).unwrap()).unwrap();
        let table = Arc::new(MinBlepTable::new(&designed, oversampling).unwrap());
        let mut saw = MinBlepOscillator::new(MinBlepWave::Saw, table);
        let blep = alias_db(&run(|| saw.tick(step)));

        let mut phase = RunningPhase::ZERO;
        let naive_saw = alias_db(&run(|| {
            let y = naive(MinBlepWave::Saw, phase.get());
            phase = phase.wrapping_add(step.step);
            y
        }));
        assert!(naive_saw > -10.0, "{naive_saw}");
        assert!(blep < -60.0, "{blep} against {naive_saw}");
    }
}

/// The square's two edges with a one-sample linear step: 0.3 cycles a sample, the fall at the
/// half falls 2/3 of the way from the sample at 0.3 to the one at 0.6 and the rise at the cycle
/// start 1/3 of the way from the sample at 0.9 to the one at 1.2, so each sample after an edge
/// is `naive + h (age - 1)` with `age` 1/3 and 2/3.
#[test]
fn a_square_places_its_fall_and_its_rise() {
    let table = Arc::new(MinBlepTable::new(&[0.0, 1.0], NonZeroUsize::MIN).unwrap());
    let mut square = MinBlepOscillator::new(MinBlepWave::Square, table);
    let step = OscillatorStep::<f64>::new(Hz::new(0.3), SampleRate::new(1.0).unwrap());
    let y: Vec<f64> = (0..5).map(|_| square.tick(step)).collect();
    let want = [1.0, 1.0, -1.0 + 4.0 / 3.0, -1.0, 1.0 - 2.0 / 3.0];
    for (got, want) in y.iter().zip(want) {
        assert!((got - want).abs() < 1e-9, "{y:?}");
    }
}
