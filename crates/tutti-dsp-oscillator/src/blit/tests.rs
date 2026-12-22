use core::f64::consts::TAU;

use tutti_units::{Hz, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;
const TWO32: f64 = 4_294_967_296.0;

fn step64(hz: f64) -> OscillatorStep<f64> {
    OscillatorStep::new(Hz::new(hz), RATE)
}

/// A step of `cycles` cycles a sample (the rate is 1 Hz).
fn cycles(cycles: f64) -> OscillatorStep<f64> {
    OscillatorStep::new(Hz::new(cycles), SampleRate::new(1.0).unwrap())
}

/// The phase of sample `n`, in cycles, from the exact integer count.
fn phase_of(step: OscillatorStep<f64>, n: u64) -> f64 {
    n.wrapping_mul(step.step.get()) as f64 / (TWO32 * TWO32)
}

/// The number of harmonics `k` with `k f < 1/2`, from the float frequency.
fn harmonics_below_nyquist(f: f64) -> u32 {
    let mut k = 0;
    while f64::from(k + 1) * f < 0.5 - 1e-9 {
        k += 1;
    }
    k
}

/// The `|X_b|` of the DFT of `x`, bins `0..x.len()`, by the definition.
fn dft(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    (0..n)
        .map(|b| {
            let (mut re, mut im) = (0.0, 0.0);
            for (t, &v) in x.iter().enumerate() {
                let a = TAU * ((b * t) % n) as f64 / n as f64;
                re += v * libm::cos(a);
                im -= v * libm::sin(a);
            }
            (re, im)
        })
        .collect()
}

fn magnitude(c: (f64, f64)) -> f64 {
    libm::hypot(c.0, c.1)
}

/// `1 / (1 - a e^{-j theta})`, the leaky integrator's response.
fn integrator(theta: f64) -> (f64, f64) {
    let a = BlitOscillator::LEAK;
    let (re, im) = (1.0 - a * libm::cos(theta), a * libm::sin(theta));
    let d = re * re + im * im;
    (re / d, -im / d)
}

fn mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// The steady-state complex amplitude `c_k` of harmonic `k` of `wave` (the sample is
/// `sum_k Re[c_k e^{j 2 pi k p}]`), from the train's harmonics `f (1 + 2 sum cos)`, the
/// integrator's response and each wave's input of the module docs.
fn harmonic(wave: BlitWave, f: f64, k: u32) -> (f64, f64) {
    let theta = TAU * f64::from(k) * f;
    let h = integrator(theta);
    let scale = |c: (f64, f64), s: f64| (c.0 * s, c.1 * s);
    match wave {
        // Input `2 (f - y)`: harmonic `-4 f cos`.
        BlitWave::Saw => scale(h, -4.0 * f),
        // Input `2 (y(x) - y(x - 1/2))`: `8 f cos` on the odd harmonics.
        BlitWave::Square if k % 2 == 1 => scale(h, 8.0 * f),
        // Second integration of `4 f` times the square.
        BlitWave::Triangle if k % 2 == 1 => scale(mul(h, h), 32.0 * f * f),
        _ => (0.0, 0.0),
    }
}

fn expected(wave: BlitWave, f: f64, p: f64) -> f64 {
    (1..=harmonics_below_nyquist(f))
        .map(|k| {
            let c = harmonic(wave, f, k);
            let a = TAU * f64::from(k) * p;
            c.0 * libm::cos(a) - c.1 * libm::sin(a)
        })
        .sum()
}

const WAVES: [BlitWave; 3] = [BlitWave::Saw, BlitWave::Square, BlitWave::Triangle];

/// **The closed form of the train.** At non-integer periods and at chosen phases the train is
/// `f (1 + 2 sum_{k=1}^{m} cos(2 pi k x))` with `m` the harmonics below Nyquist: the discrete
/// summation formula, summed term by term.
#[test]
fn the_train_is_the_sum_of_its_harmonics() {
    for hz in [1_234.5, 440.0, 5_000.0, 9_999.0, 100.0, 21_000.0] {
        let step = step64(hz);
        let f = hz / 48_000.0;
        let m = harmonics_below_nyquist(f);
        let mut blit = Blit::new();
        for n in 0..700u64 {
            let p = phase_of(step, n);
            let want = f
                * (1.0
                    + 2.0
                        * (1..=m)
                            .map(|k| libm::cos(TAU * f64::from(k) * p))
                            .sum::<f64>());
            let got = blit.tick(step);
            assert!(
                (got - want).abs() < 1e-9,
                "{hz} Hz sample {n}: {got} {want}"
            );
        }
    }
}

/// At a quarter of the rate the second harmonic is Nyquist and is left out: the values are
/// `1/4 + 1/2 cos(2 pi x)` at `x = 0, 1/4, 1/2, 3/4`.
#[test]
fn a_harmonic_at_nyquist_is_never_added() {
    let mut blit = Blit::new();
    let step = step64(12_000.0);
    let got: Vec<f64> = (0..8).map(|_| blit.tick(step)).collect();
    for (n, &y) in got.iter().enumerate() {
        let want = [0.75, 0.25, -0.25, 0.25][n % 4];
        assert!((y - want).abs() < 1e-12, "{n}: {y}");
    }
}

/// At Nyquist (a period of two samples) no harmonic fits: the train is the constant `1/2`.
#[test]
fn at_nyquist_the_train_is_its_mean() {
    let mut blit = Blit::new();
    let step = step64(24_000.0);
    for _ in 0..6 {
        assert!((blit.tick(step) - 0.5).abs() < 1e-12);
    }
}

/// **The spectrum of one period.** At 1 kHz (48 samples a cycle) the DFT of one period has
/// magnitude 1 (the unit area, `f N`) at DC and at every harmonic 1 to 23, and 0 at the bin of
/// Nyquist: the harmonics below Nyquist, flat, and nothing else.
#[test]
fn one_period_has_the_harmonics_below_nyquist_flat() {
    let mut blit = Blit::new();
    let step = step64(1_000.0);
    let x: Vec<f64> = (0..48).map(|_| blit.tick(step)).collect();
    let bins = dft(&x);
    for (b, &c) in bins.iter().enumerate() {
        let want = if b == 24 { 0.0 } else { 1.0 };
        assert!(
            (magnitude(c) - want).abs() < 1e-9,
            "bin {b}: {}",
            magnitude(c)
        );
    }
}

/// The same at a frequency that is not a divisor of the period: 7 cycles in 1000 samples, `m = 71`.
/// Bins at multiples of 7 up to 497 are 7 (`f N`), every other bin is 0.
#[test]
fn seven_cycles_in_a_thousand_samples_have_only_the_harmonics() {
    let mut blit = Blit::new();
    let step = cycles(0.007);
    let x: Vec<f64> = (0..1000).map(|_| blit.tick(step)).collect();
    for (b, &c) in dft(&x).iter().enumerate() {
        let folded = b.min(1000 - b);
        let harmonic = folded % 7 == 0 && folded <= 497;
        let want = if harmonic { 7.0 } else { 0.0 };
        assert!(
            (magnitude(c) - want).abs() < 1e-8,
            "bin {b}: {}",
            magnitude(c)
        );
    }
}

/// The mean of the train over whole cycles is `f`: unit area a cycle.
#[test]
fn the_train_has_unit_area_a_cycle() {
    let mut blit = Blit::new();
    let step = step64(1_000.0);
    let sum: f64 = (0..48 * 10).map(|_| blit.tick(step)).sum();
    assert!((sum - 10.0).abs() < 1e-9, "{sum}");
}

/// **The DC of each integrated wave.** In the steady state each has no DC offset, whatever the
/// start state: the mean over whole cycles is 0, to the leak's transient `a^n`.
#[test]
fn the_integrated_waves_have_no_dc() {
    for wave in WAVES {
        for hz in [1_000.0, 1_234.5] {
            let step = step64(hz);
            let mut oscillator = BlitOscillator::new(wave);
            for _ in 0..800_000 {
                oscillator.tick(step);
            }
            // 1 kHz: 48 samples a cycle; 1234.5 Hz: 96 cycles in 3733 + ... use many cycles.
            let len = 48 * 800;
            let mean = (0..len).map(|_| oscillator.tick(step)).sum::<f64>() / len as f64;
            // The partial cycle at 1234.5 Hz leaves up to one cycle of ripple over `len`.
            assert!(mean.abs() < 1e-3, "{wave:?} {hz}: {mean}");
            if hz == 1_000.0 {
                assert!(mean.abs() < 1e-9, "{wave:?}: {mean}");
            }
        }
    }
}

/// A start from a state far from the steady state (the integrator's state after a loud wave
/// at another frequency) forgets it: the leak removes the DC.
#[test]
fn the_leak_forgets_a_start_offset() {
    let mut oscillator = BlitOscillator::new(BlitWave::Saw);
    oscillator.first = 40.0;
    let step = step64(1_000.0);
    for _ in 0..800_000 {
        oscillator.tick(step);
    }
    let len = 48 * 100;
    let mean = (0..len).map(|_| oscillator.tick(step)).sum::<f64>() / len as f64;
    assert!(mean.abs() < 1e-9, "{mean}");
}

/// **The closed form at chosen phases.** After the leak's transient the wave is
/// `sum_k Re[c_k e^{j 2 pi k p}]` with `c_k` the train's harmonic times the integrator's response
/// (the half-sample advance is in the response): checked sample by sample at non-integer
/// periods, for each wave.
#[test]
fn the_waves_are_the_partial_sums_of_the_integrated_train() {
    for wave in WAVES {
        for hz in [1_234.5, 440.0, 5_000.0, 9_999.0, 21_000.0] {
            let step = step64(hz);
            let f = hz / 48_000.0;
            let mut oscillator = BlitOscillator::new(wave);
            for n in 0..800_000u64 {
                let y = oscillator.tick(step);
                if n >= 700_000 && n % 97 == 0 {
                    // The sample at index `n` is the integrator after adding the impulses of
                    // phase `p`; the response's `e^{j theta}` aligns at the same `p`.
                    let want = expected(wave, f, phase_of(step, n));
                    assert!(
                        (y - want).abs() < 1e-8,
                        "{wave:?} {hz} Hz n={n}: {y} {want}"
                    );
                }
            }
        }
    }
}

/// **The ideal wave, to the integrator's stated deviation.** The steady-state saw's harmonic `k` is
/// `2 f / sin(pi k f)` against the ideal `2 / (pi k)`: a boost of `x / sin x` with `x = pi k f`,
/// measured on the DFT of 50 cycles in 1000 samples, within the leak's own `1 / sqrt(a)`, 2.5e-4; the square's is `4 f / sin x` on the odd
/// harmonics, the triangle's `8 f^2 / sin^2 x`.
#[test]
fn the_harmonics_fall_as_one_over_k_with_the_integrators_boost() {
    let f = 0.05;
    for (wave, odd_only) in [
        (BlitWave::Saw, false),
        (BlitWave::Square, true),
        (BlitWave::Triangle, true),
    ] {
        let mut oscillator = BlitOscillator::new(wave);
        let step = cycles(f);
        for _ in 0..800_000 {
            oscillator.tick(step);
        }
        let x: Vec<f64> = (0..1000).map(|_| oscillator.tick(step)).collect();
        let bins = dft(&x);
        for k in 1..10u32 {
            let amplitude = 2.0 * magnitude(bins[50 * k as usize]) / 1000.0;
            let arg = core::f64::consts::PI * f64::from(k) * f;
            let ideal = match wave {
                BlitWave::Saw => 2.0 / (core::f64::consts::PI * f64::from(k)),
                BlitWave::Square => 4.0 / (core::f64::consts::PI * f64::from(k)),
                _ => 8.0 / (core::f64::consts::PI * f64::from(k)).powi(2),
            };
            let (ideal, boost) = if odd_only && k % 2 == 0 {
                (0.0, 1.0)
            } else if wave == BlitWave::Triangle {
                (ideal, (arg / libm::sin(arg)).powi(2))
            } else {
                (ideal, arg / libm::sin(arg))
            };
            assert!(
                (amplitude - ideal * boost).abs() < 3e-4 * ideal * boost + 1e-12,
                "{wave:?} {k}: {amplitude} {}",
                ideal * boost
            );
        }
    }
}

/// **No aliasing.** At 337 cycles in 1000 samples (a period under three samples) only one
/// harmonic is below Nyquist, so a wave with no energy above Nyquist has energy only in the
/// bins of the fundamental (337 and 663). The BLIT waves have none elsewhere; the naive waves,
/// as the paper's figures 2 and 3 show, have a great deal.
#[test]
fn the_waves_have_nothing_off_the_harmonics_where_the_naive_waves_alias() {
    let step = cycles(0.337);
    for wave in WAVES {
        let mut oscillator = BlitOscillator::new(wave);
        for _ in 0..800_000 {
            oscillator.tick(step);
        }
        let x: Vec<f64> = (0..1000).map(|_| oscillator.tick(step)).collect();
        let naive: Vec<f64> = (800_000..801_000u64)
            .map(|n| {
                let p = ((n * 337) % 1000) as f64 / 1000.0;
                match wave {
                    BlitWave::Saw => 2.0 * p - 1.0,
                    BlitWave::Square => {
                        if p < 0.5 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    BlitWave::Triangle => 1.0 - 4.0 * (p - 0.5).abs(),
                }
            })
            .collect();
        let off = |x: &[f64]| -> f64 {
            let bins = dft(x);
            let total: f64 = bins.iter().map(|&c| magnitude(c).powi(2)).sum();
            let off: f64 = bins
                .iter()
                .enumerate()
                .filter(|&(b, _)| b != 337 && b != 663)
                .map(|(_, &c)| magnitude(c).powi(2))
                .sum();
            off / total
        };
        let (ours, theirs) = (off(&x), off(&naive));
        assert!(ours < 1e-12, "{wave:?}: {ours}");
        assert!(
            theirs > 1e-3 && theirs > ours * 1e6,
            "{wave:?}: naive {theirs}"
        );
    }
}

/// The three waves have the phase of the plain oscillator: the saw jumps down and the square
/// is high in the first half and the triangle is lowest at the start, as figures of the ideal
/// waves (sampled away from the discontinuities, within the ripple of the upper harmonics'
/// boost, 2%).
#[test]
fn the_waves_have_the_phase_of_the_plain_oscillator() {
    let step = step64(100.0);
    let render = |wave| {
        let mut oscillator = BlitOscillator::new(wave);
        for _ in 0..801_600 {
            oscillator.tick(step);
        }
        // 801_600 is 1670 cycles of 480 samples: back at phase 0.
        (0..480)
            .map(|_| oscillator.tick(step))
            .collect::<Vec<f64>>()
    };
    let saw = render(BlitWave::Saw);
    assert!((saw[120] + 0.5).abs() < 0.02 && (saw[360] - 0.5).abs() < 0.02);
    let square = render(BlitWave::Square);
    assert!((square[120] - 1.0).abs() < 0.1 && (square[360] + 1.0).abs() < 0.1);
    let tri = render(BlitWave::Triangle);
    assert!(tri[120].abs() < 0.03 && (tri[240] - 1.0).abs() < 0.03 && (tri[0] + 1.0).abs() < 0.03);
}

/// A stopped, NaN or negative frequency has no period: the train is 0 and the waves decay from
/// their start state, finite.
#[test]
fn a_stopped_phase_is_finite() {
    for hz in [0.0, -5.0, f64::NAN, f64::INFINITY * 0.0] {
        let step = step64(hz);
        assert_eq!(Blit::new().tick(step), 0.0);
        for wave in WAVES {
            let mut oscillator = BlitOscillator::new(wave);
            for _ in 0..100 {
                assert!(oscillator.tick(step).is_finite());
            }
        }
    }
}

/// The two float widths agree to `f32`'s resolution, and `restart` begins the wave again.
#[test]
fn f32_follows_f64_and_restart_begins_again() {
    for wave in WAVES {
        let mut a = BlitOscillator::new(wave);
        let mut b = BlitOscillator::new(wave);
        let s32 = OscillatorStep::<f32>::new(Hz::new(1_234.5), RATE);
        let s64 = step64(1_234.5);
        let first: Vec<f64> = (0..300).map(|_| a.tick(s64)).collect();
        for &want in &first {
            assert!((f64::from(b.tick(s32)) - want).abs() < 2e-3);
        }
        a.restart();
        assert_eq!(a.wave(), wave);
        let again: Vec<f64> = (0..300).map(|_| a.tick(s64)).collect();
        assert_eq!(first, again);
    }
}

/// A vibrato (440 Hz, 5% deep at 5 Hz, the step rebuilt every sample) keeps the saw and the
/// square bounded by their ripple at constant frequency, and their mean near 0: a smoothly
/// changing frequency leaves only a small offset for the leak to remove. The triangle, which
/// integrates the square again, is not covered by this: the same vibrato takes it to 14 (against
/// 1.18 at constant frequency), as the type docs say.
#[test]
fn a_vibrato_keeps_the_saw_and_the_square_bounded() {
    for wave in [BlitWave::Saw, BlitWave::Square] {
        let mut oscillator = BlitOscillator::new(wave);
        let (mut peak, mut sum) = (0.0f64, 0.0f64);
        for n in 0..48_000u32 * 4 {
            let hz = 440.0 * (1.0 + 0.05 * libm::sin(TAU * 5.0 * f64::from(n) / 48_000.0));
            let y = oscillator.tick(step64(hz));
            if n >= 48_000 {
                peak = peak.max(y.abs());
                sum += y;
            }
        }
        let mean = sum / f64::from(48_000u32 * 3);
        let mut still = BlitOscillator::new(wave);
        let steady = (0..48_000u32 * 4)
            .map(|n| (n, still.tick(step64(440.0))))
            .filter(|&(n, _)| n >= 48_000)
            .fold(0.0f64, |m, (_, y)| m.max(y.abs()));
        assert!(peak < steady * 1.1, "{wave:?}: {peak} {steady}");
        assert!(mean.abs() < 0.05, "{wave:?}: {mean}");
    }
}
