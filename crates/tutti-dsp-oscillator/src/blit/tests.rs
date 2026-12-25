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

/// A stopped, NaN or negative frequency has no period: the train is 0.
#[test]
fn a_stopped_phase_gives_nothing() {
    for hz in [0.0, -5.0, f64::NAN, f64::INFINITY * 0.0] {
        assert_eq!(Blit::new().tick(step64(hz)), 0.0, "{hz}");
    }
}

/// The two float widths agree to `f32`'s resolution, and `restart` begins the train again.
#[test]
fn f32_follows_f64_and_restart_begins_again() {
    let mut a = Blit::new();
    let mut b = Blit::new();
    let s32 = OscillatorStep::<f32>::new(Hz::new(1_234.5), RATE);
    let s64 = step64(1_234.5);
    let first: Vec<f64> = (0..300).map(|_| a.tick(s64)).collect();
    for &want in &first {
        assert!((f64::from(b.tick(s32)) - want).abs() < 1e-6);
    }
    a.restart();
    let again: Vec<f64> = (0..300).map(|_| a.tick(s64)).collect();
    assert_eq!(first, again);
}
