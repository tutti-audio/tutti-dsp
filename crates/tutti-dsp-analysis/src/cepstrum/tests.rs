use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn cepstrum<F: FftFloat>(size: usize) -> Cepstrum<F> {
    Cepstrum::new(CepstrumSize::new(size).unwrap())
}

/// `x[n] + a x[n - d]` on `len` points, with `x` a unit impulse delayed by `delay`.
fn echo(len: usize, delay: usize, d: usize, a: f64) -> Vec<f64> {
    let mut x = vec![0.0; len];
    x[delay] = 1.0;
    x[delay + d] = a;
    x
}

fn real(size: usize, signal: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; size];
    cepstrum::<f64>(size)
        .real(signal, SpectrumMut::new(&mut out))
        .unwrap();
    out
}

fn complex(size: usize, signal: &[f64]) -> (Vec<f64>, isize) {
    let mut out = vec![0.0; size];
    let delay = cepstrum::<f64>(size)
        .complex(signal, SpectrumMut::new(&mut out))
        .unwrap();
    (out, delay)
}

/// The series of `ln(1 + a z)`: `(-1)^(k+1) a^k / k`.
fn line(k: usize, a: f64) -> f64 {
    let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
    sign * a.powi(k as i32) / k as f64
}

/// One echo `x[n] + a x[n - d]`, `|a| < 1`, on a size that `d` divides: the complex cepstrum is
/// `(-1)^(k+1) a^k / k` at `k d` and zero elsewhere (from the series of `ln(1 + z)`), and it is
/// causal because the signal is minimum phase.
#[test]
fn an_echo_has_a_line_at_every_multiple_of_its_delay() {
    let (size, d, a) = (1024, 16, 0.4);
    let (cepstrum, delay) = complex(size, &echo(size, 0, d, a));
    assert_eq!(delay, 0);
    for (n, &c) in cepstrum.iter().enumerate() {
        let want = if n > 0 && n % d == 0 && n < size / 2 {
            line(n / d, a)
        } else {
            0.0
        };
        // The lines past `size` wrap onto these; at 64 lines they are under 1e-25.
        assert!((c - want).abs() < 1e-9, "quefrency {n}: {c} vs {want}");
    }
}

/// The real cepstrum is the even part of the complex one, so an echo's lines are half as tall and
/// mirrored: `c[k d] = c[-k d] = (-1)^(k+1) a^k / (2k)`.
#[test]
fn the_real_cepstrum_of_an_echo_is_the_even_half_of_the_lines() {
    let (size, d, a) = (1024, 16, 0.4);
    let cepstrum = real(size, &echo(size, 0, d, a));
    for (n, &c) in cepstrum.iter().enumerate() {
        let k = n.min(size - n);
        let want = if k > 0 && k % d == 0 {
            line(k / d, a) / 2.0
        } else {
            0.0
        };
        assert!((c - want).abs() < 1e-9, "quefrency {n}: {c} vs {want}");
    }
}

/// A pulse train of period `P` whose pulses decay by `a` is `1 / (1 - a z^-P)`, so its complex
/// cepstrum is `a^k / k` at `k P` and its real cepstrum peaks first at the period.
#[test]
fn a_decaying_pulse_train_peaks_at_its_period() {
    let (size, period, a) = (512usize, 20usize, 0.6f64);
    // 512 is not a multiple of 20: the train is as long as the pulses are not yet negligible.
    let mut train = vec![0.0; size];
    for j in 0..25 {
        train[j * period] = a.powi(j as i32);
    }
    let cepstrum = real(size, &train);
    for k in 1..=4usize {
        let want = a.powi(k as i32) / (2.0 * k as f64);
        assert!(
            (cepstrum[k * period] - want).abs() < 1e-4,
            "line {k}: {} vs {want}",
            cepstrum[k * period]
        );
    }
    let first = (1..size / 2)
        .max_by(|&i, &j| cepstrum[i].total_cmp(&cepstrum[j]))
        .unwrap();
    assert_eq!(first, period);
}

/// A signal delayed by `m` has the cepstrum of the undelayed signal, and the delay is reported.
#[test]
fn a_delay_is_removed_and_reported() {
    let (size, d, a) = (1024, 16, 0.4);
    let (plain, _) = complex(size, &echo(size, 0, d, a));
    let (delayed, delay) = complex(size, &echo(size, 5, d, a));
    assert_eq!(delay, 5);
    for (n, (p, q)) in plain.iter().zip(&delayed).enumerate() {
        assert!((p - q).abs() < 1e-9, "quefrency {n}: {p} vs {q}");
    }
}

/// `1 + a z^-d` with `|a| > 1` is `a z^-d (1 + z^d / a)`: a delay of `d`, a level `ln a` at
/// quefrency 0 and the lines of a maximum-phase sequence, at `-k d` and not at `+k d`.
#[test]
fn a_maximum_phase_echo_is_anticausal() {
    let (size, d, a) = (1024, 16, 2.5);
    let (cepstrum, delay) = complex(size, &echo(size, 0, d, a));
    assert_eq!(delay, d as isize);
    assert!((cepstrum[0] - f64::ln(a)).abs() < 1e-9);
    for k in 1..8 {
        let want = line(k, 1.0 / a);
        let back = cepstrum[size - k * d];
        assert!((back - want).abs() < 1e-9, "line -{k}: {back} vs {want}");
        assert!(
            cepstrum[k * d].abs() < 1e-9,
            "line +{k}: {}",
            cepstrum[k * d]
        );
    }
}

/// The cepstrum of a minimum-phase sequence is causal: nothing at a negative quefrency.
#[test]
fn a_minimum_phase_sequence_has_a_causal_cepstrum() {
    // The impulse response of a one-pole filter `1 / (1 - 0.7 z^-1)`, truncated where it has died.
    let x: Vec<f64> = (0..80).map(|n| 0.7f64.powi(n)).collect();
    let (cepstrum, delay) = complex(512, &x);
    assert_eq!(delay, 0);
    // Its cepstrum is `0.7^n / n`.
    for n in 1..40 {
        assert!(
            (cepstrum[n] - 0.7f64.powi(n as i32) / n as f64).abs() < 1e-6,
            "n = {n}"
        );
        assert!(cepstrum[512 - n].abs() < 1e-6, "n = -{n}");
    }
}

/// A unit impulse has the zero cepstrum, real and complex.
#[test]
fn an_impulse_has_the_zero_cepstrum() {
    let mut x = vec![0.0; 64];
    x[0] = 1.0;
    assert!(real(64, &x).iter().all(|c| c.abs() < 1e-12));
    let (cepstrum, delay) = complex(64, &x);
    assert_eq!(delay, 0);
    assert!(cepstrum.iter().all(|c| c.abs() < 1e-12));
}

/// A silent signal and one with a NaN or an infinity read zero, and the next frame does not
/// carry them: it equals the same frame on a cepstrum that never saw them, bit for bit.
#[test]
fn a_bad_frame_reads_zero_and_leaves_nothing_behind() {
    let size = 128;
    let clean = echo(size, 3, 8, 0.5);
    let mut used = cepstrum::<f64>(size);
    let mut out = vec![1.0; size];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = clean.clone();
        x[20] = bad;
        out.fill(1.0);
        assert_eq!(used.complex(&x, SpectrumMut::new(&mut out)).unwrap(), 0);
        assert!(out.iter().all(|&c| c == 0.0));
        out.fill(1.0);
        used.real(&x, SpectrumMut::new(&mut out)).unwrap();
        assert!(out.iter().all(|&c| c == 0.0));
    }
    out.fill(1.0);
    assert_eq!(
        used.complex(&vec![0.0; size], SpectrumMut::new(&mut out))
            .unwrap(),
        0
    );
    assert!(out.iter().all(|&c| c == 0.0));

    let mut after = vec![0.0; size];
    let delay = used.complex(&clean, SpectrumMut::new(&mut after)).unwrap();
    let (fresh, fresh_delay) = complex(size, &clean);
    assert_eq!((after, delay), (fresh, fresh_delay));
}

/// The same echo at `f32` agrees with the closed form to single precision.
#[test]
fn the_cepstrum_runs_at_f32() {
    let (size, d, a) = (256usize, 16usize, 0.4f32);
    let mut x = vec![0.0f32; size];
    x[0] = 1.0;
    x[d] = a;
    let mut out = vec![0.0f32; size];
    let delay = cepstrum::<f32>(size)
        .complex(&x, SpectrumMut::new(&mut out))
        .unwrap();
    assert_eq!(delay, 0);
    for k in 1..6 {
        let want = line(k, f64::from(a)) as f32;
        assert!((out[k * d] - want).abs() < 1e-4, "line {k}");
    }
}

#[test]
fn a_wrong_shape_is_refused_by_name() {
    let mut cepstrum = cepstrum::<f64>(8);
    let mut out = [0.0; 8];
    assert_eq!(
        cepstrum
            .real(&[0.0; 9], SpectrumMut::new(&mut out))
            .unwrap_err(),
        CepstrumError::InputTooLong { len: 9, size: 8 }
    );
    assert_eq!(
        cepstrum
            .complex(&[1.0; 4], SpectrumMut::new(&mut out[..7]))
            .unwrap_err(),
        CepstrumError::OutputLength { len: 7, size: 8 }
    );
}

/// A size is even and at least 2; none clamps.
#[test]
fn a_size_is_even_and_at_least_two() {
    check_range_contract(&RangeContract {
        new: CepstrumSize::new,
        get: CepstrumSize::get,
        valid: &[2, 4, 64, 4_096],
        invalid: &[0, 1, 3, 4_095],
    });
}
