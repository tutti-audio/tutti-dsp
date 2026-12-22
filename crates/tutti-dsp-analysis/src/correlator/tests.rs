use super::*;
use tutti_dsp_fixtures::noise;

fn correlate(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    Correlator::<f64>::new(n)
        .unwrap()
        .correlate(a, b, &mut out)
        .unwrap();
    out
}

/// A clone correlates as the correlator it was made from does.
#[test]
fn a_clone_correlates_as_the_original_does() {
    let (a, b) = (noise(40, 1), noise(30, 2));
    let original = Correlator::<f64>::new(64).unwrap();
    let mut copy = original.clone();
    let (mut want, mut got) = (vec![0.0; 64], vec![0.0; 64]);
    let mut original = original;
    original.correlate(&a, &b, &mut want).unwrap();
    copy.correlate(&a, &b, &mut got).unwrap();
    assert!(want.iter().any(|&r| r != 0.0));
    assert_eq!(got, want);
}

/// The circular sum, written out: `r[k] = sum_n a[(n + k) mod size] b[n]`, with both inputs
/// zero-padded to `size`.
fn direct(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let sample = |s: &[f64], i: usize| s.get(i).copied().unwrap_or(0.0);
    (0..n)
        .map(|k| (0..n).map(|i| sample(a, (i + k) % n) * sample(b, i)).sum())
        .collect()
}

/// The correlation equals the direct sum, for even and odd sizes and inputs shorter than the
/// size.
#[test]
fn the_correlation_is_the_direct_sum() {
    for (la, lb, n) in [
        (20usize, 20usize, 64usize),
        (13, 7, 32),
        (9, 9, 17),
        (5, 3, 2 + 5),
        (16, 16, 16),
    ] {
        let (a, b) = (noise(la, la as u64), noise(lb, 50 + lb as u64));
        let got = correlate(&a, &b, n);
        for (k, (g, w)) in got.iter().zip(direct(&a, &b, n)).enumerate() {
            assert!(
                (g - w).abs() < 1e-12,
                "{la}x{lb} on {n}, lag {k}: {g} vs {w}"
            );
        }
    }
}

/// `a = [1, 2, 3]` against `b = [0, 1, 0.5]` on 8 points: with `r[lag] = sum a[n + lag] b[n]`,
/// lags -2..=2 are 0.5, 2, 3.5, 3 and 0, the negative ones wrapped to the end.
#[test]
fn a_small_case_is_the_hand_worked_sums() {
    let r = correlate(&[1.0, 2.0, 3.0], &[0.0, 1.0, 0.5], 8);
    let want = [3.5, 3.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0];
    for (k, (got, want)) in r.iter().zip(want).enumerate() {
        assert!((got - want).abs() < 1e-12, "index {k}: {got} vs {want}");
    }
}

/// A copy of `b` delayed by `d` frames peaks at lag `d`, and the peak is the energy of `b`.
#[test]
fn a_delayed_copy_peaks_at_the_delay() {
    let b = noise(300, 4);
    for d in [0usize, 1, 37, 120] {
        let mut a = vec![0.0; 300 + d];
        a[d..].copy_from_slice(&b);
        let r = correlate(&a, &b, 1024);
        let peak = (0..1024).max_by(|&i, &j| r[i].total_cmp(&r[j])).unwrap();
        assert_eq!(peak, d);
        let energy: f64 = b.iter().map(|v| v * v).sum();
        assert!((r[d] - energy).abs() < 1e-9 * energy);
    }
    // A signal delayed the other way peaks at the negative lag, wrapped to the end.
    let mut early = vec![0.0; 300];
    early[..290].copy_from_slice(&b[10..]);
    let r = correlate(&early, &b, 1024);
    let peak = (0..1024).max_by(|&i, &j| r[i].total_cmp(&r[j])).unwrap();
    assert_eq!(peak, 1024 - 10);
}

/// A buffer against itself has its energy at lag zero and is symmetric about it.
#[test]
fn autocorrelation_is_the_energy_at_zero_and_symmetric() {
    let x = noise(20, 8);
    let r = correlate(&x, &x, 64);
    let energy: f64 = x.iter().map(|v| v * v).sum();
    assert!((r[0] - energy).abs() < 1e-12);
    for k in 1..20 {
        assert!((r[k] - r[64 - k]).abs() < 1e-12, "lag {k}");
        assert!(r[k] <= r[0]);
    }
}

/// A smaller transform than the linear result aliases only the far lags: on 7 points a 6-long
/// signal against a 3-long one keeps lags 0..=4 exact, `size - b.len()` being the last
/// unaliased one.
#[test]
fn a_short_transform_keeps_the_short_lags_exact() {
    let a = [1.0, -2.0, 3.0, 1.0, 0.5, 2.0];
    let b = [2.0, 1.0, -1.0];
    let r = correlate(&a, &b, 7);
    for lag in 0..=4usize {
        let linear: f64 = (0..3)
            .filter(|&n| n + lag < 6)
            .map(|n| a[n + lag] * b[n])
            .sum();
        assert!(
            (r[lag] - linear).abs() < 1e-12,
            "lag {lag}: {} vs {linear}",
            r[lag]
        );
    }
}

/// The weighting sees `size / 2 + 1` bins, and a flat cross-spectrum of ones makes the
/// correlation a unit impulse at lag zero.
#[test]
fn a_weighted_spectrum_is_what_is_inverted() {
    let mut out = vec![0.0; 16];
    let mut seen = 0;
    Correlator::<f64>::new(16)
        .unwrap()
        .correlate_weighted(&[1.0, 2.0], &[3.0], &mut out, |mut bins| {
            seen = bins.len().get();
            bins.fill(Complex::new(1.0, 0.0));
        })
        .unwrap();
    assert_eq!(seen, 9);
    assert!((out[0] - 1.0).abs() < 1e-12);
    assert!(out[1..].iter().all(|v| v.abs() < 1e-12));
}

/// A weighting that leaves an imaginary part at DC does not make the inverse refuse: the result
/// is the real signal whose spectrum has none.
#[test]
fn a_weighting_may_leave_an_imaginary_dc() {
    let mut out = vec![0.0; 8];
    Correlator::<f64>::new(8)
        .unwrap()
        .correlate_weighted(&[1.0], &[1.0], &mut out, |mut bins| {
            bins.iter_mut().for_each(|b| *b = Complex::new(1.0, 1.0))
        })
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
}

/// The `f32` correlation agrees with the direct sum to single precision.
#[test]
fn f32_agrees_with_the_direct_sum() {
    let a: Vec<f32> = noise(30, 1).iter().map(|&v| v as f32).collect();
    let b: Vec<f32> = noise(30, 2).iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0f32; 64];
    Correlator::<f32>::new(64)
        .unwrap()
        .correlate(&a, &b, &mut out)
        .unwrap();
    let (wa, wb): (Vec<f64>, Vec<f64>) = (
        a.iter().map(|&v| v.into()).collect(),
        b.iter().map(|&v| v.into()).collect(),
    );
    for (g, w) in out.iter().zip(direct(&wa, &wb, 64)) {
        assert!((f64::from(*g) - w).abs() < 1e-4, "{g} {w}");
    }
}

/// A NaN in one call does not mark the next: the buffers are rewritten each time.
#[test]
fn a_nan_does_not_latch() {
    let mut c = Correlator::<f64>::new(32).unwrap();
    let (a, b) = (noise(10, 3), noise(10, 4));
    let mut want = vec![0.0; 32];
    c.correlate(&a, &b, &mut want).unwrap();
    let mut poisoned = a.clone();
    poisoned[3] = f64::NAN;
    let mut out = vec![0.0; 32];
    c.correlate(&poisoned, &b, &mut out).unwrap();
    assert!(out.iter().any(|v| v.is_nan()));
    c.correlate(&a, &b, &mut out).unwrap();
    assert_eq!(out, want);
}

/// A size under two, an input past the size and an output of another length are refused.
#[test]
fn bad_shapes_are_refused() {
    for size in [0, 1] {
        assert_eq!(
            Correlator::<f64>::new(size).unwrap_err(),
            CorrelatorError::TooShort(size)
        );
    }
    let mut c = Correlator::<f64>::new(8).unwrap();
    assert_eq!(c.size(), 8);
    let mut out = [0.0; 8];
    assert_eq!(
        c.correlate(&[0.0; 9], &[0.0; 2], &mut out),
        Err(CorrelatorError::InputTooLong { len: 9, size: 8 })
    );
    assert_eq!(
        c.correlate(&[0.0; 2], &[0.0; 2], &mut [0.0; 7]),
        Err(CorrelatorError::OutputLength { len: 7, size: 8 })
    );
}
