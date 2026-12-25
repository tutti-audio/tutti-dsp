use super::*;
use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn order(n: usize) -> LpcOrder {
    LpcOrder::new(n).unwrap()
}

/// The biased autocorrelation of `x` at lags `0..=p`, written out.
fn autocorrelation(x: &[f64], p: usize) -> Vec<f64> {
    (0..=p)
        .map(|k| x.iter().zip(&x[k..]).map(|(a, b)| a * b).sum())
        .collect()
}

/// The autocorrelation of the AR(1) process `x[n] = a x[n-1] + e[n]` of noise variance `s2`.
fn ar1(a: f64, s2: f64, lags: usize) -> Vec<f64> {
    (0..lags)
        .map(|k| s2 * a.powi(k as i32) / (1.0 - a * a))
        .collect()
}

/// The autocorrelation of `x[n] = f1 x[n-1] + f2 x[n-2] + e[n]` of noise variance `s2`, from its
/// Yule-Walker equations: `rho_1 = f1 / (1 - f2)`, `rho_2 = f1 rho_1 + f2`, and
/// `r[0] = s2 (1 - f2) / ((1 + f2) ((1 - f2)^2 - f1^2))`.
fn ar2(f1: f64, f2: f64, s2: f64, lags: usize) -> Vec<f64> {
    let r0 = s2 * (1.0 - f2) / ((1.0 + f2) * ((1.0 - f2) * (1.0 - f2) - f1 * f1));
    let mut rho = vec![1.0, f1 / (1.0 - f2)];
    for k in 2..lags {
        rho.push(f1 * rho[k - 1] + f2 * rho[k - 2]);
    }
    rho.truncate(lags);
    rho.iter().map(|p| p * r0).collect()
}

/// Gaussian elimination with partial pivoting: the `a` that solves `R a = -r[1..=p]` for
/// `R[i][j] = r[|i - j|]`, the normal equations of the predictor, independent of the recursion.
fn solve_normal_equations(r: &[f64], p: usize) -> Vec<f64> {
    let mut m: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            let mut row: Vec<f64> = (0..p).map(|j| r[i.abs_diff(j)]).collect();
            row.push(-r[i + 1]);
            row
        })
        .collect();
    for col in 0..p {
        let pivot = (col..p)
            .max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))
            .unwrap();
        m.swap(col, pivot);
        for row in col + 1..p {
            let factor = m[row][col] / m[col][col];
            for c in col..=p {
                let above = m[col][c];
                m[row][c] -= factor * above;
            }
        }
    }
    let mut a = vec![0.0; p];
    for row in (0..p).rev() {
        let tail: f64 = (row + 1..p).map(|c| m[row][c] * a[c]).sum();
        a[row] = (m[row][p] - tail) / m[row][row];
    }
    a
}

/// AR(1): the fit is `[1, -a, 0, ..]` with the noise variance as error and `k_1 = -a`
/// (the closed form of the autocorrelation).
#[test]
fn an_ar1_process_is_fitted_exactly() {
    for (a, s2) in [(0.9, 1.0), (-0.5, 4.0), (0.2, 0.25)] {
        let fit = Lpc::from_autocorrelation(&ar1(a, s2, 5), order(4)).unwrap();
        let want = [1.0, -a, 0.0, 0.0, 0.0];
        for (c, w) in fit.coefficients().iter().zip(want) {
            assert!((c - w).abs() < 1e-12, "a = {a}: {:?}", fit.coefficients());
        }
        assert!((fit.error() - s2).abs() < 1e-12 * s2.max(1.0), "a = {a}");
        assert!((fit.reflection()[0] + a).abs() < 1e-12);
        assert!(fit.reflection()[1..].iter().all(|k| k.abs() < 1e-12));
    }
}

/// AR(2) from its Yule-Walker closed form: `[1, -f1, -f2, 0]`, error `s2`, and
/// `k_2 = -f2`.
#[test]
fn an_ar2_process_is_fitted_exactly() {
    for (f1, f2, s2) in [(1.2, -0.72, 1.0), (0.5, 0.3, 2.0), (-0.9, -0.4, 0.5)] {
        let fit = Lpc::from_autocorrelation(&ar2(f1, f2, s2, 4), order(3)).unwrap();
        let want = [1.0, -f1, -f2, 0.0];
        for (c, w) in fit.coefficients().iter().zip(want) {
            assert!((c - w).abs() < 1e-10, "{f1} {f2}: {:?}", fit.coefficients());
        }
        assert!(
            (fit.error() - s2).abs() < 1e-10,
            "{f1} {f2}: {}",
            fit.error()
        );
        assert!((fit.reflection()[1] + f2).abs() < 1e-10);
    }
}

/// On the autocorrelation of noise and of a mix of sinusoids, the recursion agrees with a
/// Gaussian-elimination solve of the normal equations, and the error is
/// `r[0] + sum a_k r[k]` (the minimum of the quadratic form).
#[test]
fn the_recursion_agrees_with_an_independent_solve() {
    let tone: Vec<f64> = (0..400)
        .map(|n| (0.31 * n as f64).sin() + 0.5 * (1.7 * n as f64).sin() + 0.1 * noise(400, 9)[n])
        .collect();
    for (x, p) in [(noise(300, 1), 8usize), (noise(700, 2), 20), (tone, 12)] {
        let r = autocorrelation(&x, p);
        let fit = Lpc::from_autocorrelation(&r, order(p)).unwrap();
        let want = solve_normal_equations(&r, p);
        for (k, (got, want)) in fit.coefficients()[1..].iter().zip(&want).enumerate() {
            assert!(
                (got - want).abs() < 1e-8,
                "order {p}, a_{}: {got} vs {want}",
                k + 1
            );
        }
        let error = r[0] + want.iter().zip(&r[1..]).map(|(a, r)| a * r).sum::<f64>();
        assert!((fit.error() - error).abs() < 1e-8 * r[0], "order {p}");
    }
}

/// The reflection coefficients of a real signal's autocorrelation are inside the unit interval,
/// and the error is `r[0] prod (1 - k_i^2)`.
#[test]
fn the_reflection_coefficients_are_stable_and_give_the_error() {
    for seed in 0..6 {
        let x = noise(200, seed);
        let r = autocorrelation(&x, 16);
        let fit = Lpc::from_autocorrelation(&r, order(16)).unwrap();
        assert!(
            fit.reflection().iter().all(|k| k.abs() < 1.0),
            "seed {seed}"
        );
        let product: f64 = fit.reflection().iter().map(|k| 1.0 - k * k).product();
        assert!(
            (fit.error() - r[0] * product).abs() < 1e-9 * r[0],
            "seed {seed}"
        );
        assert!(fit.error() <= r[0]);
    }
}

/// A seeded AR(2) process: the fit of a long frame recovers the filter, and the
/// prediction-error filter whitens it, so the error's autocorrelation at every lag is within the
/// sampling noise `4 / sqrt(n)` of 0.
#[test]
fn the_error_filter_whitens_an_ar2_process() {
    let (radius, theta) = (0.9f64, 0.8f64);
    let (f1, f2) = (2.0 * radius * theta.cos(), -radius * radius);
    let n = 1 << 16;
    let drive = noise(n, 77);
    let mut x = vec![0.0; n];
    for i in 0..n {
        let (p1, p2) = (
            i.checked_sub(1).map_or(0.0, |j| x[j]),
            i.checked_sub(2).map_or(0.0, |j| x[j]),
        );
        x[i] = f1 * p1 + f2 * p2 + drive[i];
    }
    let fit = Lpc::from_frame(&x, order(2)).unwrap();
    assert!(
        (fit.coefficients()[1] + f1).abs() < 0.02,
        "{:?}",
        fit.coefficients()
    );
    assert!(
        (fit.coefficients()[2] + f2).abs() < 0.02,
        "{:?}",
        fit.coefficients()
    );

    let a = fit.coefficients();
    let e: Vec<f64> = (2..n)
        .map(|i| x[i] + a[1] * x[i - 1] + a[2] * x[i - 2])
        .collect();
    let r = autocorrelation(&e, 8);
    let bound = 4.0 / (e.len() as f64).sqrt();
    for (lag, c) in r.iter().enumerate().skip(1) {
        assert!(
            c / r[0] < bound && c / r[0] > -bound,
            "lag {lag}: {}",
            c / r[0]
        );
    }
    // The input is strongly coloured: its own lag-1 correlation is far from white.
    assert!(autocorrelation(&x, 1)[1] / autocorrelation(&x, 1)[0] > 0.5);
    // The error energy per sample is the driving noise's variance, 1/3 for uniform on -1..1.
    let per_sample = r[0] / e.len() as f64;
    assert!((per_sample - 1.0 / 3.0).abs() < 0.02, "{per_sample}");
}

/// The envelope of AR(1) is `sqrt(s2) / |1 - a e^{-jw}|` (the closed form).
#[test]
fn an_ar1_envelope_is_its_closed_form() {
    let (a, s2) = (0.7, 2.0);
    let fit = Lpc::from_autocorrelation(&ar1(a, s2, 3), order(2)).unwrap();
    let mut out = vec![0.0; 65];
    fit.envelope(SpectrumMut::new(&mut out)).unwrap();
    for (k, &m) in out.iter().enumerate() {
        let w = core::f64::consts::PI * k as f64 / 64.0;
        let (re, im) = (1.0 - a * w.cos(), a * w.sin());
        let want = f64::sqrt(s2) / f64::hypot(re, im);
        assert!((m - want).abs() < 1e-10, "bin {k}: {m} vs {want}");
    }
}

/// An AR(2) with poles `r e^{+-j theta}` peaks at `cos w = cos(theta) (1 + r^2) / (2 r)`, which
/// is within a bin of `theta` for a pole near the circle.
#[test]
fn the_envelope_peaks_at_the_pole_angle() {
    for (radius, theta) in [(0.98f64, 0.6f64), (0.95, 1.4), (0.9, 2.2)] {
        let (f1, f2) = (2.0 * radius * theta.cos(), -radius * radius);
        let fit = Lpc::from_autocorrelation(&ar2(f1, f2, 1.0, 3), order(2)).unwrap();
        let bins = 4097;
        let mut out = vec![0.0; bins];
        fit.envelope(SpectrumMut::new(&mut out)).unwrap();
        let peak = (0..bins)
            .max_by(|&i, &j| out[i].total_cmp(&out[j]))
            .unwrap();
        let w = core::f64::consts::PI * peak as f64 / (bins - 1) as f64;
        let exact = (theta.cos() * (1.0 + radius * radius) / (2.0 * radius)).acos();
        let width = core::f64::consts::PI / (bins - 1) as f64;
        assert!((w - exact).abs() <= width, "r = {radius}: {w} vs {exact}");
        assert!((w - theta).abs() < 0.05, "r = {radius}: {w} vs {theta}");
    }
}

/// The autocorrelation of one sinusoid, `cos(w k)`, is predicted perfectly by order 2:
/// `[1, -2 cos w, 1]`, no error, and the recursion stops there.
#[test]
fn a_sinusoid_is_predicted_perfectly_by_order_two() {
    let w: f64 = 0.7;
    let r: Vec<f64> = (0..6).map(|k| (w * k as f64).cos()).collect();
    let fit = Lpc::from_autocorrelation(&r, order(5)).unwrap();
    let want = [1.0, -2.0 * w.cos(), 1.0, 0.0, 0.0, 0.0];
    for (c, w) in fit.coefficients().iter().zip(want) {
        assert!((c - w).abs() < 1e-9, "{:?}", fit.coefficients());
    }
    assert!(fit.error() < 1e-9);
    assert!(
        fit.reflection()
            .iter()
            .all(|k| k.is_finite() && k.abs() <= 1.0)
    );
}

/// A silent frame, a NaN and an infinity read the neutral fit, with a zero envelope, and the
/// next fit is the one of a fresh call.
#[test]
fn a_bad_frame_reads_neutral() {
    let neutral = |fit: &Lpc<f64>| {
        assert_eq!(fit.coefficients(), &[1.0, 0.0, 0.0, 0.0][..]);
        assert!(fit.reflection().iter().all(|&k| k == 0.0));
        assert_eq!(fit.error(), 0.0);
        let mut out = [1.0; 9];
        fit.envelope(SpectrumMut::new(&mut out)).unwrap();
        assert!(out.iter().all(|&m| m == 0.0));
    };
    neutral(&Lpc::from_frame(&[0.0; 32], order(3)).unwrap());
    let mut x = noise(32, 5);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        x[7] = bad;
        neutral(&Lpc::from_frame(&x, order(3)).unwrap());
        let mut r = autocorrelation(&noise(32, 5), 3);
        r[2] = bad;
        neutral(&Lpc::from_autocorrelation(&r, order(3)).unwrap());
    }
    let clean = noise(32, 5);
    assert_eq!(
        Lpc::from_frame(&clean, order(3)),
        Lpc::from_frame(&clean, order(3))
    );
    assert!(Lpc::from_frame(&clean, order(3)).unwrap().error() > 0.0);
}

#[test]
fn a_wrong_shape_is_refused_by_name() {
    let r = [1.0, 0.5, 0.2];
    assert_eq!(
        Lpc::from_autocorrelation(&r, order(3)).unwrap_err(),
        LpcError::TooFewLags { lags: 3, order: 3 }
    );
    assert_eq!(
        Lpc::from_frame(&[1.0, 2.0, 3.0], order(3)).unwrap_err(),
        LpcError::FrameTooShort { len: 3, order: 3 }
    );
    assert_eq!(
        Lpc::from_autocorrelation(&[1.0, 2.0], order(1)).unwrap_err(),
        LpcError::NotPositiveDefinite { order: 1 }
    );
    assert_eq!(
        Lpc::from_autocorrelation(&[-1.0, 0.0], order(1)).unwrap_err(),
        LpcError::NotPositiveDefinite { order: 0 }
    );
    let fit = Lpc::from_autocorrelation(&r, order(2)).unwrap();
    assert_eq!(
        fit.envelope(SpectrumMut::new(&mut [0.0])).unwrap_err(),
        LpcError::TooFewBins(1)
    );
}

/// The largest order fits, at `f32`, and agrees with `f64` to single precision.
#[test]
fn the_largest_order_fits_at_f32() {
    let x = noise(1024, 3);
    let y: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let wide = Lpc::from_frame(&x, order(LpcOrder::MAX.get())).unwrap();
    let narrow = Lpc::from_frame(&y, order(LpcOrder::MAX.get())).unwrap();
    assert_eq!(narrow.order().get(), LpcOrder::MAX.get());
    for (a, b) in wide.coefficients().iter().zip(narrow.coefficients()) {
        assert!((a - f64::from(*b)).abs() < 1e-4);
    }
}

/// An order is a count from 1 to the largest; none clamps.
#[test]
fn an_order_is_one_to_the_largest() {
    check_range_contract(&RangeContract {
        new: LpcOrder::new,
        get: LpcOrder::get,
        valid: &[1, 2, 16, LpcOrder::MAX.get()],
        invalid: &[0, LpcOrder::MAX.get() + 1, usize::MAX],
    });
}

/// The lags of a frame are summed together, and each is its sum taken alone, bit for bit: at every
/// order, with frames from one sample longer than the order up, where the fit of those lags is the
/// same.
#[test]
fn a_frame_fits_as_its_autocorrelation_does() {
    let x = tutti_dsp_fixtures::noise(300, 9);
    for p in 1..=LpcOrder::MAX.get() {
        for len in [p + 1, p + 2, p + 9, 300] {
            let frame = &x[..len];
            let lags = autocorrelation(frame, p);
            let got = Lpc::from_frame(frame, order(p));
            let want = Lpc::from_autocorrelation(&lags, order(p));
            assert_eq!(got, want, "order {p}, {len} samples");
        }
    }
}
