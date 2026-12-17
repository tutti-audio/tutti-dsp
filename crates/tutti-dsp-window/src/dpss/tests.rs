use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

const PI: f64 = core::f64::consts::PI;

fn set(n: usize, nw: f64, k: usize) -> Dpss {
    Dpss::new(n, TimeHalfBandwidth::new(nw).unwrap(), k).unwrap()
}

/// The sinc kernel `A[m, n] = sin(2πW(m - n)) / (π(m - n))`, `2W` on the diagonal.
fn kernel(m: usize, n: usize, w: f64) -> f64 {
    if m == n {
        2.0 * w
    } else {
        let d = m as f64 - n as f64;
        (2.0 * PI * w * d).sin() / (PI * d)
    }
}

/// `v' A v` by the double sum over the kernel: the energy of `v` in the band, as a fraction of
/// the energy of `v`.
fn in_band_fraction(v: &[f64], w: f64) -> f64 {
    let mut sum = 0.0;
    for (m, a) in v.iter().enumerate() {
        for (n, b) in v.iter().enumerate() {
            sum += a * kernel(m, n, w) * b;
        }
    }
    sum / v.iter().map(|x| x * x).sum::<f64>()
}

fn sign_changes(v: &[f64], floor: f64) -> usize {
    let mut last = 0.0;
    let mut changes = 0;
    for &x in v.iter().filter(|x| x.abs() > floor) {
        if last * x < 0.0 {
            changes += 1;
        }
        last = x;
    }
    changes
}

/// `T` commutes with the sinc kernel, `T A = A T`: the matrix the solver diagonalises has the
/// kernel's eigenvectors. This pins the entries of `T` independently of the eigensolver.
#[test]
fn the_tridiagonal_matrix_commutes_with_the_sinc_kernel() {
    for (n, w) in [(9usize, 0.13), (12, 0.31), (7, 0.45)] {
        let (diagonal, off) = prolate_tridiagonal(n, w);
        let t = |i: usize, j: usize| {
            if i == j {
                diagonal[i]
            } else if i + 1 == j {
                off[i]
            } else if j + 1 == i {
                off[j]
            } else {
                0.0
            }
        };
        for i in 0..n {
            for j in 0..n {
                let ta: f64 = (0..n).map(|k| t(i, k) * kernel(k, j, w)).sum();
                let at: f64 = (0..n).map(|k| kernel(i, k, w) * t(k, j)).sum();
                assert!((ta - at).abs() < 1e-10, "n {n} w {w} ({i}, {j}): {ta} {at}");
            }
        }
    }
}

/// The tapers have unit energy and are mutually orthogonal (Hristopulos 2021, property 4).
#[test]
fn the_tapers_are_orthonormal() {
    for (n, nw, k) in [(64, 4.0, 7), (200, 3.5, 6), (33, 2.0, 33), (1000, 6.0, 14)] {
        let d = set(n, nw, k);
        for a in 0..k {
            for b in 0..k {
                let dot: f64 = d
                    .taper(a)
                    .unwrap()
                    .iter()
                    .zip(d.taper(b).unwrap())
                    .map(|(x, y)| x * y)
                    .sum();
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-12, "n {n} ({a}, {b}): {dot}");
            }
        }
    }
}

/// Taper `k` has exactly `k` sign changes (property 3), also when `W` is over a quarter and the
/// diagonal of `T` changes sign.
#[test]
fn taper_k_has_k_sign_changes() {
    for (n, nw, k) in [(64, 4.0, 8), (101, 5.5, 10), (16, 6.0, 16), (40, 17.0, 20)] {
        let d = set(n, nw, k);
        for i in 0..k {
            assert_eq!(
                sign_changes(d.taper(i).unwrap(), 1e-9),
                i,
                "n {n} nw {nw} taper {i}"
            );
        }
    }
}

/// Even tapers are symmetric about the middle, odd ones antisymmetric (property 2).
#[test]
fn even_tapers_are_symmetric_and_odd_ones_antisymmetric() {
    for (n, nw) in [(64, 4.0), (65, 3.0)] {
        let d = set(n, nw, 8);
        for k in 0..8 {
            let v = d.taper(k).unwrap();
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            for i in 0..n {
                assert!(
                    (v[i] - sign * v[n - 1 - i]).abs() < 1e-12,
                    "n {n} k {k} i {i}"
                );
            }
        }
    }
}

/// The reported concentration is the in-band energy fraction `v' A v`, summed over the kernel
/// directly, and each taper is an eigenvector of the kernel: `A v = λ v`.
#[test]
fn the_concentration_is_the_in_band_energy_fraction_and_the_taper_a_kernel_eigenvector() {
    for (n, nw, k) in [(48, 3.0, 8), (31, 2.5, 10), (24, 9.0, 24)] {
        let d = set(n, nw, k);
        let w = nw / n as f64;
        for i in 0..k {
            let v = d.taper(i).unwrap();
            let lambda = d.concentration(i).unwrap();
            let fraction = in_band_fraction(v, w);
            assert!(
                (fraction - lambda).abs() < 1e-12,
                "n {n} k {i}: summed {fraction}, reported {lambda}"
            );
            for m in 0..n {
                let av: f64 = (0..n).map(|j| kernel(m, j, w) * v[j]).sum();
                assert!((av - lambda * v[m]).abs() < 1e-12, "n {n} k {i} row {m}");
            }
        }
    }
}

/// `1 > λ_0 > λ_1 > ... > 0`, and the trace of the kernel is `Σ λ = N · 2W = 2NW`.
#[test]
fn the_concentrations_decrease_in_zero_one_and_sum_to_the_trace() {
    for (n, nw) in [(32, 3.0), (50, 6.5), (21, 1.0)] {
        let d = set(n, nw, n);
        let c = d.concentrations();
        assert!(c[0] < 1.0 && c[n - 1] >= 0.0);
        // Below about 1e-12 a concentration is under the rounding of the kernel's sum.
        let resolved = c.iter().take_while(|&&l| l > 1e-12).count();
        assert!(resolved > 2 * nw as usize);
        assert!(c[..resolved].windows(2).all(|p| p[0] > p[1]), "{c:?}");
        let sum: f64 = c.iter().sum();
        assert!((sum - 2.0 * nw).abs() < 1e-12, "n {n}: {sum}");
        // About 2NW concentrations are close to 1 (property 5): the first floor(2NW) - 1 are
        // above 0.9 and the last ones under 0.1.
        let near = (2.0 * nw) as usize - 1;
        assert!(c[..near].iter().all(|&l| l > 0.9), "{c:?}");
        assert!(
            c[(2.0 * nw) as usize + 3..].iter().all(|&l| l < 0.1),
            "{c:?}"
        );
    }
}

/// The eigenvalues printed for `N = 512`, `NW = 2.5` in Hristopulos (2021), "Properties of the
/// Slepian Eigenvectors and Eigenvalues", Fig. 1: `1 - λ_0` about 3e-6, then 0.99984, 0.99622,
/// 0.95213 and 0.71389 (to the five figures printed).
#[test]
fn the_concentrations_of_n_512_nw_2_5_are_the_published_ones() {
    let d = set(512, 2.5, 5);
    let miss = 1.0 - d.concentration(0).unwrap();
    assert!((2.5e-6..3.5e-6).contains(&miss), "1 - lambda_0 = {miss}");
    for (k, want) in [(1, 0.99984), (2, 0.99622), (3, 0.95213), (4, 0.71389)] {
        let got = d.concentration(k).unwrap();
        assert!((got - want).abs() < 6e-6, "k {k}: {got} against {want}");
    }
}

/// `N = 2`: the kernel is `[[2W, s], [s, 2W]]` with `s = sin(2πW) / π`: tapers `(1, 1) / √2` and
/// `(1, -1) / √2` with the concentrations `2W ± s`.
#[test]
fn n_2_matches_the_hand_solved_kernel() {
    let w = 0.15;
    let d = set(2, 2.0 * w, 2);
    let r = 0.5f64.sqrt();
    let s = (2.0 * PI * w).sin() / PI;
    let (t0, t1) = (d.taper(0).unwrap(), d.taper(1).unwrap());
    assert!((t0[0] - r).abs() < 1e-14 && (t0[1] - r).abs() < 1e-14);
    assert!((t1[0] + r).abs() < 1e-14 && (t1[1] - r).abs() < 1e-14);
    assert!((d.concentration(0).unwrap() - (2.0 * w + s)).abs() < 1e-14);
    assert!((d.concentration(1).unwrap() - (2.0 * w - s)).abs() < 1e-14);
}

/// `N = 3`: the antisymmetric taper is `(1, 0, -1) / √2` with `λ_1 = 2W - s2`; the symmetric
/// subspace `(a, b, a)` gives `λ = 2W + s2/2 ± √((s2/2)² + 2 s1²)` for `λ_0` and `λ_2`, with
/// `s1 = sin(2πW) / π` and `s2 = sin(4πW) / 2π`.
#[test]
fn n_3_matches_the_hand_solved_kernel() {
    let w = 0.2;
    let d = set(3, 3.0 * w, 3);
    let s1 = (2.0 * PI * w).sin() / PI;
    let s2 = (4.0 * PI * w).sin() / (2.0 * PI);
    let root = ((s2 / 2.0).powi(2) + 2.0 * s1 * s1).sqrt();
    let want = [
        2.0 * w + s2 / 2.0 + root,
        2.0 * w - s2,
        2.0 * w + s2 / 2.0 - root,
    ];
    for (k, w) in want.iter().enumerate() {
        assert!((d.concentration(k).unwrap() - w).abs() < 1e-14, "k {k}");
    }
    let t1 = d.taper(1).unwrap();
    let r = 0.5f64.sqrt();
    assert!((t1[0] + r).abs() < 1e-14 && t1[1].abs() < 1e-14 && (t1[2] - r).abs() < 1e-14);
}

/// An even taper has a positive sum; an odd taper rises first through the middle.
#[test]
fn the_sign_convention_is_fixed() {
    let d = set(50, 3.0, 6);
    for k in 0..6 {
        let v = d.taper(k).unwrap();
        if k % 2 == 0 {
            assert!(v.iter().sum::<f64>() > 0.0, "k {k}");
        } else {
            let moment: f64 = v
                .iter()
                .enumerate()
                .map(|(i, x)| (i as f64 - 24.5) * x)
                .sum();
            assert!(moment > 0.0, "k {k}");
        }
    }
}

/// A length of 1 has the one taper `(1)` with `λ = 2W`.
#[test]
fn a_single_sample_is_the_trivial_taper() {
    let d = set(1, 0.3, 1);
    assert_eq!(d.taper(0).unwrap(), &[1.0]);
    assert!((d.concentration(0).unwrap() - 0.6).abs() < 1e-15);
}

#[test]
fn the_accessors_report_the_set_and_refuse_a_missing_taper() {
    let d = set(16, 2.0, 3);
    assert_eq!((d.length(), d.count()), (16, 3));
    assert_eq!(d.bandwidth().get(), 2.0);
    assert_eq!(d.concentrations().len(), 3);
    assert!(d.taper(3).is_none());
    assert!(d.concentration(3).is_none());
}

#[test]
fn a_bad_shape_is_refused_by_name() {
    let nw = |x| TimeHalfBandwidth::new(x).unwrap();
    assert_eq!(Dpss::new(0, nw(1.0), 1), Err(DpssError::EmptyLength));
    assert_eq!(Dpss::new(8, nw(1.0), 0), Err(DpssError::NoTapers));
    assert_eq!(
        Dpss::new(8, nw(1.0), 9),
        Err(DpssError::TooManyTapers {
            count: 9,
            length: 8
        })
    );
    assert_eq!(
        Dpss::new(8, nw(4.0), 2),
        Err(DpssError::BandwidthTooWide { length: 8 })
    );
    assert!(Dpss::new(8, nw(3.99), 2).is_ok());
    assert!(!DpssError::NoTapers.to_string().is_empty());
}

#[test]
fn a_bandwidth_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: TimeHalfBandwidth::new,
        get: TimeHalfBandwidth::get,
        valid: &[1e-9, 0.5, 4.0, 1e6],
        invalid: &[0.0, -1e-9, -4.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}
