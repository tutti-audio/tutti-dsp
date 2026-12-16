use super::*;
use core::f64::consts::PI;

/// `sn(K, k) = 1`, `cn(K, k) = 0`, `cd(0, k) = 1`, `cd(K, k) = 0`, and the derivative
/// `d sn / du = cn dn` along the real axis (a central difference of 1e-5).
#[test]
fn jacobi_functions_hold_their_special_values_and_derivative() {
    for k in [0.0, 0.1, 0.5, 0.9, 0.999] {
        let m = Modulus::new(k);
        let big_k = complete_k(m);
        let (sn, cn, _) = sn_cn_dn(big_k, m);
        assert!(
            (sn - 1.0).abs() < 1e-12 && cn.abs() < 1e-7,
            "k {k}: {sn} {cn}"
        );
        assert!((cd(0.0, m) - 1.0).abs() < 1e-15, "k {k}");
        assert!(cd(big_k, m).abs() < 1e-7, "k {k}");
        let h = 1e-5;
        for step in 1..20 {
            let u = f64::from(step) * big_k / 10.0;
            let slope = (sn_cn_dn(u + h, m).0 - sn_cn_dn(u - h, m).0) / (2.0 * h);
            let (_, cn, dn) = sn_cn_dn(u, m);
            assert!(
                (slope - cn * dn).abs() < 1e-8,
                "k {k} step {step}: {slope} {}",
                cn * dn
            );
        }
    }
}

/// At `k = 0` the functions are `sin`, `cos` and 1, and `K = pi / 2`.
#[test]
fn jacobi_functions_at_zero_modulus_are_the_circular_ones() {
    let m = Modulus::new(0.0);
    assert!((complete_k(m) - PI / 2.0).abs() < 1e-15);
    for step in 0..40 {
        let u = 0.2 * f64::from(step);
        let (sn, cn, dn) = sn_cn_dn(u, m);
        assert!((sn - libm::sin(u)).abs() < 1e-14, "u {u}");
        assert!((cn - libm::cos(u)).abs() < 1e-14, "u {u}");
        assert!((dn - 1.0).abs() < 1e-15, "u {u}");
        assert!((cd(u, m) - libm::cos(u)).abs() < 1e-14, "u {u}");
    }
}

/// `K(k = 1/2) = 1.6857503548` (Abramowitz and Stegun, Table 17.1, parameter `m = k^2 =
/// 0.25`, the integral `K = int_0^(pi/2) dt / sqrt(1 - k^2 sin^2 t)`), and
/// `K(1 / sqrt 2) = Gamma(1/4)^2 / (4 sqrt pi) = 1.8540746773`.
#[test]
fn complete_k_matches_the_tabulated_values() {
    assert!((complete_k(Modulus::new(0.5)) - 1.685_750_354_8).abs() < 1e-10);
    assert!(
        (complete_k(Modulus::new(core::f64::consts::FRAC_1_SQRT_2)) - 1.854_074_677_3).abs()
            < 1e-10
    );
}

/// `F(phi, k)` inverts `sn`: `sn(F(phi, k), k) = sin(phi)`, and `F(pi / 2, k) = K(k)`,
/// beyond a half turn too.
#[test]
fn incomplete_k_is_the_inverse_of_sn() {
    for k in [0.0, 0.3, 0.8, 0.99] {
        let m = Modulus::new(k);
        assert!(
            (incomplete_k(PI / 2.0, m) - complete_k(m)).abs() < 1e-12,
            "k {k}"
        );
        for step in 1..20 {
            let phi = f64::from(step) * PI / 40.0;
            let (sn, _, _) = sn_cn_dn(incomplete_k(phi, m), m);
            assert!((sn - libm::sin(phi)).abs() < 1e-12, "k {k} phi {phi}");
        }
    }
}

/// The modulus of the nome `q = exp(-pi K' / K)` round-trips through `K` and `K'`.
#[test]
fn the_modulus_of_a_nome_has_that_nome() {
    for q in [1e-6, 0.01, 0.2, 0.6, 0.9] {
        let m = Modulus::from_nome(q);
        let back = libm::exp(-PI * complete_k(m.complement()) / complete_k(m));
        assert!((back - q).abs() < 1e-12 * q.max(1e-3), "q {q}: {back}");
    }
}
