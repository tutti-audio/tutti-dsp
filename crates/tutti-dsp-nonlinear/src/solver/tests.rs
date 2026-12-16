use super::*;

/// `f(u) = u^2 - 2` from 3/2 takes 17/12 then 577/408 (`u <- (u + 2 / u) / 2`, exact in
/// rationals): exactly [`NEWTON_CAP`] steps, no early exit and no tolerance test.
#[test]
fn two_newton_steps_of_the_square_root_of_two_from_three_halves_are_577_over_408() {
    let root = newton_warm::<f64, NEWTON_CAP>(|u| (u * u - 2.0, 2.0 * u), 1.5, 1.5);
    assert!((root - 577.0 / 408.0).abs() <= 2.0 * f64::EPSILON, "{root}");
    assert_eq!(NEWTON_CAP, 2);
}

/// A solution that is already exact stays put: the steps are taken and change nothing.
#[test]
fn an_exact_start_is_a_fixed_point() {
    let root = newton_warm::<f64, NEWTON_CAP>(|u| (u - 3.0, 1.0), 3.0, 0.0);
    assert_eq!(root, 3.0);
}

/// The error `g(g(e0))` two Newton steps on `e^u - c` leave from `e0` below the root, with 1e-12
/// for the rounding of the exponential at 1000.
fn after_two_steps(e0: f64) -> f64 {
    let g = |e: f64| e.exp() - 1.0 - e;
    g(g(e0)) + 1e-12
}

/// `f(u) = e^u - 1000`: a Newton step from `e0` below the root `ln 1000` leaves exactly
/// `e^e0 - 1 - e0` (`u <- u + 1000 e^-u - 1`), so two steps leave `g(g(e0))` for
/// `g(e) = e^e - 1 - e`, 4.6e-10 from `e0 = 0.0078`. The seed 0 is 6.9 away (a step from it lands
/// near 999); the warm start 6.9 is the closer. The warm start wins, and the seed wins in the
/// mirrored call.
#[test]
fn the_start_with_the_smaller_residual_is_taken() {
    let f = |u: f64| (u.exp() - 1000.0, u.exp());
    let root = 1000.0f64.ln();
    let bound = after_two_steps(root - 6.9);
    assert!((newton_warm::<f64, 2>(f, 0.0, 6.9) - root).abs() <= bound);
    assert!((newton_warm::<f64, 2>(f, 6.9, 0.0) - root).abs() <= bound);
}

/// A warm start that is NaN (a state a non-finite input left) loses to the seed.
#[test]
fn a_nan_warm_start_takes_the_seed() {
    let f = |u: f64| (u.exp() - 1000.0, u.exp());
    let root = 1000.0f64.ln();
    assert!((newton_warm::<f64, 2>(f, 6.9, f64::NAN) - root).abs() <= after_two_steps(root - 6.9));
}

/// `u^2 - 2` from 3/2: `newton` takes exactly `CAP` steps from its one start, 17/12, 577/408,
/// 665857/470832 (`u <- (u + 2 / u) / 2`, exact in rationals).
#[test]
fn newton_from_one_start_takes_exactly_cap_steps() {
    let f = |u: f64| (u * u - 2.0, 2.0 * u);
    let tol = 2.0 * f64::EPSILON;
    assert!((newton::<f64, 1>(f, 1.5) - 17.0 / 12.0).abs() <= tol);
    assert!((newton::<f64, 2>(f, 1.5) - 577.0 / 408.0).abs() <= tol);
    assert!((newton::<f64, 3>(f, 1.5) - 665_857.0 / 470_832.0).abs() <= tol);
}

/// The first step takes the slope and value of the start from the choice that made it: `CAP` steps
/// from one start evaluate `f` `CAP` times, and the choice of two starts adds one evaluation, never
/// a repeat of the chosen start's.
#[test]
fn the_first_step_does_not_evaluate_the_start_again() {
    let calls = core::cell::Cell::new(0usize);
    let f = |u: f64| {
        calls.set(calls.get() + 1);
        (u * u - 2.0, 2.0 * u)
    };
    let _ = newton::<f64, 4>(f, 1.5);
    assert_eq!(calls.replace(0), 4);
    let _ = newton_warm::<f64, 4>(f, 1.5, 1.4);
    assert_eq!(calls.get(), 5);
}

/// The diode clipper's step equation `a u + g beta sinh u = q` (`a = 1 + g`; Yeh, Abel and Smith's
/// circuit at the trapezoid's prewarp `g`), with `beta = 2 R I_s / (n V_T)` of the 1N4148 fit.
const BETA: f64 = 2.0 * 2_200.0 * 2.52e-9 / (1.752 * 0.025_85);

/// The root of `a u + gb sinh u = q` for `q >= 0` by bisection of an increasing function over
/// `0..=q / a`, to the width of `f64`.
fn bisect(a: f64, gb: f64, q: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, q / a);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if a * mid + gb * mid.sinh() < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The closed-form seed of the same equation: with `sinh u ~ e^u / 2` it is `a u + b e^u = q`,
/// `b = g beta / 2`, solved by `u = q / a - omega(q / a + ln(b / a))`.
fn seed(a: f64, gb: f64, q: f64) -> f64 {
    let ln_ab = (2.0 * a / gb).ln();
    let qa = q / a;
    let z = crate::wright_omega(qa - ln_ab);
    let u = if z > 1.0 { z.ln() + ln_ab } else { qa - z };
    u.max(0.0)
}

/// On the diode equation from the closed-form seed, `NEWTON_CAP` steps leave an error under `1e-12`
/// in `u` for every prewarp `g` from `3e-3` to 3 and every right side from 0 to the highest drive's
/// (`u` to about 19). The seed alone is off by up to `beta / 2` (measured 9e-5, over `1e-5` and
/// under `beta`), so the steps are what take it below the rounding; one step already leaves
/// 1.5e-13 (measured) and the second is the margin the cap's figure `1e-24` rests on.
#[test]
fn two_steps_from_the_wright_omega_seed_solve_the_diode_equation_to_1e_12() {
    let mut seed_error = 0.0f64;
    let mut one_step_error = 0.0f64;
    for g in [3e-3, 0.03, 0.3, 1.0, 3.0] {
        let (a, gb) = (1.0 + g, g * BETA);
        for k in 0..400 {
            let q = 40_000.0 * (f64::from(k) / 400.0).powi(3);
            let root = bisect(a, gb, q);
            let f = |u: f64| (q - a * u - gb * u.sinh(), -(a + gb * u.cosh()));
            let start = seed(a, gb, q);
            seed_error = seed_error.max((start - root).abs());
            one_step_error = one_step_error.max((newton::<f64, 1>(f, start) - root).abs());
            let solved = newton::<f64, NEWTON_CAP>(f, start);
            assert!(
                (solved - root).abs() <= 1e-12,
                "g {g}, q {q}: {solved} against {root}"
            );
        }
    }
    assert!(seed_error > 1e-5, "the seed alone is off by {seed_error:e}");
    assert!(seed_error < BETA, "and by under beta: {seed_error:e}");
    assert!(one_step_error < 1e-12, "one step leaves {one_step_error:e}");
}
