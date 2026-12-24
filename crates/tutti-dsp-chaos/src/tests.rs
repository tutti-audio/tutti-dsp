use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn logistic(r: f64) -> Logistic {
    Logistic::new(LogisticRate::new(r).unwrap())
}

fn henon() -> Henon {
    Henon::new(HenonA::new(1.4).unwrap(), HenonB::new(0.3).unwrap())
}

fn flow<S: Flow<f64, 3>>(system: S, h: f64, start: [f64; 3]) -> Integrated<f64, S, 3> {
    Integrated::new(system, StepSize::new(h).unwrap(), start).unwrap()
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tolerance {tol})");
}

/// A fixed-seed generator for the points a test probes (an inline SplitMix64).
fn points(n: usize) -> impl Iterator<Item = f64> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    (0..n).map(move |_| {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    })
}

#[test]
fn every_parameter_refuses_what_is_outside_its_range() {
    let bad = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    check_range_contract(&RangeContract {
        new: LogisticRate::new,
        get: LogisticRate::get,
        valid: &[0.0, 2.5, 4.0],
        invalid: &[-0.1, 4.0000001, bad[0], bad[1], bad[2]],
    });
    check_range_contract(&RangeContract {
        new: HenonA::new,
        get: HenonA::get,
        valid: &[0.0, 1.4, 2.0],
        invalid: &[-0.1, 2.1, bad[0], bad[1], bad[2]],
    });
    check_range_contract(&RangeContract {
        new: HenonB::new,
        get: HenonB::get,
        valid: &[0.0, 0.3, 1.0],
        invalid: &[-0.1, 1.1, bad[0], bad[1], bad[2]],
    });
    check_range_contract(&RangeContract {
        new: Coefficient::new,
        get: Coefficient::get,
        valid: &[f64::MIN_POSITIVE, 28.0, 1000.0],
        invalid: &[0.0, -1.0, 1000.1, bad[0], bad[1], bad[2]],
    });
    check_range_contract(&RangeContract {
        new: StepSize::new,
        get: StepSize::get,
        valid: &[f64::MIN_POSITIVE, 0.01, 0.1],
        invalid: &[0.0, -0.01, 0.11, bad[0], bad[1], bad[2]],
    });
}

#[test]
fn a_start_outside_the_bound_is_refused() {
    assert!(Iterated::<f64, _, 1>::new(logistic(3.0), [0.0]).is_none());
    assert!(Iterated::<f64, _, 1>::new(logistic(3.0), [1.0]).is_none());
    assert!(Iterated::<f64, _, 1>::new(logistic(3.0), [f64::NAN]).is_none());
    let step = StepSize::new(0.01).unwrap();
    assert!(
        Integrated::<f64, _, 3>::new(Lorenz::classical(), step, [f64::NAN, 0.0, 0.0]).is_none()
    );
    assert!(Integrated::<f64, _, 3>::new(Lorenz::classical(), step, [1e6, 0.0, 0.0]).is_none());
}

/// Below `r = 3` the orbit converges to `1 - 1/r`, which the map fixes.
#[test]
fn the_logistic_map_below_three_converges_to_its_fixed_point() {
    for r in [1.5, 2.0, 2.5, 2.9] {
        let fixed = 1.0 - 1.0 / r;
        close(logistic(r).apply([fixed])[0], fixed, 1e-15);
        let mut orbit = Iterated::<f64, _, 1>::new(logistic(r), [0.3]).unwrap();
        for _ in 0..2000 {
            orbit.step();
        }
        close(orbit.state()[0], fixed, 1e-9);
        assert_eq!(orbit.resets(), 0);
    }
}

/// At `r = 3.2` the closed-form two-cycle is a period-2 orbit, and an orbit converges to it.
#[test]
fn the_logistic_map_at_3_2_falls_into_the_closed_form_two_cycle() {
    let r: f64 = 3.2;
    let root = ((r + 1.0) * (r - 3.0)).sqrt();
    let (lo, hi) = ((r + 1.0 - root) / (2.0 * r), (r + 1.0 + root) / (2.0 * r));
    let map = logistic(r);
    close(map.apply([lo])[0], hi, 1e-15);
    close(map.apply([hi])[0], lo, 1e-15);
    let mut orbit = Iterated::<f64, _, 1>::new(map, [0.3]).unwrap();
    for _ in 0..1000 {
        orbit.step();
    }
    let a = orbit.step()[0];
    let b = orbit.step()[0];
    close(a.min(b), lo, 1e-12);
    close(a.max(b), hi, 1e-12);
}

/// At `r = 4` the Lyapunov exponent is `ln 2`, the mean is 1/2 and the distribution is the
/// arcsine law with the density `1 / (pi sqrt(x (1 - x)))`, whose CDF is `2 asin(sqrt t) / pi`.
#[test]
fn the_logistic_map_at_four_has_the_arcsine_law_and_the_exponent_ln_2() {
    let n = 200_000;
    let mut orbit = Iterated::<f64, _, 1>::new(logistic(4.0), [0.1234]).unwrap();
    let (mut lyapunov, mut sum) = (0.0, 0.0);
    let mut below = [0usize; 3];
    let cuts = [0.1, 0.5, 0.9];
    for _ in 0..n {
        let x = orbit.state()[0];
        lyapunov += (4.0 * (1.0 - 2.0 * x)).abs().ln();
        sum += x;
        for (count, cut) in below.iter_mut().zip(cuts) {
            *count += usize::from(x < cut);
        }
        orbit.step();
    }
    assert_eq!(orbit.resets(), 0);
    close(lyapunov / n as f64, core::f64::consts::LN_2, 0.02);
    close(sum / n as f64, 0.5, 0.01);
    for (count, cut) in below.into_iter().zip(cuts) {
        let cdf = 2.0 * f64::asin(f64::sqrt(cut)) / core::f64::consts::PI;
        close(count as f64 / n as f64, cdf, 0.01);
    }
}

/// `x = 0.5` at `r = 4` maps to 1 and then 0: the orbit is put back at the start, counted.
#[test]
fn a_logistic_orbit_that_lands_on_the_boundary_is_reset_and_counted() {
    let mut orbit = Iterated::<f64, _, 1>::new(logistic(4.0), [0.5]).unwrap();
    for _ in 0..10 {
        assert_eq!(orbit.step(), [0.5]);
    }
    assert_eq!(orbit.resets(), 10);
}

#[test]
fn the_henon_map_fixes_its_closed_form_fixed_points() {
    for (a, b) in [(1.4, 0.3), (0.5, 0.2), (1.0, 0.9)] {
        let map = Henon::new(HenonA::new(a).unwrap(), HenonB::new(b).unwrap());
        let root = ((1.0 - b) * (1.0 - b) + 4.0 * a).sqrt();
        for sign in [-1.0, 1.0] {
            let x = (-(1.0 - b) + sign * root) / (2.0 * a);
            let p = map.apply([x, b * x]);
            close(p[0], x, 1e-14);
            close(p[1], b * x, 1e-14);
        }
    }
}

/// The Jacobian of the map, by central differences (exact up to rounding on a quadratic), has
/// the determinant `-b` at every point.
#[test]
fn the_henon_jacobian_determinant_is_minus_b_everywhere() {
    let (a, b) = (1.4, 0.3);
    let map = henon();
    let h = 1e-4;
    let mut p = points(40);
    for _ in 0..20 {
        let (x, y) = (p.next().unwrap() * 4.0 - 2.0, p.next().unwrap() * 4.0 - 2.0);
        let dx = map.apply([x + h, y]);
        let dx_back = map.apply([x - h, y]);
        let dy = map.apply([x, y + h]);
        let dy_back = map.apply([x, y - h]);
        let j = |p: [f64; 2], m: [f64; 2], i: usize| (p[i] - m[i]) / (2.0 * h);
        let det = j(dx, dx_back, 0) * j(dy, dy_back, 1) - j(dy, dy_back, 0) * j(dx, dx_back, 1);
        close(det, -b, 1e-7);
        close(j(dx, dx_back, 0), -2.0 * a * x, 1e-7);
    }
}

#[test]
fn the_classical_henon_attractor_stays_inside_its_full_scale_without_a_reset() {
    let mut orbit = Iterated::<f64, _, 2>::new(henon(), [0.1, 0.1]).unwrap();
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    for _ in 0..1_000_000 {
        let s = orbit.step();
        max_x = max_x.max(s[0].abs());
        max_y = max_y.max(s[1].abs());
    }
    assert_eq!(orbit.resets(), 0);
    assert!(max_x < 1.5 && max_x > 1.0, "{max_x}");
    close(max_y, 0.3 * max_x, 0.05);
}

#[test]
fn a_henon_orbit_with_an_escaping_parameter_is_reset_not_latched() {
    let map = Henon::new(HenonA::new(2.0).unwrap(), HenonB::new(1.0).unwrap());
    let mut orbit = Iterated::<f64, _, 2>::new(map, [3.0, 3.0]).unwrap();
    for _ in 0..100 {
        let s = orbit.step();
        assert!(s.iter().all(|v| v.is_finite()));
    }
    assert!(orbit.resets() > 0);
}

#[test]
fn the_lorenz_fixed_points_are_the_closed_form_ones() {
    let lorenz = Lorenz::classical();
    let (rho, beta): (f64, f64) = (28.0, 8.0 / 3.0);
    let c = (beta * (rho - 1.0)).sqrt();
    for p in [[0.0, 0.0, 0.0], [c, c, rho - 1.0], [-c, -c, rho - 1.0]] {
        for d in lorenz.derivative(p) {
            close(d, 0.0, 1e-12);
        }
    }
}

/// The divergence is `-(sigma + 1 + beta)` at every point (central differences, exact up to
/// rounding on a quadratic field).
#[test]
fn the_lorenz_divergence_is_minus_sigma_plus_one_plus_beta() {
    let lorenz = Lorenz::classical();
    let h = 1e-4;
    let mut p = points(60);
    for _ in 0..20 {
        let x = [0; 3].map(|_| p.next().unwrap() * 60.0 - 30.0);
        let div: f64 = (0..3)
            .map(|i| {
                let (mut up, mut down) = (x, x);
                up[i] += h;
                down[i] -= h;
                (lorenz.derivative(up)[i] - lorenz.derivative(down)[i]) / (2.0 * h)
            })
            .sum();
        close(div, -(10.0 + 1.0 + 8.0 / 3.0), 1e-6);
    }
}

/// A small volume of states shrinks, over the time `T`, by `exp(-(sigma + 1 + beta) T)`: the
/// determinant of the Jacobian of the RK4 flow map, by central differences, over `T = 0.1`.
#[test]
fn the_lorenz_flow_map_shrinks_volume_at_the_divergence() {
    let t_end: f64 = 0.1;
    let (h, dt) = (1e-5, 0.001);
    let advance = |start: [f64; 3]| {
        let mut run = flow(Lorenz::classical(), dt, start);
        for _ in 0..100 {
            run.step();
        }
        run.state()
    };
    let at = [1.0, 2.0, 20.0];
    let columns: [[f64; 3]; 3] = core::array::from_fn(|j| {
        let (mut up, mut down) = (at, at);
        up[j] += h;
        down[j] -= h;
        let (u, d) = (advance(up), advance(down));
        core::array::from_fn(|i| (u[i] - d[i]) / (2.0 * h))
    });
    let [a, b, c] = columns;
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1])
        + c[0] * (a[1] * b[2] - a[2] * b[1]);
    let want = (-(10.0 + 1.0 + 8.0 / 3.0) * t_end).exp();
    close(det / want, 1.0, 1e-6);
}

/// With `V = x^2 + y^2 + (z - sigma - rho)^2`, `dV/dt / 2 = -sigma x^2 - y^2 - beta z^2 +
/// beta (sigma + rho) z` (the identity the trapping ball rests on).
#[test]
fn the_lorenz_energy_rate_identity_holds() {
    let lorenz = Lorenz::classical();
    let (sigma, rho, beta) = (10.0, 28.0, 8.0 / 3.0);
    let mut p = points(30);
    for _ in 0..10 {
        let x = [0; 3].map(|_| p.next().unwrap() * 80.0 - 20.0);
        let f = lorenz.derivative(x);
        let rate = x[0] * f[0] + x[1] * f[1] + (x[2] - sigma - rho) * f[2];
        let want =
            -sigma * x[0] * x[0] - x[1] * x[1] - beta * x[2] * x[2] + beta * (sigma + rho) * x[2];
        close(rate, want, 1e-8 * (1.0 + want.abs()));
    }
}

#[test]
fn the_lorenz_orbit_stays_inside_the_trapping_ball_and_its_full_scale() {
    let mut orbit = flow(Lorenz::classical(), 0.01, [1.0, 1.0, 1.0]);
    let radius = 8.0 / 3.0 * 38.0;
    let (mut max_x, mut min_z, mut max_z) = (0.0f64, f64::MAX, 0.0f64);
    for _ in 0..500_000 {
        let s = orbit.step();
        let v = s[0] * s[0] + s[1] * s[1] + (s[2] - 38.0) * (s[2] - 38.0);
        assert!(v <= radius * radius);
        max_x = max_x.max(s[0].abs());
        min_z = min_z.min(s[2]);
        max_z = max_z.max(s[2]);
    }
    assert_eq!(orbit.resets(), 0);
    assert!(max_x < 25.0 && max_x > 15.0, "{max_x}");
    assert!(
        min_z > 0.0 && max_z < 50.0 && max_z > 40.0,
        "{min_z} {max_z}"
    );
}

#[test]
fn the_rossler_fixed_points_and_divergence_are_the_closed_form_ones() {
    let rossler = Rossler::classical();
    let (a, b, c): (f64, f64, f64) = (0.2, 0.2, 5.7);
    let root = (c * c - 4.0 * a * b).sqrt();
    for x in [(c - root) / 2.0, (c + root) / 2.0] {
        for d in rossler.derivative([x, -x / a, x / a]) {
            close(d, 0.0, 1e-12);
        }
    }
    let h = 1e-4;
    let at = [3.0, -2.0, 1.5];
    let div: f64 = (0..3)
        .map(|i| {
            let (mut up, mut down) = (at, at);
            up[i] += h;
            down[i] -= h;
            (rossler.derivative(up)[i] - rossler.derivative(down)[i]) / (2.0 * h)
        })
        .sum();
    close(div, a + at[0] - c, 1e-8);
}

#[test]
fn the_rossler_orbit_stays_inside_its_full_scale_without_a_reset() {
    let mut orbit = flow(Rossler::classical(), 0.02, [1.0, 1.0, 1.0]);
    let mut max_x = 0.0f64;
    for _ in 0..500_000 {
        max_x = max_x.max(orbit.step()[0].abs());
    }
    assert_eq!(orbit.resets(), 0);
    assert!(max_x < 15.0 && max_x > 8.0, "{max_x}");
}

/// On `dx/dt = -x` the error of one unit of time falls by 16 when the step halves.
#[test]
fn rk4_error_scales_as_the_step_to_the_fourth_power() {
    let error = |steps: u32| {
        let h = 1.0 / f64::from(steps);
        let mut x = [1.0];
        for _ in 0..steps {
            x = rk4(|x: [f64; 1]| [-x[0]], x, h);
        }
        (x[0] - (-1.0f64).exp()).abs()
    };
    let (e1, e2, e3) = (error(8), error(16), error(32));
    close(e1 / e2, 16.0, 1.0);
    close(e2 / e3, 16.0, 0.5);
}

/// The harmonic oscillator keeps its energy to the order of the method.
#[test]
fn rk4_keeps_the_energy_of_a_harmonic_oscillator_to_fourth_order() {
    let drift = |steps: u32| {
        let h = 2.0 * core::f64::consts::PI / f64::from(steps);
        let mut x = [1.0, 0.0];
        for _ in 0..steps {
            x = rk4(|x: [f64; 2]| [x[1], -x[0]], x, h);
        }
        (x[0] * x[0] + x[1] * x[1] - 1.0).abs()
    };
    assert!(drift(100) < 1e-5);
    assert!(drift(200) < drift(100) / 8.0);
}

#[test]
fn a_flow_step_too_large_for_the_system_is_reset_not_latched() {
    // sigma and beta large make the system stiff past what the step can follow.
    let stiff = Lorenz::new(
        Coefficient::new(1000.0).unwrap(),
        Coefficient::new(28.0).unwrap(),
        Coefficient::new(1000.0).unwrap(),
    );
    let mut orbit = flow(stiff, 0.1, [1.0, 1.0, 1.0]);
    for _ in 0..200 {
        let s = orbit.step();
        assert!(s.iter().all(|v| v.is_finite()));
    }
    assert!(orbit.resets() > 0);
}

#[test]
fn the_output_is_within_unit_range_and_the_stream_is_independent_of_the_block_size() {
    let mut whole = [0.0f32; 1000];
    let mut a =
        Integrated::<f32, _, 3>::new(Lorenz::classical(), StepSize::new(0.01).unwrap(), [1.0; 3])
            .unwrap();
    a.process(&mut whole);
    let mut pieces = [0.0f32; 1000];
    let mut b =
        Integrated::<f32, _, 3>::new(Lorenz::classical(), StepSize::new(0.01).unwrap(), [1.0; 3])
            .unwrap();
    for chunk in pieces.chunks_mut(7) {
        b.process(chunk);
    }
    assert_eq!(whole, pieces);
    assert!(whole.iter().all(|y| y.abs() <= 1.0));
    assert!(whole.iter().any(|y| y.abs() > 0.1));
}

#[test]
fn restart_returns_to_the_start_and_keeps_the_count() {
    let mut orbit = Iterated::<f64, _, 2>::new(henon(), [0.1, 0.1]).unwrap();
    let first: Vec<_> = (0..5).map(|_| orbit.step()).collect();
    orbit.restart();
    let again: Vec<_> = (0..5).map(|_| orbit.step()).collect();
    assert_eq!(first, again);
}

/// A state past the full scale gives the end of the range, not a value beyond it.
#[test]
fn the_output_clamps_a_state_past_the_full_scale() {
    assert_eq!(henon().output([3.0f64, 0.0]), 1.0);
    assert_eq!(henon().output([-3.0f64, 0.0]), -1.0);
    close(henon().output([0.75f64, 0.0]), 0.5, 1e-15);
    assert_eq!(logistic(4.0).output([0.25f64]), -0.5);
}

/// A retarget to the system and step in force changes no sample, and one to another goes on from
/// the state the orbit is in: the next state is that of the new flow started there.
#[test]
fn a_retarget_keeps_the_state() {
    let other = Lorenz::new(
        Coefficient::new(10.0).unwrap(),
        Coefficient::new(35.0).unwrap(),
        Coefficient::new(8.0 / 3.0).unwrap(),
    );
    let h = StepSize::new(0.01).unwrap();
    let mut orbit = flow(Lorenz::classical(), 0.01, [1.0, 1.0, 1.0]);
    let mut untouched = orbit.clone();
    for _ in 0..500 {
        orbit.step();
        untouched.step();
    }
    orbit.retarget(Lorenz::classical(), h).unwrap();
    for _ in 0..100 {
        assert_eq!(orbit.step(), untouched.step());
    }
    let mut from_here = flow(other, 0.005, orbit.state());
    orbit
        .retarget(other, StepSize::new(0.005).unwrap())
        .unwrap();
    for _ in 0..100 {
        assert_eq!(orbit.step(), from_here.step());
    }
    assert_eq!(orbit.resets(), 0);

    let mut map = Iterated::<f64, _, 1>::new(logistic(3.5), [0.3]).unwrap();
    map.step();
    let [x] = map.state();
    map.retarget(logistic(3.9)).unwrap();
    assert_eq!(map.step(), [3.9 * x * (1.0 - x)]);
}

/// A system whose bound leaves the start out is refused and the orbit goes on as it was; a state
/// the new bound leaves out goes back to the start, inside it, and is counted once.
#[test]
fn a_retarget_keeps_the_start_inside_the_bound() {
    let h = StepSize::new(0.01).unwrap();
    let c = |v| Coefficient::new(v).unwrap();
    let small = Lorenz::new(c(0.5), c(0.5), c(0.5));
    let mut orbit = flow(Lorenz::classical(), 0.01, [1.0, 1.0, 1.0]);
    let mut untouched = orbit.clone();
    assert_eq!(orbit.retarget(small, h), Err(StartOutsideBound));
    assert_eq!(orbit.step(), untouched.step());

    // A tight ball, about (0, 0, 3) of radius 3, which holds the start and not the classical orbit.
    let tight = Lorenz::new(c(1.0), c(2.0), c(1.0));
    for _ in 0..500 {
        orbit.step();
    }
    assert!(!Flow::<f64, 3>::contains(&tight, orbit.state()));
    orbit.retarget(tight, h).unwrap();
    assert_eq!(orbit.step(), [1.0, 1.0, 1.0]);
    for _ in 0..1_000 {
        orbit.step();
    }
    assert_eq!(orbit.resets(), 1);
}

/// Each map and flow reads back the coefficients it was built with, each from its own place.
#[test]
fn the_coefficients_of_a_map_and_a_flow_read_back() {
    let c = |v| Coefficient::new(v).unwrap();
    let (a, b) = (HenonA::new(1.1).unwrap(), HenonB::new(0.2).unwrap());
    let henon = Henon::new(a, b);
    assert_eq!((henon.a(), henon.b()), (a, b));

    let lorenz = Lorenz::new(c(2.0), c(3.0), c(4.0));
    assert_eq!(
        (lorenz.sigma(), lorenz.rho(), lorenz.beta()),
        (c(2.0), c(3.0), c(4.0))
    );

    let rossler = Rossler::new(c(5.0), c(6.0), c(7.0));
    assert_eq!(
        (rossler.a(), rossler.b(), rossler.c()),
        (c(5.0), c(6.0), c(7.0))
    );
}

#[cfg(feature = "param")]
#[test]
fn a_parameter_is_a_param_value_with_its_own_range() {
    use tutti_param::{Param, ParamValue};

    /// A write lands in the param; the range's edge is a value and what is past it is not.
    fn check<P: ParamValue + core::fmt::Debug>(start: P, next: P, edge: f64, past: f64) {
        let control = Param::new(start);
        let reader = control.clone();
        control.store(next);
        assert_eq!(reader.load(), next);
        assert_eq!(P::checked_from_cell(next.to_cell()), Some(next));
        assert!(P::checked_from_cell(edge).is_some());
        assert_eq!(P::checked_from_cell(past), None);
        assert_eq!(P::checked_from_cell(f64::NAN), None);
        assert_eq!(P::from_cell(past).to_cell(), edge);
    }

    let rate = |v| LogisticRate::new(v).unwrap();
    check(rate(1.0), rate(3.5), 4.0, 4.1);
    let a = |v| HenonA::new(v).unwrap();
    check(a(1.0), a(1.4), 2.0, 2.1);
    let b = |v| HenonB::new(v).unwrap();
    check(b(0.1), b(0.3), 1.0, 1.1);
    let c = |v| Coefficient::new(v).unwrap();
    check(c(1.0), c(28.0), 1000.0, 1000.5);
    let h = |v| StepSize::new(v).unwrap();
    check(h(0.01), h(0.005), 0.1, 0.2);
}
