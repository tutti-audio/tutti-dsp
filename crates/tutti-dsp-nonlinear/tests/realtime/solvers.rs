//! The solvers are pure functions of their arguments: they allocate nothing.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_nonlinear::{NEWTON_CAP, newton, newton_warm, wright_omega};

#[test]
fn the_newton_solves_and_wright_omega_allocate_nothing() {
    assert_no_alloc(|| {
        let f = |u: f64| (u * u - 2.0, 2.0 * u);
        let a = newton::<f64, NEWTON_CAP>(f, 1.5);
        let b = newton_warm::<f32, NEWTON_CAP>(|u| (u * u - 2.0, 2.0 * u), 1.5, f32::NAN);
        let c = wright_omega(1.7f64) + f64::from(wright_omega(-3.0f32));
        assert!(a.is_finite() && b.is_finite() && c.is_finite());
    });
}
