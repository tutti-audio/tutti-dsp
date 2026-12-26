use tutti_units::Real;

/// Takes one step of size `h` of the classical fourth-order Runge-Kutta method for `dx/dt = f(x)`.
///
/// This is how [`Integrated`](crate::Integrated) moves a flow. It calls `f` four times and does not
/// allocate.
///
/// The step is `x + h (k1 + 2 k2 + 2 k3 + k4) / 6` with `k1 = f(x)`, `k2 = f(x + h k1 / 2)`,
/// `k3 = f(x + h k2 / 2)` and `k4 = f(x + h k3)`. The error of one step is of order `h^5`, and over
/// a fixed span of order `h^4`: halving the step divides it by 16.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::rk4;
///
/// // dx/dt = -x from 1: one step of 0.1 gives e^-0.1 to within 1e-7.
/// let x = rk4(|x: [f64; 1]| [-x[0]], [1.0], 0.1);
/// assert!((x[0] - (-0.1f64).exp()).abs() < 1e-7);
/// ```
#[must_use]
pub fn rk4<F: Real, const N: usize>(f: impl Fn([F; N]) -> [F; N], x: [F; N], h: F) -> [F; N] {
    let half = F::lit(0.5) * h;
    let k1 = f(x);
    let k2 = f(offset(x, k1, half));
    let k3 = f(offset(x, k2, half));
    let k4 = f(offset(x, k3, h));
    let sixth = h / F::lit(6.0);
    let two = F::lit(2.0);
    core::array::from_fn(|i| x[i] + sixth * (k1[i] + two * (k2[i] + k3[i]) + k4[i]))
}

/// `x + scale * k`.
fn offset<F: Real, const N: usize>(x: [F; N], k: [F; N], scale: F) -> [F; N] {
    core::array::from_fn(|i| x[i] + scale * k[i])
}
