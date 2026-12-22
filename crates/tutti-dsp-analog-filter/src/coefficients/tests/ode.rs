//! The per-stage model against the continuous ladder's differential equation.

use core::f64::consts::TAU;

use tutti_dsp_fixtures::radau5_step;

use super::*;

/// The derivatives `y_n'` and `y_n'''` of the continuous ladder's state at `t`, from the
/// jets of each signal in time (its value and first three derivatives), the stage equations
/// `y_n^(m+1) = w (a_(n-1)^(m) - y_n^(m))` taken order by order, with `a = tanh v`,
/// `s = 1 - a^2`, `a' = s v'`, `a'' = s v'' - 2 a s v'^2` and
/// `a''' = s v''' - 6 a s v' v'' + (4 a^2 - 2 s) s v'^3`.
fn state_jets(ode: &Ode, t: f64, y: &[f64; 4]) -> [[f64; 4]; 4] {
    let omega = TAU * ode.f;
    let a = ode.amplitude;
    let x = [
        a * (omega * t).sin(),
        a * omega * (omega * t).cos(),
        -a * omega * omega * (omega * t).sin(),
        -a * omega.powi(3) * (omega * t).cos(),
    ];
    let mut yj = [[0.0f64; 4]; 4];
    for n in 0..4 {
        yj[n][0] = y[n];
    }
    for m in 0..3 {
        for n in 0..4 {
            let v: [f64; 4] = if n == 0 {
                core::array::from_fn(|q| x[q] - ode.k * yj[3][q])
            } else {
                yj[n - 1]
            };
            let th = v[0].tanh();
            let s = 1.0 - th * th;
            let aj = [
                th,
                s * v[1],
                s * v[2] - 2.0 * th * s * v[1] * v[1],
                s * v[3] - 6.0 * th * s * v[1] * v[2]
                    + (4.0 * th * th - 2.0 * s) * s * v[1].powi(3),
            ];
            yj[n][m + 1] = ode.w * (aj[m] - yj[n][m]);
        }
    }
    yj
}

/// The continuous nonlinear ladder `y1' = w (tanh(x - k y4) - y1)`, `yn' = w (tanh y(n-1) -
/// yn)`, driven by `x(t) = amplitude sin(2 pi f t)`.
struct Ode {
    w: f64,
    k: f64,
    amplitude: f64,
    f: f64,
}

impl Ode {
    fn x(&self, t: f64) -> f64 {
        self.amplitude * (TAU * self.f * t).sin()
    }

    fn rhs(&self, t: f64, y: &[f64; 4]) -> [f64; 4] {
        let a = [
            (self.x(t) - self.k * y[3]).tanh(),
            y[0].tanh(),
            y[1].tanh(),
            y[2].tanh(),
        ];
        core::array::from_fn(|n| self.w * (a[n] - y[n]))
    }

    fn jacobian(&self, t: f64, y: &[f64; 4]) -> [[f64; 4]; 4] {
        let u = self.x(t) - self.k * y[3];
        let sech2 = |v: f64| 1.0 - v.tanh() * v.tanh();
        let mut j = [[0.0; 4]; 4];
        for (n, row) in j.iter_mut().enumerate() {
            row[n] = -self.w;
        }
        j[0][3] = -self.w * self.k * sech2(u);
        for n in 1..4 {
            j[n][n - 1] = self.w * sech2(y[n - 1]);
        }
        j
    }
}

/// A hot sine through the 24 dB per-stage ladder ([`LadderCoefficients::tick_per_stage`]) against the continuous ladder ODE integrated by
/// Radau IIA at 64 times the rate (`1e-13` relative Newton tolerance, local error `O((w h)^6)` with
/// `w h < 1e-3` per substep: exact to the tolerance): `fc` 400 Hz, `k = 2.4`, a 250 Hz sine
/// of amplitude 3 at 48 kHz (`u` swings past 2: the saturators bite).
///
/// The ladder is the trapezoidal rule of step `h = 1 / fs` on the ODE with the corner
/// `w' = w (1 + d)`, `d = tan(w h / 2) / (w h / 2) - 1` (the prewarp). Its error `e` against
/// the ODE obeys, to the next order in `h`, `e' = J e + phi` with `J` the ODE's Jacobian along
/// its solution and `phi_n = (h^2 / 12) y_n''' + d y_n'` (the trapezoid's local error rate
/// and the corner's shift). The test integrates that variational equation along the same
/// Radau run, `y_n'''` and `y_n'` from the derivative jets of the ODE ([`state_jets`]), and
/// the ladder's difference from the reference at each of 480 samples is the predicted
/// error to `8 (w h)^2` of the prediction's peak (the neglected terms are a factor `(w h)^2`
/// smaller, `w h = 0.052`; 8 is the constant they carry).
#[test]
fn a_hot_sine_matches_the_continuous_ladder_ode_integrated_at_64_times_the_rate() {
    let (fc, resonance, amplitude, f) = (400.0, 0.6, 3.0, 250.0);
    let ode = Ode {
        w: TAU * fc,
        k: 4.0 * resonance,
        amplitude,
        f,
    };
    let c = set(LadderType::LP24, fc, resonance, LadderSaturation::PerStage);
    let n = 480;
    let h = 1.0 / RATE.get();
    let wh = ode.w * h;
    let d = (wh / 2.0).tan() / (wh / 2.0) - 1.0;
    let substeps = 64;
    let hs = h / f64::from(substeps);

    let mut state = LadderState::default();
    let ladder: Vec<f64> = (0..n)
        .map(|i| c.tick_per_stage(&mut state, ode.x(i as f64 * h)))
        .collect();

    // The reference and the predicted error together: the 8-state system `(y, e)`.
    let rhs = |t: f64, z: &[f64; 8]| -> [f64; 8] {
        let y: [f64; 4] = core::array::from_fn(|i| z[i]);
        let e: [f64; 4] = core::array::from_fn(|i| z[4 + i]);
        let fy = ode.rhs(t, &y);
        let jets = state_jets(&ode, t, &y);
        let j = ode.jacobian(t, &y);
        core::array::from_fn(|i| {
            if i < 4 {
                fy[i]
            } else {
                let q = i - 4;
                (0..4).map(|p| j[q][p] * e[p]).sum::<f64>()
                    + h * h / 12.0 * jets[q][3]
                    + d * jets[q][1]
            }
        })
    };
    // The Newton iteration's Jacobian omits the coupling of `e'` to `y` (of the size of `e`,
    // about 1e-3): the iteration converges to the same stage slopes.
    let jac = |t: f64, z: &[f64; 8]| -> [[f64; 8]; 8] {
        let y: [f64; 4] = core::array::from_fn(|i| z[i]);
        let j = ode.jacobian(t, &y);
        let mut m = [[0.0; 8]; 8];
        for r in 0..4 {
            for q in 0..4 {
                m[r][q] = j[r][q];
                m[4 + r][4 + q] = j[r][q];
            }
        }
        m
    };
    let mut z = [0.0f64; 8];
    let mut t = 0.0;
    let mut predicted = Vec::with_capacity(n);
    let mut reference = Vec::with_capacity(n);
    let mut u_peak = 0.0f64;
    for _ in 0..n {
        reference.push(z[3]);
        predicted.push(z[7]);
        u_peak = u_peak.max((ode.x(t) - ode.k * z[3]).abs());
        for _ in 0..substeps {
            z = radau5_step(&rhs, &jac, t, &z, hs);
            t += hs;
        }
    }
    assert!(u_peak > 2.0, "the saturators bite: {u_peak}");
    let peak_error = predicted.iter().fold(0.0f64, |p, e| p.max(e.abs()));
    assert!(
        peak_error > 1e-5,
        "the discretization error is there to see: {peak_error:e}"
    );
    let tolerance = 8.0 * wh * wh * peak_error;
    let worst = (0..n)
        .map(|i| (ladder[i] - reference[i] - predicted[i]).abs())
        .fold(0.0f64, f64::max);
    assert!(
        worst <= tolerance,
        "ladder - ode - predicted error: {worst:e} over {tolerance:e} (peak error {peak_error:e})"
    );
}
