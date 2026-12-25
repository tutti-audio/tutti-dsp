use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_section::{Decay, SecondOrder, Section, negligible};
use tutti_units::{Db, Real, Tail};

/// A damped resonator as a rotating pair of states, the section of one mode.
///
/// The state `s` turns by the angle `w` and shrinks by the radius `r` each frame and takes the
/// input into its first component: `s[n] = r R(w) s[n-1] + (g x[n], 0)`, and the output is the
/// second component. So `h[n] = g r^n sin(w n)`, the impulse response of
/// `g r sin(w) z^-1 / (1 - 2 r cos(w) z^-1 + r^2 z^-2)`.
///
/// # Coefficients that move
///
/// `r R(w)` shrinks every state by `r`, so under any sequence of coefficients with radii at most
/// `r < 1` the state never grows without input and stays under `peak sum r^n` with it. A blend of
/// two sets is such a set, since `(r cos w, r sin w)` blends inside the disc of the larger radius.
/// A direct-form section has no such bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rotor<F> {
    /// `r cos w`.
    pub(crate) cos: F,
    /// `r sin w`.
    pub(crate) sin: F,
    /// The weight of the input.
    pub(crate) gain: F,
}

impl<F: Real> Rotor<F> {
    /// No state is kept and nothing comes out.
    pub(crate) const SILENT: Self = Self {
        cos: F::ZERO,
        sin: F::ZERO,
        gain: F::ZERO,
    };

    /// The bound of what the rotor gives from `state` with no input: its poles are `cos +- i sin`.
    fn zero_input(&self, state: &RotorState<F>) -> Decay {
        let mut state = *state;
        let y = [(); 2].map(|()| self.tick(&mut state, F::ZERO).into());
        let (cos, sin): (f64, f64) = (self.cos.into(), self.sin.into());
        let poles = [Complex64::new(cos, sin), Complex64::new(cos, -sin)];
        Decay::zero_input(&poles, &y)
    }

    /// The transfer function as a direct-form section, in `f64` from the stored values: the
    /// bounds are read from it.
    fn transfer(&self) -> SecondOrder<f64> {
        let (cos, sin, gain): (f64, f64, f64) =
            (self.cos.into(), self.sin.into(), self.gain.into());
        SecondOrder {
            b0: 0.0,
            b1: gain * sin,
            b2: 0.0,
            a1: -2.0 * cos,
            a2: cos * cos + sin * sin,
        }
    }
}

/// The pair of states of a [`Rotor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RotorState<F>([F; 2]);

impl<F: Real> Default for RotorState<F> {
    fn default() -> Self {
        Self([F::ZERO; 2])
    }
}

impl<F: Real> Lerp for Rotor<F> {
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            cos: lerp_step(self.cos, to.cos, k, n),
            sin: lerp_step(self.sin, to.sin, k, n),
            gain: lerp_step(self.gain, to.gain, k, n),
        }
    }

    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.cos, to.cos)
            + step_distance(self.sin, to.sin)
            + step_distance(self.gain, to.gain)
    }
}

impl<F: Real> Section for Rotor<F> {
    type Sample = F;
    type State = RotorState<F>;
    /// No rotor passes its input unchanged. This one gives nothing, and fills the places a bank
    /// does not run.
    const IDENTITY: Self = Self::SILENT;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        let [u, v] = state.0;
        let re = self.cos * u - self.sin * v + self.gain * x;
        let im = self.sin * u + self.cos * v;
        // A ring ends at exactly 0, as the other sections of the tutti crates do.
        let level = negligible::<F>();
        *state = if re.abs() < level && im.abs() < level {
            RotorState::default()
        } else {
            RotorState([re, im])
        };
        im
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(|s| s.is_finite())
    }

    fn tail(&self, floor: Db) -> Tail {
        self.transfer().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.transfer().radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.transfer().weight(s)
    }

    fn head(&self) -> f64 {
        0.0
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        self.zero_input(state).peak_tail(level)
    }
}
