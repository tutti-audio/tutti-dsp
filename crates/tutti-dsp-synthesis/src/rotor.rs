use core::marker::PhantomData;

use num_complex::Complex64;
use tutti_buffers::Float;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_section::{Decay, Parallel, SecondOrder, Section, negligible};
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
///
/// # `f64` for every audio type
///
/// The coefficients and the state are `f64`. A mode with a `T60` of minutes has a radius within
/// `1e-7` of 1, which `f32` does not tell from 1: the narrowed pair lands outside the circle and the
/// ring grows, or inside by the wrong amount and it decays at the wrong rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rotor<F> {
    /// `r cos w`.
    pub(crate) cos: f64,
    /// `r sin w`.
    pub(crate) sin: f64,
    /// The weight of the input.
    pub(crate) gain: f64,
    /// The type of the audio that runs through it.
    float: PhantomData<F>,
}

impl<F: Real> Rotor<F> {
    /// No state is kept and nothing comes out.
    pub(crate) const SILENT: Self = Self::new(0.0, 0.0, 0.0);

    /// The rotor of `r cos w`, `r sin w` and the input's weight.
    pub(crate) const fn new(cos: f64, sin: f64, gain: f64) -> Self {
        Self {
            cos,
            sin,
            gain,
            float: PhantomData,
        }
    }

    /// The bound of what the rotor gives from `state` with no input: its poles are `cos +- i sin`.
    fn zero_input(&self, state: &RotorState) -> Decay {
        let mut state = *state;
        let y = [(); 2].map(|()| self.tick(&mut state, 0.0));
        let (cos, sin) = (self.cos, self.sin);
        let poles = [Complex64::new(cos, sin), Complex64::new(cos, -sin)];
        Decay::zero_input(&poles, &y)
    }

    /// The transfer function as a direct-form section, in `f64` from the stored values: the
    /// bounds are read from it.
    fn transfer(&self) -> SecondOrder {
        let Self { cos, sin, gain, .. } = *self;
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
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RotorState([f64; 2]);

impl<F: Real> Lerp for Rotor<F> {
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            cos: lerp_step(self.cos, to.cos, k, n),
            sin: lerp_step(self.sin, to.sin, k, n),
            gain: lerp_step(self.gain, to.gain, k, n),
            float: PhantomData,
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
    type Sample = f64;
    type State = RotorState;
    /// No rotor passes its input unchanged. This one gives nothing, and fills the places a bank
    /// does not run.
    const IDENTITY: Self = Self::SILENT;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: f64) -> f64 {
        let [u, v] = state.0;
        let re = self.cos * u - self.sin * v + self.gain * x;
        let im = self.sin * u + self.cos * v;
        // A ring ends at exactly 0, as the other sections of the tutti crates do, at the level
        // under which the audio's type has nothing left to hear.
        let level: f64 = negligible::<F>().into();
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

/// The rotors of one bank, side by side. The audio is `F` and is converted once on the way in and
/// once on the way out: the rotors run and their outputs add in `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rotors<F, const MAX: usize>(pub(crate) Parallel<Rotor<F>, MAX>);

impl<F: Float, const MAX: usize> Lerp for Rotors<F, MAX> {
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self(self.0.lerp(&to.0, k, n))
    }

    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        self.0.distance(&to.0)
    }
}

impl<F: Float, const MAX: usize> Section for Rotors<F, MAX> {
    type Sample = F;
    type State = <Parallel<Rotor<F>, MAX> as Section>::State;
    const IDENTITY: Self = Self(Parallel::IDENTITY);

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        F::from_f64(self.0.tick(state, x.into()))
    }

    fn is_finite(state: &Self::State) -> bool {
        <Parallel<Rotor<F>, MAX> as Section>::is_finite(state)
    }

    fn tail(&self, floor: Db) -> Tail {
        self.0.tail(floor)
    }

    fn radius(&self) -> f64 {
        self.0.radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.0.weight(s)
    }

    fn head(&self) -> f64 {
        self.0.head()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.0.state_weight(state, s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        self.0.state_tail(state, level)
    }
}
