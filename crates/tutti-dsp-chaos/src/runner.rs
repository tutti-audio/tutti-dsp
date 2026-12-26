use tutti_units::Real;

use crate::{StepSize, rk4};

/// [`retarget`](Integrated::retarget) refused new settings whose bounds leave out the orbit's
/// start.
///
/// An orbit that escaped could not then be put back inside them. Nothing changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StartOutsideBound;

impl core::fmt::Display for StartOutsideBound {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("the orbit's start is outside the new system's bound")
    }
}

impl core::error::Error for StartOutsideBound {}

/// A rule that gives the next values from the current ones, run by [`Iterated`].
///
/// `F` is `f32` or `f64` and `K` is how many numbers it keeps.
///
/// # Examples
///
/// A map that flips the sign each step:
///
/// ```
/// use tutti_dsp_chaos::{ChaosMap, Iterated};
///
/// struct Flip;
///
/// impl ChaosMap<f64, 1> for Flip {
///     fn apply(&self, x: [f64; 1]) -> [f64; 1] {
///         [-x[0]]
///     }
///     fn contains(&self, x: [f64; 1]) -> bool {
///         x[0].abs() <= 1.0
///     }
///     fn output(&self, x: [f64; 1]) -> f64 {
///         x[0]
///     }
/// }
///
/// let mut orbit = Iterated::new(Flip, [0.5]).unwrap();
/// assert_eq!([orbit.tick(), orbit.tick()], [-0.5, 0.5]);
/// ```
pub trait ChaosMap<F: Real, const K: usize> {
    /// Returns the next values.
    ///
    /// See [`ChaosMap`] for an example.
    fn apply(&self, x: [F; K]) -> [F; K];

    /// Returns `true` if `x` is within the bounds. A value that is not finite never is.
    ///
    /// See [`ChaosMap`] for an example.
    fn contains(&self, x: [F; K]) -> bool;

    /// Returns the sample that `x` stands for, from -1 to 1.
    ///
    /// See [`ChaosMap`] for an example.
    fn output(&self, x: [F; K]) -> F;
}

/// A rule for how values change over time, `dx/dt = f(x)`, run by [`Integrated`].
///
/// `F` is `f32` or `f64` and `N` is how many numbers it keeps.
///
/// # Examples
///
/// A value that decays:
///
/// ```
/// use tutti_dsp_chaos::{Flow, Integrated, StepSize};
///
/// struct Decay;
///
/// impl Flow<f64, 1> for Decay {
///     fn derivative(&self, x: [f64; 1]) -> [f64; 1] {
///         [-x[0]]
///     }
///     fn contains(&self, x: [f64; 1]) -> bool {
///         x[0].abs() <= 1.0
///     }
///     fn output(&self, x: [f64; 1]) -> f64 {
///         x[0]
///     }
/// }
///
/// let mut orbit = Integrated::new(Decay, StepSize::new(0.1).unwrap(), [1.0]).unwrap();
/// assert!((orbit.tick() - (-0.1f64).exp()).abs() < 1e-7);
/// ```
pub trait Flow<F: Real, const N: usize> {
    /// Returns the rate of change at `x`.
    ///
    /// See [`Flow`] for an example.
    fn derivative(&self, x: [F; N]) -> [F; N];

    /// Returns `true` if `x` is within the bounds. A value that is not finite never is.
    ///
    /// See [`Flow`] for an example.
    fn contains(&self, x: [F; N]) -> bool;

    /// Returns the sample that `x` stands for, from -1 to 1.
    ///
    /// See [`Flow`] for an example.
    fn output(&self, x: [F; N]) -> F;
}

/// `x / full_scale`, clamped to `[-1, 1]`.
pub(crate) fn scaled<F: Real>(x: F, full_scale: F) -> F {
    let y = x / full_scale;
    if y > F::ONE {
        F::ONE
    } else if y < -F::ONE {
        -F::ONE
    } else {
        y
    }
}

// How a system takes one step: the state after a step, whether a state is inside the bound,
// and the sample a state stands for. `MapStep` steps a `ChaosMap` and `Rk4Step` steps a
// `Flow`; `Runner` runs either.
pub(crate) trait Stepper<F: Real, const N: usize> {
    fn advance(&self, x: [F; N]) -> [F; N];

    fn contains(&self, x: [F; N]) -> bool;

    fn output(&self, x: [F; N]) -> F;
}

// A `ChaosMap` stepped by one application of the map.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MapStep<M> {
    map: M,
}

impl<F: Real, M: ChaosMap<F, K>, const K: usize> Stepper<F, K> for MapStep<M> {
    fn advance(&self, x: [F; K]) -> [F; K] {
        self.map.apply(x)
    }

    fn contains(&self, x: [F; K]) -> bool {
        self.map.contains(x)
    }

    fn output(&self, x: [F; K]) -> F {
        self.map.output(x)
    }
}

// A `Flow` stepped by one `rk4` step of a fixed size.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rk4Step<F, S> {
    system: S,
    step: F,
}

impl<F: Real, S: Flow<F, N>, const N: usize> Stepper<F, N> for Rk4Step<F, S> {
    fn advance(&self, x: [F; N]) -> [F; N] {
        rk4(|y| self.system.derivative(y), x, self.step)
    }

    fn contains(&self, x: [F; N]) -> bool {
        self.system.contains(x)
    }

    fn output(&self, x: [F; N]) -> F {
        self.system.output(x)
    }
}

// A `Stepper` run one step a sample from a start state. A step that leaves the bound puts the
// state back at the start and adds one to the reset count; the returned state is then the
// start. `Iterated` and `Integrated` wrap it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Runner<F: Real, T, const N: usize> {
    stepper: T,
    start: [F; N],
    state: [F; N],
    resets: u64,
}

impl<F: Real, T: Stepper<F, N>, const N: usize> Runner<F, T, N> {
    fn starting(stepper: T, start: [F; N]) -> Option<Self> {
        stepper.contains(start).then_some(Self {
            stepper,
            start,
            state: start,
            resets: 0,
        })
    }

    fn retarget(&mut self, stepper: T) -> Result<(), StartOutsideBound> {
        if !stepper.contains(self.start) {
            return Err(StartOutsideBound);
        }
        self.stepper = stepper;
        Ok(())
    }

    fn step(&mut self) -> [F; N] {
        let next = self.stepper.advance(self.state);
        if self.stepper.contains(next) {
            self.state = next;
        } else {
            self.state = self.start;
            self.resets = self.resets.saturating_add(1);
        }
        self.state
    }

    fn tick(&mut self) -> F {
        let state = self.step();
        self.stepper.output(state)
    }

    fn process(&mut self, out: &mut [F]) {
        for y in out {
            *y = self.tick();
        }
    }

    fn restart(&mut self) {
        self.state = self.start;
    }
}

/// Runs a [`ChaosMap`] one step a sample, from a start value.
///
/// A step that leaves the map's bounds puts the values back at the start and adds one to
/// [`resets`](Self::resets); the start is then what is returned.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::{Iterated, Logistic, LogisticRate};
///
/// let map = Logistic::new(LogisticRate::new(2.0).unwrap());
/// let mut orbit = Iterated::<f64, _, 1>::new(map, [0.5]).unwrap();
/// assert_eq!(orbit.tick(), 0.0); // 0.5 stays, and 2 * 0.5 - 1 = 0
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Iterated<F: Real, M, const K: usize> {
    runner: Runner<F, MapStep<M>, K>,
}

impl<F: Real, M: ChaosMap<F, K>, const K: usize> Iterated<F, M, K> {
    /// Creates an orbit of `map` at `start`, or `None` if `start` is out of its bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_chaos::{Iterated, Logistic, LogisticRate};
    ///
    /// let map = Logistic::new(LogisticRate::new(3.7).unwrap());
    /// assert!(Iterated::<f64, _, 1>::new(map, [0.3]).is_some());
    /// assert!(Iterated::<f64, _, 1>::new(map, [1.5]).is_none());
    /// ```
    #[must_use]
    pub fn new(map: M, start: [F; K]) -> Option<Self> {
        Runner::starting(MapStep { map }, start).map(|runner| Self { runner })
    }

    /// Changes the map from here on, keeping the current values, the start and the reset count.
    ///
    /// The same map changes nothing. Values that the new bounds leave out are put back at the start
    /// by the first step that ends outside them, and counted. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`StartOutsideBound`] if the new map's bounds leave out the start. The old map
    /// stays.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_chaos::{Iterated, Logistic, LogisticRate};
    ///
    /// let map = |r| Logistic::new(LogisticRate::new(r).unwrap());
    /// let mut orbit = Iterated::<f64, _, 1>::new(map(2.5), [0.3]).unwrap();
    /// orbit.tick();
    /// orbit.retarget(map(3.7)).unwrap();
    /// ```
    pub fn retarget(&mut self, map: M) -> Result<(), StartOutsideBound> {
        self.runner.retarget(MapStep { map })
    }

    /// Moves one step and returns the new values.
    pub fn step(&mut self) -> [F; K] {
        self.runner.step()
    }

    /// Moves one step and returns the sample, from -1 to 1.
    ///
    /// See [`Iterated`] for an example.
    pub fn tick(&mut self) -> F {
        self.runner.tick()
    }

    /// Fills `out` with the next samples, the same as that many [`tick`](Self::tick) calls.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_chaos::{Iterated, Logistic, LogisticRate};
    ///
    /// let map = Logistic::new(LogisticRate::new(2.0).unwrap());
    /// let mut orbit = Iterated::<f64, _, 1>::new(map, [0.5]).unwrap();
    /// let mut out = [1.0f64; 4];
    /// orbit.process(&mut out);
    /// assert_eq!(out, [0.0; 4]);
    /// ```
    pub fn process(&mut self, out: &mut [F]) {
        self.runner.process(out);
    }

    /// Returns the current values.
    #[must_use]
    pub fn state(&self) -> [F; K] {
        self.runner.state
    }

    /// Returns how many times the orbit left its bounds and was put back at the start, in total.
    #[must_use]
    pub fn resets(&self) -> u64 {
        self.runner.resets
    }

    /// Returns to the start values. The reset count stays.
    pub fn restart(&mut self) {
        self.runner.restart();
    }
}

/// Runs a [`Flow`] one [`rk4()`] step of a fixed [`StepSize`] a sample.
///
/// A step that leaves the flow's bounds puts the values back at the start and adds one to
/// [`resets`](Self::resets); the start is then what is returned.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::{Integrated, Rossler, StepSize};
///
/// let step = StepSize::new(0.05).unwrap();
/// let mut orbit = Integrated::<f32, _, 3>::new(Rossler::classical(), step, [1.0, 1.0, 1.0]).unwrap();
/// let mut block = [0.0f32; 256];
/// orbit.process(&mut block);
/// assert!(block.iter().all(|y| y.abs() <= 1.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Integrated<F: Real, S, const N: usize> {
    runner: Runner<F, Rk4Step<F, S>, N>,
}

impl<F: Real, S: Flow<F, N>, const N: usize> Integrated<F, S, N> {
    /// Creates an orbit of `system` at `start` with the step `h`, or `None` if `start` is out of
    /// its bounds.
    ///
    /// See [`Integrated`] for an example.
    #[must_use]
    pub fn new(system: S, h: StepSize, start: [F; N]) -> Option<Self> {
        let stepper = Rk4Step {
            system,
            step: F::from_unit(h),
        };
        Runner::starting(stepper, start).map(|runner| Self { runner })
    }

    /// Changes the flow and step from here on, keeping the current values, the start and the reset
    /// count.
    ///
    /// So a coefficient can be moved while it sounds. The same flow and step change nothing. Values
    /// that the new bounds leave out are put back at the start by the first step that ends outside
    /// them, and counted. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`StartOutsideBound`] if the new flow's bounds leave out the start; the old flow and
    /// step stay. Of the flows here only [`Lorenz`](crate::Lorenz)'s bounds depend on its
    /// coefficients. They contain the start `(1, 1, 1)` whenever `sigma + rho` is at least 1.5.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_chaos::{Integrated, Lorenz, StepSize};
    ///
    /// let step = StepSize::new(0.01).unwrap();
    /// let mut orbit = Integrated::<f64, _, 3>::new(Lorenz::classical(), step, [1.0, 1.0, 1.0]).unwrap();
    /// orbit.retarget(Lorenz::classical(), StepSize::new(0.02).unwrap()).unwrap();
    /// ```
    pub fn retarget(&mut self, system: S, h: StepSize) -> Result<(), StartOutsideBound> {
        self.runner.retarget(Rk4Step {
            system,
            step: F::from_unit(h),
        })
    }

    /// Moves one step and returns the new values.
    pub fn step(&mut self) -> [F; N] {
        self.runner.step()
    }

    /// Moves one step and returns the sample, from -1 to 1.
    ///
    /// See [`Flow`] for an example.
    pub fn tick(&mut self) -> F {
        self.runner.tick()
    }

    /// Fills `out` with the next samples, the same as that many [`tick`](Self::tick) calls.
    ///
    /// See [`Integrated`] for an example.
    pub fn process(&mut self, out: &mut [F]) {
        self.runner.process(out);
    }

    /// Returns the current values.
    #[must_use]
    pub fn state(&self) -> [F; N] {
        self.runner.state
    }

    /// Returns how many times the orbit left its bounds and was put back at the start, in total.
    #[must_use]
    pub fn resets(&self) -> u64 {
        self.runner.resets
    }

    /// Returns to the start values. The reset count stays.
    pub fn restart(&mut self) {
        self.runner.restart();
    }
}
