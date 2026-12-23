use tutti_units::Real;

use crate::{StepSize, rk4};

/// A [`retarget`](Integrated::retarget) refused: the new system's bound does not contain the
/// orbit's start, so an orbit that escaped could not be put back inside it. Nothing changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StartOutsideBound;

impl core::fmt::Display for StartOutsideBound {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("the orbit's start is outside the new system's bound")
    }
}

impl core::error::Error for StartOutsideBound {}

/// A map `x[n+1] = f(x[n])` over `K` coordinates, run by [`Iterated`].
pub trait ChaosMap<F: Real, const K: usize> {
    /// The next state.
    fn apply(&self, x: [F; K]) -> [F; K];

    /// Whether `x` is inside the map's bound. A non-finite state is never inside.
    fn contains(&self, x: [F; K]) -> bool;

    /// The sample a state stands for, within `[-1, 1]`.
    fn output(&self, x: [F; K]) -> F;
}

/// A flow `dx/dt = f(x)` over `N` coordinates, run by [`Integrated`].
pub trait Flow<F: Real, const N: usize> {
    /// The derivative `f(x)`.
    fn derivative(&self, x: [F; N]) -> [F; N];

    /// Whether `x` is inside the flow's bound. A non-finite state is never inside.
    fn contains(&self, x: [F; N]) -> bool;

    /// The sample a state stands for, within `[-1, 1]`.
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

/// A [`ChaosMap`] iterated once a step from a start state.
///
/// A step that leaves the map's bound puts the state back at the start and adds one to
/// [`resets`](Self::resets); the returned state is then the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Iterated<F: Real, M, const K: usize> {
    runner: Runner<F, MapStep<M>, K>,
}

impl<F: Real, M: ChaosMap<F, K>, const K: usize> Iterated<F, M, K> {
    /// The map started at `start`, or `None` when `start` is outside the map's bound.
    #[must_use]
    pub fn new(map: M, start: [F; K]) -> Option<Self> {
        Runner::starting(MapStep { map }, start).map(|runner| Self { runner })
    }

    /// Runs `map` from here on, from the state the orbit is in: the start and the reset count
    /// stay, and a map that is the one in force changes nothing. A state the new bound leaves out
    /// is put back at the start by the first step that ends outside it, and counted. Allocates
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`StartOutsideBound`] when the new map's bound does not contain the start; the old map
    /// stays.
    pub fn retarget(&mut self, map: M) -> Result<(), StartOutsideBound> {
        self.runner.retarget(MapStep { map })
    }

    /// Advances one step and returns the new state.
    pub fn step(&mut self) -> [F; K] {
        self.runner.step()
    }

    /// Advances one step and returns the output sample, within `[-1, 1]`.
    pub fn tick(&mut self) -> F {
        self.runner.tick()
    }

    /// Fills `out` with the next `out.len()` samples of [`tick`](Self::tick).
    pub fn process(&mut self, out: &mut [F]) {
        self.runner.process(out);
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> [F; K] {
        self.runner.state
    }

    /// How many times the orbit left the bound and was put back at the start. Cumulative.
    #[must_use]
    pub fn resets(&self) -> u64 {
        self.runner.resets
    }

    /// Puts the state back at the start. The count of resets keeps its value.
    pub fn restart(&mut self) {
        self.runner.restart();
    }
}

/// A [`Flow`] integrated one [`rk4()`] step of a fixed [`StepSize`] a sample.
///
/// A step that leaves the flow's bound puts the state back at the start and adds one to
/// [`resets`](Self::resets); the returned state is then the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Integrated<F: Real, S, const N: usize> {
    runner: Runner<F, Rk4Step<F, S>, N>,
}

impl<F: Real, S: Flow<F, N>, const N: usize> Integrated<F, S, N> {
    /// The flow started at `start` with the integration step `h`, or `None` when `start` is
    /// outside the flow's bound.
    #[must_use]
    pub fn new(system: S, h: StepSize, start: [F; N]) -> Option<Self> {
        let stepper = Rk4Step {
            system,
            step: F::from_unit(h),
        };
        Runner::starting(stepper, start).map(|runner| Self { runner })
    }

    /// Runs `system` with the step `h` from here on, from the state the orbit is in: the start and
    /// the reset count stay, and the system and step in force change nothing. So a coefficient can
    /// be moved while the flow sounds, and the orbit goes on from where it is. A state the new bound
    /// leaves out is put back at the start by the first step that ends outside it, and counted.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`StartOutsideBound`] when the new system's bound does not contain the start; the old system
    /// and step stay. Of the flows here only [`Lorenz`](crate::Lorenz)'s bound depends on its
    /// coefficients, and it holds the start `(1, 1, 1)` whenever `sigma + rho` is at least 1.5.
    pub fn retarget(&mut self, system: S, h: StepSize) -> Result<(), StartOutsideBound> {
        self.runner.retarget(Rk4Step {
            system,
            step: F::from_unit(h),
        })
    }

    /// Advances one integration step and returns the new state.
    pub fn step(&mut self) -> [F; N] {
        self.runner.step()
    }

    /// Advances one step and returns the output sample, within `[-1, 1]`.
    pub fn tick(&mut self) -> F {
        self.runner.tick()
    }

    /// Fills `out` with the next `out.len()` samples of [`tick`](Self::tick).
    pub fn process(&mut self, out: &mut [F]) {
        self.runner.process(out);
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> [F; N] {
        self.runner.state
    }

    /// How many times the orbit left the bound and was put back at the start. Cumulative.
    #[must_use]
    pub fn resets(&self) -> u64 {
        self.runner.resets
    }

    /// Puts the state back at the start. The count of resets keeps its value.
    pub fn restart(&mut self) {
        self.runner.restart();
    }
}
