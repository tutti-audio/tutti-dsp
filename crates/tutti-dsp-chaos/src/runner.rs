use tutti_units::Real;

use crate::{StepSize, rk4};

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

/// `x / extent`, clamped to `[-1, 1]`.
pub(crate) fn scaled<F: Real>(x: F, extent: F) -> F {
    let y = x / extent;
    if y > F::ONE {
        F::ONE
    } else if y < -F::ONE {
        -F::ONE
    } else {
        y
    }
}

/// A [`ChaosMap`] iterated once a step from a start state.
///
/// A step that leaves the map's bound puts the state back at the start and adds one to
/// [`resets`](Self::resets); the returned state is then the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Iterated<F: Real, M, const K: usize> {
    map: M,
    start: [F; K],
    state: [F; K],
    resets: u64,
}

impl<F: Real, M: ChaosMap<F, K>, const K: usize> Iterated<F, M, K> {
    /// The map started at `start`, or `None` when `start` is outside the map's bound.
    #[must_use]
    pub fn new(map: M, start: [F; K]) -> Option<Self> {
        map.contains(start).then_some(Self {
            map,
            start,
            state: start,
            resets: 0,
        })
    }

    /// Advances one step and returns the new state.
    pub fn step(&mut self) -> [F; K] {
        let next = self.map.apply(self.state);
        if self.map.contains(next) {
            self.state = next;
        } else {
            self.state = self.start;
            self.resets = self.resets.saturating_add(1);
        }
        self.state
    }

    /// Advances one step and returns the output sample, within `[-1, 1]`.
    pub fn tick(&mut self) -> F {
        let state = self.step();
        self.map.output(state)
    }

    /// Fills `out` with the next `out.len()` samples of [`tick`](Self::tick).
    pub fn process(&mut self, out: &mut [F]) {
        for y in out {
            *y = self.tick();
        }
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> [F; K] {
        self.state
    }

    /// How many times the orbit left the bound and was put back at the start. Cumulative.
    #[must_use]
    pub fn resets(&self) -> u64 {
        self.resets
    }

    /// Puts the state back at the start. The count of resets keeps its value.
    pub fn reset(&mut self) {
        self.state = self.start;
    }
}

/// A [`Flow`] integrated one [`rk4()`] step of a fixed [`StepSize`] a sample.
///
/// A step that leaves the flow's bound puts the state back at the start and adds one to
/// [`resets`](Self::resets); the returned state is then the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Integrated<F: Real, S, const N: usize> {
    system: S,
    step: F,
    start: [F; N],
    state: [F; N],
    resets: u64,
}

impl<F: Real, S: Flow<F, N>, const N: usize> Integrated<F, S, N> {
    /// The flow started at `start` with the integration step `h`, or `None` when `start` is
    /// outside the flow's bound.
    #[must_use]
    pub fn new(system: S, h: StepSize, start: [F; N]) -> Option<Self> {
        system.contains(start).then_some(Self {
            system,
            step: F::from_unit(h),
            start,
            state: start,
            resets: 0,
        })
    }

    /// Advances one integration step and returns the new state.
    pub fn step(&mut self) -> [F; N] {
        let next = rk4(|x| self.system.derivative(x), self.state, self.step);
        if self.system.contains(next) {
            self.state = next;
        } else {
            self.state = self.start;
            self.resets = self.resets.saturating_add(1);
        }
        self.state
    }

    /// Advances one step and returns the output sample, within `[-1, 1]`.
    pub fn tick(&mut self) -> F {
        let state = self.step();
        self.system.output(state)
    }

    /// Fills `out` with the next `out.len()` samples of [`tick`](Self::tick).
    pub fn process(&mut self, out: &mut [F]) {
        for y in out {
            *y = self.tick();
        }
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> [F; N] {
        self.state
    }

    /// How many times the orbit left the bound and was put back at the start. Cumulative.
    #[must_use]
    pub fn resets(&self) -> u64 {
        self.resets
    }

    /// Puts the state back at the start. The count of resets keeps its value.
    pub fn reset(&mut self) {
        self.state = self.start;
    }
}
