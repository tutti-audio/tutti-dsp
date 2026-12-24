//! Chaos generators: maps iterated once per sample and flows integrated with a fixed step.
//!
//! A *map* is a rule `x[n+1] = f(x[n])`, a [`ChaosMap`] value: [`Logistic`] (R. M. May's
//! quadratic map, `x' = r x (1 - x)`) and [`Henon`] (`x' = 1 - a x^2 + y`, `y' = b x`). A *flow* is
//! a differential equation `dx/dt = f(x)`, a [`Flow`] value: [`Lorenz`]
//! (`dx/dt = sigma (y - x)`, `dy/dt = x (rho - z) - y`, `dz/dt = x y - beta z`) and [`Rossler`]
//! (`dx/dt = -y - z`, `dy/dt = x + a y`, `dz/dt = b + z (x - c)`). The equations and the
//! classical parameters of each system are those of its original paper, as the type's own docs
//! cite (Lorenz 1963, Henon 1976, May 1976), except [`Rossler`], whose equations and values are
//! those of the Wikipedia article "Rossler attractor"; the closed forms the tests pin (fixed
//! points, the period-2 orbit, the Jacobian determinant, the divergence) follow from the
//! equations.
//!
//! [`Iterated`] runs a map one step a sample. [`Integrated`] runs a flow one step of the
//! classical fourth-order Runge-Kutta method ([`rk4()`], local error of order `h^5`, global of
//! order `h^4`) a sample, with the step `h` a [`StepSize`] in the flow's own time. Both are
//! read with `step` (the raw state), `tick` (the first coordinate scaled to `[-1, 1]`) or
//! `process` (a block of `tick`s). The same parameters and start give the same samples bit for
//! bit, however the stream is cut into blocks.
//!
//! A running orbit takes other parameters with `retarget`, which keeps its state, so they can be
//! moved while it sounds.
//!
//! A trajectory that leaves the system's bound (an orbit that escapes, a non-finite value, a
//! logistic orbit that lands on 0 or 1) is put back at its start state and the loss is counted in
//! [`resets`](Iterated::resets); no generator latches a NaN or an infinity.
//!
//! Parameters are range-checked ([`LogisticRate`], [`HenonA`], [`HenonB`], [`Coefficient`],
//! [`StepSize`]): each `new` returns `None` outside its range. Nothing allocates, locks or waits,
//! and every step takes the same work. The crate is `no_std` and depends on `tutti-units`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the range-checked parameters and of the maps and flows built from them. It enables no `std`.
//! - `param` (off by default): `LogisticRate`, `HenonA`, `HenonB`, `Coefficient` and `StepSize` are each a `tutti_param::ParamValue`, so each can be a `tutti_param::Param`. It enables no `std`.
//!
//! # Examples
//!
//! The logistic map at `r = 2.5` converges to its fixed point `1 - 1/r = 0.6`:
//!
//! ```
//! use tutti_dsp_chaos::{Iterated, Logistic, LogisticRate};
//!
//! let map = Logistic::new(LogisticRate::new(2.5).unwrap());
//! let mut orbit = Iterated::<f64, _, 1>::new(map, [0.3]).unwrap();
//! for _ in 0..200 {
//!     orbit.step();
//! }
//! assert!((orbit.state()[0] - 0.6).abs() < 1e-12);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod henon;
mod logistic;
mod lorenz;
mod params;
mod rk4;
mod rossler;
mod runner;

pub use henon::Henon;
pub use logistic::Logistic;
pub use lorenz::Lorenz;
pub use params::{Coefficient, HenonA, HenonB, LogisticRate, StepSize};
pub use rk4::rk4;
pub use rossler::Rossler;
pub use runner::{ChaosMap, Flow, Integrated, Iterated, StartOutsideBound};

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
