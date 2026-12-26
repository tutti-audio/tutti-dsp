//! Make unruly sounds and wobbles from chaos: rules that never quite repeat.
//!
//! *Chaos* here means a simple rule whose results look random but are not: the same start always
//! gives the same run, yet a tiny change of start soon gives another. Use it as a strange noise, or
//! slowed down, to move a setting. The output is *samples*, numbers from -1 to 1.
//!
//! # Quick start
//!
//! One second, at 48 000 samples a second, of the Lorenz system, the famous "butterfly":
//!
//! ```
//! use tutti_dsp_chaos::{Integrated, Lorenz, StepSize};
//!
//! let step = StepSize::new(0.01).unwrap(); // larger is faster, so higher
//! let mut lorenz = Integrated::<f64, _, 3>::new(Lorenz::classical(), step, [1.0, 1.0, 1.0]).unwrap();
//! let mut second = vec![0.0f64; 48_000];
//! lorenz.process(&mut second);
//!
//! // It swings to both sides and never leaves -1 to 1.
//! assert!(second.iter().any(|&y| y > 0.5) && second.iter().any(|&y| y < -0.5));
//! assert!(second.iter().all(|y| y.abs() <= 1.0));
//! assert_eq!(lorenz.resets(), 0);
//! ```
//!
//! # Which should you use?
//!
//! There are two kinds. A *map* is a rule that gives the next value from this one, one step per
//! sample: rough and noisy. A *flow* describes how values change over time and moves in small
//! steps: smooth and wandering.
//!
//! - [`Logistic`]: a map with one number. A good start.
//! - [`Henon`]: a map with two numbers.
//! - [`Lorenz`]: a flow that circles two points and jumps between them.
//! - [`Rossler`]: a flow that circles one point, with sudden leaps.
//!
//! Run a map with [`Iterated`] and a flow with [`Integrated`]. Write your own with [`ChaosMap`] or
//! [`Flow`].
//!
//! For plain noise use `tutti-dsp-noise`. Inside an audio graph, `tutti-nodes-oscillator` has chaos
//! sources.
//!
//! # Reading a run
//!
//! `step` returns the raw values, `tick` one sample from -1 to 1 and `process` fills a block. The
//! same settings and start give the same samples bit for bit, however the stream is cut into
//! blocks.
//!
//! `retarget` changes the settings of a running orbit (the run of values) and keeps where it is.
//!
//! # Escapes
//!
//! Some settings or too large a step send a run off to infinity, or make it die. Such a run is put
//! back at its start and counted in [`resets`](Iterated::resets). No NaN or infinity stays in it.
//!
//! Parameters have their own types, whose `new` returns `None` outside the allowed range. Nothing
//! allocates, locks or waits, and every step costs the same, so it is safe in an audio callback.
//!
//! # Sources
//!
//! The equations and usual parameters are those of each system's original paper, cited on its type:
//! Lorenz 1963, Henon 1976 and May 1976. [`Rossler`]'s come from the Wikipedia article "Rossler
//! attractor".
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the parameters and of the maps and
//!   flows. It does not turn on `std`.
//! - `param` (off by default): each parameter type can be a `tutti_param::Param`, a value another
//!   thread may change. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, has no `unsafe` code and builds for `wasm32-unknown-unknown`.
//!
//! # Examples
//!
//! The logistic map at `r = 2.5` comes to rest on the value `1 - 1/r = 0.6`:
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

/// [`Param`](tutti_param::Param) and the traits that let it hold this crate's settings,
/// re-exported.
#[cfg(feature = "param")]
pub use tutti_param;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
