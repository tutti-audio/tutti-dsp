//! Window functions, which fade the edges of a block of samples before you analyse or filter it.
//!
//! A spectrum (which frequencies a signal holds, and how strong each is) is measured on one block
//! of samples at a time. Cutting a block out of a signal leaves a jump at each end, which smears
//! each tone over its neighbours. A *window* is a set of weights that fades the ends to hide the
//! jump.
//!
//! # Examples
//!
//! How loud is a tone? Here a 1050 Hz tone of amplitude 1 falls between two points of the spectrum,
//! 100 Hz apart. The flat-top window reads it correctly; the Hann window reads it 1.4 dB low:
//!
//! ```
//! use core::f64::consts::TAU;
//! use tutti_dsp_window::{CosineWindow, Window};
//!
//! /// The amplitude the 1000 Hz point of the spectrum of `block` shows.
//! fn level_at_1000_hz(block: &[f64], window: CosineWindow) -> f64 {
//!     let weights = window.coefficients(block.len());
//!     let (mut re, mut im) = (0.0, 0.0);
//!     for (n, (x, w)) in block.iter().zip(&weights).enumerate() {
//!         let angle = TAU * 1_000.0 * n as f64 / 48_000.0;
//!         re += x * w * angle.cos();
//!         im += x * w * angle.sin();
//!     }
//!     // A window also scales what it weighs, by its mean: its "coherent gain".
//!     2.0 * f64::hypot(re, im) / (block.len() as f64 * window.coherent_gain())
//! }
//!
//! // 480 samples at 48 kHz.
//! let tone: Vec<f64> = (0..480).map(|n| (TAU * 1_050.0 * n as f64 / 48_000.0).sin()).collect();
//!
//! assert!((level_at_1000_hz(&tone, CosineWindow::FLAT_TOP) - 1.0).abs() < 0.002);
//! assert!((level_at_1000_hz(&tone, CosineWindow::HANN) - 0.85).abs() < 0.01);
//! ```
//!
//! # Which window?
//!
//! Every window trades how narrow a tone looks for how little it leaks into far frequencies.
//!
//! - For general analysis, use [`CosineWindow::HANN`].
//! - To read the level of a tone, use [`CosineWindow::FLAT_TOP`].
//! - To find a quiet tone beside a loud one, use [`CosineWindow::BLACKMAN_HARRIS`] or
//!   [`CosineWindow::NUTTALL`].
//! - To choose the leakage in decibels, as filter design does, use [`KaiserWindow`] with
//!   [`kaiser_beta`].
//! - To fade only the ends and keep the middle whole, use [`TukeyWindow`].
//! - For a bell shape, use [`GaussianWindow`].
//! - To average several spectra of one block (a *multitaper* estimate), use [`Dpss`].
//!
//! [`Window`] is the trait the windows share; [`Dpss`] is not one.
//!
//! # Real-time use
//!
//! Build tables while setting up, because [`coefficients`](Window::coefficients) allocates. In an
//! audio callback, [`value_at`](Window::value_at) computes one weight without allocating.
//!
//! # Background
//!
//! Julius O. Smith, *Spectral Audio Signal Processing*, chapter 4, "Spectrum Analysis Windows".
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the named [`CosineWindow`]s,
//!   [`GaussianWindow`], [`TukeyWindow`], [`KaiserWindow`] and their range-checked values. It does
//!   not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` with `alloc`, and has no `unsafe` code.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod cosine;
mod dpss;
mod gaussian;
mod kaiser;
mod tukey;
mod window;

pub use cosine::CosineWindow;
pub use dpss::{Dpss, DpssError, TimeHalfBandwidth};
pub use gaussian::{GaussianSigma, GaussianWindow};
pub use kaiser::{KaiserBeta, KaiserWindow, kaiser_beta};
pub use tukey::TukeyWindow;
pub use window::Window;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
