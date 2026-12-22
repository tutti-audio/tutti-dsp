//! Spectrum analysis windows, as in Julius O. Smith, *Spectral Audio Signal Processing*, chapter 4,
//! "Spectrum Analysis Windows".
//!
//! A [`Window`] is a function of a position `t` in `[0, 1)`: [`value_at`](Window::value_at) is its weight and
//! [`coefficients`](Window::coefficients) samples it. Two facts a transform needs derive from it:
//! the [`coherent_gain`](Window::coherent_gain), the mean of the window, and the
//! [`cola_overlap`](Window::cola_overlap), the overlap at which the squared windows add to a
//! constant (the constant-overlap-add, COLA, condition for a window applied twice, once to analyse
//! and once to synthesise).
//!
//! - [`CosineWindow`] is the generalized cosine family `w(t) = sum_k (-1)^k a_k cos(2 pi k t)`:
//!   [`RECTANGULAR`](CosineWindow::RECTANGULAR), [`HANN`](CosineWindow::HANN),
//!   [`HAMMING`](CosineWindow::HAMMING), [`BLACKMAN`](CosineWindow::BLACKMAN),
//!   [`BLACKMAN_HARRIS`](CosineWindow::BLACKMAN_HARRIS) and
//!   [`BLACKMAN_HARRIS_SQUARED`](CosineWindow::BLACKMAN_HARRIS_SQUARED),
//!   [`NUTTALL`](CosineWindow::NUTTALL) and [`FLAT_TOP`](CosineWindow::FLAT_TOP) are one formula at
//!   different coefficients. They are the periodic forms, divided by the size and not by the size
//!   minus one, so a table of them tiles.
//! - [`KaiserWindow`] is the Kaiser window, symmetric, of a shape [`KaiserBeta`] that
//!   [`kaiser_beta`] gives from a stopband attenuation.
//! - [`TukeyWindow`] is the cosine-tapered window: flat between two half cosines, a rectangle at a
//!   taper fraction of 0 and the Hann window at 1.
//! - [`GaussianWindow`] is the Gaussian bell of a width [`GaussianSigma`], truncated at the ends.
//! - [`Dpss`] is a set of Slepian (discrete prolate spheroidal) tapers, the tapers of the multitaper
//!   spectrum estimate. It is not a [`Window`]: a taper is a vector of `N` samples with a
//!   concentration, and exists nowhere between them.
//!
//! A window is built once on the control side, where the tables allocate, and read on the audio
//! thread through [`value_at`](Window::value_at) (a loop fixed by the window, no allocation). The crate holds no
//! state, so there is nothing for a denormal to accumulate in. It is `no_std` and uses `alloc` for
//! the tables of [`coefficients`](Window::coefficients) and of the default methods that sample the
//! window.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the Gaussian, Tukey and Kaiser windows and their range-checked values. It enables no `std`.
//!
//! # Examples
//!
//! ```
//! use tutti_dsp_window::{CosineWindow, Window};
//!
//! let hann = CosineWindow::HANN.coefficients(8);
//! assert!(hann[0].abs() < 1e-15, "a periodic Hann starts at zero");
//! assert!((hann[4] - 1.0).abs() < 1e-15, "and peaks at the middle");
//! assert_eq!(CosineWindow::HANN.cola_overlap(), 4);
//! ```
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

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
