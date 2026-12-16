//! Spectrum analysis windows, as in Julius O. Smith, *Spectral Audio Signal Processing*, chapter 4,
//! "Spectrum Analysis Windows".
//!
//! A [`Window`] is a function of a position `t` in `[0, 1)`: [`at`](Window::at) is its weight and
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
//!   [`BLACKMAN_HARRIS_SQUARED`](CosineWindow::BLACKMAN_HARRIS_SQUARED) are one formula at
//!   different coefficients. They are the periodic forms, divided by the size and not by the size
//!   minus one, so a table of them tiles.
//! - [`KaiserWindow`] is the Kaiser window, symmetric, of a shape [`KaiserBeta`] that
//!   [`kaiser_beta`] gives from a stopband attenuation.
//!
//! A window is built once on the control side, where the tables allocate, and read on the audio
//! thread through [`at`](Window::at) (a loop fixed by the window, no allocation). The crate holds no
//! state, so there is nothing for a denormal to accumulate in. It is `no_std` and uses `alloc` for
//! the tables of [`coefficients`](Window::coefficients) and of the default methods that sample the
//! window.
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
mod kaiser;
mod window;

pub use cosine::CosineWindow;
pub use kaiser::{KaiserBeta, KaiserWindow, kaiser_beta};
pub use window::Window;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
