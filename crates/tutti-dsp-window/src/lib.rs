//! Spectrum analysis windows, as in Julius O. Smith, *Spectral Audio Signal Processing*, chapter 4,
//! "Spectrum Analysis Windows".
//!
//! A [`Window`] is a function of a position `t` in `[0, 1)`: [`at`](Window::at) is its weight,
//! [`coefficients`](Window::coefficients) samples it, and two facts a transform needs are derived
//! from it: the [`coherent_gain`](Window::coherent_gain) (the DC gain of the window) and the
//! [`cola_overlap`](Window::cola_overlap) (the overlap at which the squared windows add to a
//! constant, the constant-overlap-add condition of overlap-add synthesis).
//!
//! [`CosineWindow`] is the generalized cosine family `w(t) = sum_k (-1)^k a_k cos(2 pi k t)`: the
//! constants [`RECTANGULAR`](CosineWindow::RECTANGULAR), [`HANN`](CosineWindow::HANN),
//! [`HAMMING`](CosineWindow::HAMMING), [`BLACKMAN`](CosineWindow::BLACKMAN) and
//! [`BLACKMAN_HARRIS`](CosineWindow::BLACKMAN_HARRIS) are one formula at different coefficients.
//! [`KaiserWindow`] is the Kaiser window, with [`kaiser_beta`] giving its shape from a stopband
//! attenuation.
//!
//! The windows are the periodic forms (divided by the size, not the size minus one): only the
//! periodic Hann satisfies the overlap-add condition.
//!
//! The crate is `no_std` and needs only `alloc`, for [`Window::coefficients`].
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

mod window;

pub use window::{CosineWindow, KaiserWindow, Window, kaiser_beta};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
