//! Audio analysis: features of a spectrum, an onset curve, a block and a peak.
//!
//! - **Spectral shape** of one magnitude frame ([`Spectrum`](tutti_spectrum::Spectrum)):
//!   [`spectral_centroid`], [`spectral_bandwidth`], [`spectral_flatness`], [`spectral_crest`],
//!   [`spectral_slope`] and [`spectral_rolloff`] (Peeters, 2004, "A large set of audio features for
//!   sound description"). A silent spectrum has no shape: every feature reads zero.
//! - **Onset novelty**: [`spectral_flux`], [`spectral_distance`] and [`high_frequency_content`]
//!   compare a frame with the one before (Bello et al., 2005; Masri, 1996); [`spectral_energy`] is
//!   a time-domain frame's L2 norm.
//! - **Peaks and order statistics**: [`parabolic_peak`] refines a spectral peak by parabolic
//!   interpolation (Julius O. Smith, *Spectral Audio Signal Processing*); [`median`] and
//!   [`local_maxima`] work on a curve.
//! - **Levels and bands**: [`rms`] is a block's root-mean-square level; [`log_band_edges`] and
//!   [`octave_band_edges`] are the edges of bands on a logarithmic frequency axis.
//!
//! A shape mismatch between two spectra is a [`GridError`](tutti_spectrum::GridError), never a
//! comparison of the shorter part.
//!
//! The crate is `no_std` and needs only `alloc`, for the band edges.
//!
//! # Examples
//!
//! The centroid of a spectrum with all its energy in bin 10, at 100 Hz a bin:
//!
//! ```
//! use tutti_dsp_analysis::spectral_centroid;
//! use tutti_spectrum::Spectrum;
//! use tutti_units::Hz;
//!
//! let mut magnitudes = [0.0f32; 64];
//! magnitudes[10] = 2.0;
//! assert_eq!(spectral_centroid(Spectrum::new(&magnitudes), Hz::new(100.0)), Hz::new(1000.0));
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod bands;
mod level;
mod novelty;
mod peak;
mod sequence;
mod spectral;

pub use bands::{log_band_edges, octave_band_edges};
pub use level::rms;
pub use novelty::{high_frequency_content, spectral_distance, spectral_energy, spectral_flux};
pub use peak::{ParabolicPeak, parabolic_peak};
pub use sequence::{local_maxima, median};
pub use spectral::{
    spectral_bandwidth, spectral_centroid, spectral_crest, spectral_flatness, spectral_rolloff,
    spectral_slope,
};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
