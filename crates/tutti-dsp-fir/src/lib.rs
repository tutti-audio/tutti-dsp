//! Finite impulse response filters, as in Julius O. Smith's *Spectral Audio Signal Processing*
//! ("FIR Digital Filter Design", "Upsampling and Downsampling", "Polyphase Decomposition") and
//! *Introduction to Digital Filters* ("Linear Phase Filters").
//!
//! - [`FirDesign`] designs a low-pass, high-pass, band-pass, band-stop or half-band filter by the
//!   window method with a Kaiser window, from the width of its transition bands and the attenuation
//!   of its stopband ([`FirResponse`]). The result is a [`Fir`]: odd-length symmetric taps, so the
//!   phase is exactly linear, which is also an [`Lti`](tutti_dsp_lti::Lti) system. A design that
//!   cannot exist is a [`FirError`].
//! - [`RemezDesign`] designs the filter of a given odd length whose weighted error over any bands
//!   is smallest (Parks and McClellan's equiripple design), as an [`Equiripple`]: the [`Fir`] and
//!   the ripple reached in each band.
//! - [`FirFilter`] runs a [`Fir`] over the channels of a block in direct form, with no latency of
//!   its own beyond the filter's group delay and no allocation after [`FirFilter::new`].
//! - [`Oversampling`] describes a cascade of half-band stages that takes a block up by 2, 4 or 8 and
//!   back; [`Oversampling::plan`] designs it at a rate into an [`OversamplingPlan`] (its latency is
//!   exact) and [`OversamplingPlan::oversampler`] makes the [`Oversampler`] that runs it, allocating
//!   nothing after that. [`Passband`] is the upper limit of the band it keeps flat.
//!
//! With the `fft` feature, which makes the crate `std` because the FFT is:
//!
//! - `LinearPhaseDesign` designs the taps from the magnitude of any set of
//!   [`Lti`](tutti_dsp_lti::Lti) bands, an equalizer's sections among them.
//! - `Fir::to_minimum_phase` converts a filter to a `MinimumPhaseFir`, the minimum-phase one of the
//!   same magnitude response (the cepstral fold, through `tutti_dsp_analysis::Cepstrum`), whose
//!   energy is at the front of the taps and whose latency is 0.
//! - `min_blep_step` designs the minimum-phase band-limited step (minBLEP): the integral of a
//!   minimum-phase windowed sinc, which an oscillator adds at each jump of its wave.
//! - `Convolver` is the fast convolution of a signal with a long impulse response (SASP,
//!   "Convolving with Long Signals"): uniformly partitioned overlap-add, with the transformed
//!   response shared between channels in its `PartitionedResponse`. `zero_latency` splits the first
//!   partition off as a direct filter, so the output has no delay. The convolver borrows the
//!   response for each call, and `fade_to` crossfades it to another.
//! - `MatrixConvolver` is a matrix of convolutions of that convolver, `inputs` channels in and
//!   `outputs` out with an impulse response per path (Julius O. Smith, *Introduction to Digital
//!   Filters*, "Matrix Filter Representations"): a true stereo response, or the spherical-harmonic
//!   responses that decode ambisonics to the ears.
//!
//! Without the feature the crate is `no_std` and uses `alloc` for the taps and the states.
//!
//! # Features
//!
//! - `fft` (off by default): the linear-phase design from a target magnitude, the minimum-phase conversion, the minBLEP step design (`min_blep_step`), the partitioned FFT convolver (`Convolver`) and the `MatrixConvolver`. It turns on the `fft` feature of `tutti-dsp-analysis`. The real FFT needs `std`, so the feature makes the crate `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the designs (the window-method, linear-phase, Remez and oversampling settings), the range-checked values and the designed taps. It enables no `std`.
//!
//! # Examples
//!
//! A low-pass at 4 kHz with a 1 kHz transition and 60 dB of stopband, at 48 kHz, whose gain at DC
//! is 1:
//!
//! ```
//! use tutti_dsp_fir::{FirDesign, FirResponse, Stopband};
//! use tutti_units::{Db, Hz, SampleRate};
//!
//! let fir = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(4_000.0) }, Hz::new(1_000.0))
//!     .with_attenuation(Stopband::new(Db::new(60.0)).unwrap())
//!     .design(SampleRate::HZ_48000)
//!     .unwrap();
//! let dc: f64 = fir.taps().iter().sum();
//! assert!((dc - 1.0).abs() < 1e-12);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(any(test, feature = "fft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(feature = "fft")]
mod convolver;
mod design;
mod direct;
mod error;
mod fir;
mod fir_filter;
#[cfg(feature = "fft")]
mod linear_phase;
#[cfg(feature = "fft")]
mod mass;
#[cfg(feature = "fft")]
mod matrix_convolver;
#[cfg(feature = "fft")]
mod min_blep;
#[cfg(feature = "fft")]
mod minimum_phase;
mod oversampling;
mod remez;
mod stopband;
#[cfg(feature = "fft")]
mod swap;
#[cfg(test)]
mod testing;

#[cfg(feature = "fft")]
pub use convolver::{Convolver, MAX_PARTITION, PartitionedResponse, PartitionedResponseError};
pub use design::{FirDesign, FirResponse};
pub use error::FirError;
pub use fir::Fir;
pub use fir_filter::FirFilter;
#[cfg(feature = "fft")]
pub use linear_phase::{LinearPhaseDesign, MAX_GRID};
#[cfg(feature = "fft")]
pub use matrix_convolver::{MatrixConvolver, MatrixResponse, MatrixResponseError};
#[cfg(feature = "fft")]
pub use min_blep::{
    MIN_BLEP_ATTENUATION, MIN_BLEP_CROSSINGS, MIN_BLEP_OVERSAMPLING, min_blep_step,
};
#[cfg(feature = "fft")]
pub use minimum_phase::MinimumPhaseFir;
pub use oversampling::{
    BlockLengthMismatch, BlockTooLong, Oversampler, OversamplerError, Oversampling,
    OversamplingFactor, OversamplingPlan, Passband,
};
pub use remez::{Equiripple, MAX_ITERATIONS, RemezBand, RemezDesign, RemezLength, RemezWeight};
pub use stopband::Stopband;
#[cfg(feature = "fft")]
pub use swap::{ConvolveError, ConvolverShape, ResponseRefused, Responses};
#[cfg(feature = "fft")]
pub use tutti_spectrum::FftFloat;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
