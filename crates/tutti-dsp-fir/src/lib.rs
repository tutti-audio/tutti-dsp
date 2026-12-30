//! Finite impulse response (FIR) filters: cut frequencies, change the sample rate, and apply the
//! sound of a room or cabinet, without bending the shape of a wave.
//!
//! An FIR filter makes each output sample as a weighted sum of the latest input samples. The
//! weights are its *taps*. This crate designs taps from frequencies in hertz and runs them on
//! audio.
//!
//! # Examples
//!
//! Halve the sample rate, from 48 kHz to 24 kHz. A 24 kHz signal cannot carry anything above 12
//! kHz, so remove that first and then keep every second sample. Here an 18 kHz tone goes and a 1
//! kHz tone stays:
//!
//! ```
//! use core::f64::consts::TAU;
//! use tutti_dsp_fir::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_fir::tutti_units::{Hz, SampleRate};
//! use tutti_dsp_fir::{FirDesign, FirFilter, FirResponse};
//!
//! // A low-pass that passes up to 10 kHz and removes everything from 12 kHz.
//! let design = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(11_000.0) }, Hz::new(2_000.0));
//! let fir = design.design(SampleRate::HZ_48000).unwrap();
//! let mut filter = FirFilter::<f64>::new(ChannelCount::MONO, &fir);
//!
//! let tone = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
//! let input: Vec<f64> = (0..960).map(|n| tone(1_000.0, n) + tone(18_000.0, n)).collect();
//! let mut output = vec![0.0; 960];
//! let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
//! filter.process(&mut block).unwrap();
//!
//! let halved: Vec<f64> = output.iter().copied().step_by(2).collect();
//!
//! // The filter delays the sound by half its length. Past its start, the 1 kHz tone is all there is.
//! let delay = fir.delay().get();
//! for n in fir.len().get()..960 {
//!     assert!((output[n] - tone(1_000.0, n - delay)).abs() < 0.005);
//! }
//! assert_eq!(halved.len(), 480);
//! ```
//!
//! To go up and back down around a distortion, [`Oversampling`] does this in stages.
//!
//! # FIR or recursive?
//!
//! A *recursive* (IIR) filter also feeds its output back in. The `tutti-dsp-recursive-design` and
//! `tutti-dsp-section` crates make those.
//!
//! Choose an FIR filter when:
//!
//! - the wave must keep its shape (*linear phase*: every frequency is delayed alike);
//! - you resample, or add the filtered sound to the unfiltered one;
//! - you have a measured response, such as a room's, to apply.
//!
//! Choose a recursive filter when cost or delay matters most, above all for low cutoffs. An FIR
//! filter needs about 175 taps at 48 kHz for a 1 kHz wide transition. For a 40 Hz one it needs
//! about 4,400, and delays the sound by 45 ms.
//!
//! # Which type should you use?
//!
//! To design taps:
//!
//! - [`FirDesign`]: a low-pass, high-pass, band-pass, band-stop or half-band filter.
//! - [`RemezDesign`]: the smallest ripple for a given length, over bands you choose.
//! - `LinearPhaseDesign` (feature `fft`): taps that follow an equalizer's curve.
//!
//! To run them:
//!
//! - [`FirFilter`]: a short filter, sample by sample.
//! - `Convolver` and `MatrixConvolver` (feature `fft`): long responses, such as reverbs.
//! - [`Oversampling`]: 2, 4 or 8 times the sample rate and back.
//!
//! And with `fft`, `Fir::to_minimum_phase` makes a filter that answers sooner, and `min_blep_step`
//! makes the step that oscillators use to avoid aliasing.
//!
//! In an audio graph, `tutti-nodes-convolution` wraps the convolvers as ready nodes.
//!
//! # Background
//!
//! Julius O. Smith, *Spectral Audio Signal Processing* ("FIR Digital Filter Design", "Upsampling
//! and Downsampling", "Polyphase Decomposition") and *Introduction to Digital Filters* ("Linear
//! Phase Filters").
//!
//! # Crate features
//!
//! - `fft` (off by default): `LinearPhaseDesign`, `Fir::to_minimum_phase`, `min_blep_step`,
//!   `Convolver` and `MatrixConvolver`. The FFT needs `std`, so this makes the crate `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` for the designs' settings, the
//!   range-checked values and the designed taps. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! Without `fft` the crate is `no_std` and needs `alloc`. It has no `unsafe` code.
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
/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

#[cfg(feature = "fft")]
pub use tutti_spectrum::FftFloat;

/// The complex numbers this crate's frequency responses are given in, re-exported.
pub use num_complex;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The frequency response and latency trait this crate's filters implement, re-exported.
pub use tutti_dsp_lti;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
