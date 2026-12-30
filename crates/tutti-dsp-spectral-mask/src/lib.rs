//! Change a sound frequency by frequency: remove noise, or split tones from drum hits.
//!
//! # What is a mask?
//!
//! Audio is processed in short overlapping pieces. Take a 1.5 kHz sine sampled at 48 kHz.
//!
//! - A **frame** is a run of samples measured together, here 1024 of them.
//! - The **hop** is how much later the next frame starts, here 256 samples.
//! - A **bin** is one of the frequencies a frame is measured at. Bin `k` is at `k * 48000 / 1024`
//!   Hz, so the sine is on bin 32.
//! - A **mask** is one gain from 0 to 1 per bin, multiplied into a frame. 1 keeps a bin and 0
//!   removes it.
//!
//! This crate works out good masks. It reads only bin sizes, so it needs no FFT of its own. With
//! the `stft` feature it also runs them on audio.
//!
//! # Quick start
//!
//! A whine is recorded on its own, then removed from under a tone:
//!
#![cfg_attr(feature = "stft", doc = "```")]
#![cfg_attr(not(feature = "stft"), doc = "```ignore")]
//! use std::f64::consts::TAU;
//! use tutti_dsp_spectral_mask::tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_spectral_mask::tutti_dsp_stft::{
//!     ColaGeometry, HopSize, StftGeometry, WindowLength, analyze,
//! };
//! use tutti_dsp_spectral_mask::tutti_units::{SampleRate, Samples};
//! use tutti_dsp_spectral_mask::{
//!     Denoiser, NoiseAverager, OverSubtraction, SpectralFloor, SpectralSubtraction,
//! };
//!
//! let geometry = StftGeometry::new(
//!     SampleRate::new(48_000.0).unwrap(),
//!     WindowLength::new(Samples::new(1_024)).unwrap(),
//!     HopSize::new(Samples::new(256)).unwrap(),
//! );
//! let wave = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
//!
//! // The noise profile: the average size of each bin of the whine alone.
//! let whine: Vec<f64> = (0..4_096).map(|n| wave(6_000.0, n)).collect();
//! let mut averager = NoiseAverager::new(geometry.bins());
//! for frame in analyze(geometry, &whine).as_view().rows() {
//!     averager.add_spectrum(frame)?;
//! }
//!
//! let rule = SpectralSubtraction::new(
//!     OverSubtraction::new(1.0).unwrap(),
//!     SpectralFloor::new(0.0).unwrap(),
//! );
//! let mut denoiser = Denoiser::new(
//!     ChannelCount::MONO,
//!     ColaGeometry::try_from(geometry)?,
//!     rule,
//!     averager.to_profile(),
//! )?;
//! let noisy: Vec<f64> = (0..4_096).map(|n| wave(1_500.0, n) + wave(6_000.0, n)).collect();
//! let mut clean = vec![0.0; 4_096];
//! denoiser.process(Planes::mono(&noisy), PlanesMut::mono(&mut clean))?;
//!
//! // Past the start, only the tone is left, one window late.
//! for n in 2_048..4_096 {
//!     assert!((clean[n] - wave(1_500.0, n - 1_024)).abs() < 1e-9);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What can you do?
//!
//! | You want to | Masks and rules | On audio (`stft`) |
//! |---|---|---|
//! | remove noise | [`SpectralSubtraction`], [`Wiener`], [`LogSpectralAmplitude`] | [`Denoiser`] |
//! | split tones from drum hits | [`hpss_masks`], [`mask_frame`] | [`Hpss`] |
//! | give one sound another's colour | [`EnvelopeTransfer`] (`stft`) | [`CrossSynthesizer`] |
//!
//! Audio graph nodes built on this crate are in `tutti-nodes-spectral`.
//!
//! # How does noise removal work?
//!
//! Two parts. A [`NoiseSource`] says how loud the noise is in each bin. It is either a
//! [`NoiseProfile`] you measured with a [`NoiseAverager`], or [`MinimumStatistics`], which follows
//! the noise while the sound plays. A [`GainRule`] turns that into a gain per bin.
//!
//! Where one bin holds a tone far above the noise, the gain is near 1. Where a bin holds noise
//! only, it is near 0:
//!
//! ```
//! use tutti_dsp_spectral_mask::{GainRule, OverSubtraction, SpectralFloor, SpectralSubtraction};
//! use tutti_spectrum::{Spectrum, SpectrumMut};
//!
//! // Hiss of size 1 in every bin, and the sine on bin 32 at size 101.
//! let noise = [1.0f64; 513];
//! let mut noisy = noise;
//! noisy[32] = 101.0;
//! let mut rule = SpectralSubtraction::new(
//!     OverSubtraction::new(1.0).unwrap(),
//!     SpectralFloor::new(0.0).unwrap(),
//! );
//! let mut mask = [0.0f64; 513];
//! rule.gains(Spectrum::new(&noisy), Spectrum::new(&noise), SpectrumMut::new(&mut mask))?;
//! assert_eq!(mask[33], 0.0);
//! assert!((mask[32] - 100.0 / 101.0).abs() < 1e-12);
//! # Ok::<(), tutti_dsp_spectral_mask::MaskError>(())
//! ```
//!
//! # How does separation work?
//!
//! A long note is a line along time in a spectrogram, and a drum hit a line along frequency. A
//! median along time keeps the first, and a median along frequency keeps the second. [`MaskRule`]
//! turns the two into masks. [`hpss_masks`] does this for a whole recording.
//!
//! # What happens to bad input?
//!
//! A negative or non-finite bin size is a [`MaskError`], and nothing is written. A processor on
//! audio passes a bad frame on and forgets its memory, so nothing sticks.
//!
//! # Background
//!
//! - Spectral subtraction: Boll, IEEE Trans. ASSP 27(2), 1979.
//! - Wiener and log-spectral amplitude gains: Ephraim and Malah, 1984 and 1985.
//! - Noise tracking: Martin, IEEE Trans. Speech and Audio Processing 9(5), 2001.
//! - Separation: FitzGerald, DAFx-10, 2010, and Driedger, Mueller and Disch, ISMIR 2014.
//! - Cross-synthesis: Julius O. Smith, *Spectral Audio Signal Processing*, "Cross-Synthesis".
//!
//! # Features
//!
//! - `stft` (off by default): [`Hpss`], [`Denoiser`] and [`CrossSynthesizer`], which run on audio,
//!   and [`EnvelopeTransfer`]. It turns on the `fft` feature of `tutti-dsp-stft` and
//!   `tutti-dsp-analysis`. The FFT needs `std`, so the feature makes the crate `std`. Without it the
//!   crate is `no_std` with `alloc`.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the mask and gain-rule settings, the
//!   noise profile, the search window, the range-checked values and, with `stft`, [`Part`]. It does
//!   not need `std`.
//! - `param` (off by default): `Margin`, `Power`, `OverSubtraction`, `SpectralFloor`, `Smoothing`,
//!   `KernelLength`, `MaskKind` and, with `stft`, `Lifter` become `tutti_param::ParamValue`s, so
//!   another thread can set each through a `Param`. It does not need `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
#![cfg_attr(feature = "stft", doc = "[`Denoiser`]: Denoiser")]
#![cfg_attr(not(feature = "stft"), doc = "[`Denoiser`]: #features")]
#![cfg_attr(feature = "stft", doc = "[`Hpss`]: Hpss")]
#![cfg_attr(not(feature = "stft"), doc = "[`Hpss`]: #features")]
#![cfg_attr(feature = "stft", doc = "[`CrossSynthesizer`]: CrossSynthesizer")]
#![cfg_attr(not(feature = "stft"), doc = "[`CrossSynthesizer`]: #features")]
#![cfg_attr(feature = "stft", doc = "[`EnvelopeTransfer`]: EnvelopeTransfer")]
#![cfg_attr(not(feature = "stft"), doc = "[`EnvelopeTransfer`]: #features")]
#![cfg_attr(feature = "stft", doc = "[`Part`]: Part")]
#![cfg_attr(not(feature = "stft"), doc = "[`Part`]: #features")]
#![forbid(unsafe_code)]
#![cfg_attr(not(any(test, feature = "stft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(feature = "stft")]
mod cross_synthesis;
mod denoise;
mod hpss;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;

#[cfg(feature = "stft")]
pub use cross_synthesis::{CrossSynthesisError, CrossSynthesizer, EnvelopeTransfer, Lifter};
#[cfg(feature = "stft")]
pub use denoise::Denoiser;
pub use denoise::{
    GainRule, LogSpectralAmplitude, MinimumStatistics, NoiseAverager, NoiseProfile, NoiseSource,
    OverSubtraction, SearchWindow, SearchWindowError, Smoothing, SpectralFloor,
    SpectralSubtraction, Wiener,
};
#[cfg(feature = "stft")]
pub use hpss::{Hpss, Part};
pub use hpss::{
    HpssConfig, KernelLength, Margin, MaskError, MaskKind, MaskRule, Masks, Power, hpss_masks,
    mask_frame, median_along_frequency, median_along_time,
};

/// The channel counts and sample views this crate takes, re-exported.
#[cfg(feature = "stft")]
pub use tutti_buffers;

/// The window and hop settings this crate takes, re-exported.
#[cfg(feature = "stft")]
pub use tutti_dsp_stft;

/// [`Param`](tutti_param::Param) and the traits that let it hold this crate's settings,
/// re-exported.
#[cfg(feature = "param")]
pub use tutti_param;

/// The spectra and grids this crate reads and writes, re-exported.
pub use tutti_spectrum;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
#[cfg(feature = "stft")]
pub use tutti_dsp_processor;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
