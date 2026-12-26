//! Masks over a magnitude spectrogram.
//!
//! - **Harmonic/percussive separation** (D. FitzGerald, "Harmonic/percussive separation using
//!   median filtering", DAFx-10, 2010): a stationary partial is a ridge along time and a click is
//!   a ridge along frequency, so a median filter along time keeps the harmonic part of a
//!   magnitude spectrogram and a median filter along frequency keeps the percussive part
//!   ([`median_along_time`], [`median_along_frequency`]). The two are turned into masks by a
//!   [`MaskRule`]: a binary mask (FitzGerald, Sec. 3, Eqs. 8 and 9), with the separation factor
//!   [`Margin`] of Driedger, Mueller and Disch, "Extending harmonic-percussive separation of audio
//!   signals", *ISMIR* 2014, Sec. 2, which leaves a residual between the two (Sec. 3.1); or a soft
//!   (Wiener) mask `H^p / (H^p + P^p)` of a [`Power`], whose two masks sum to 1. [`hpss_masks`]
//!   does the whole separation of a [`Grid`](tutti_spectrum::Grid) and [`mask_frame`] is the mask
//!   of one frame, which allocates nothing.
//! - **Spectral denoising**: a [`NoiseSource`], either a [`NoiseProfile`] (the average magnitude of
//!   each bin over frames of noise a caller captures with a [`NoiseAverager`]) or the tracker
//!   [`MinimumStatistics`] (Martin, 2001), which follows the noise, and a [`GainRule`] that gives
//!   each bin of a noisy frame a gain from its magnitude and the profile's. [`SpectralSubtraction`]
//!   (Boll, 1979) is the first rule, with an [`OverSubtraction`] factor and a [`SpectralFloor`];
//!   [`Wiener`] is the second, the gain `xi / (1 + xi)` of the a-priori SNR with its [`Smoothing`]
//!   (Ephraim and Malah, 1984); [`LogSpectralAmplitude`] is the third, the log-spectral amplitude
//!   estimator of Ephraim and Malah, 1985, over the same a-priori SNR.
//! - **Spectral cross-synthesis**: `EnvelopeTransfer` gives the bins of a carrier frame the gain
//!   that replaces the carrier's spectral envelope by a modulator's, both envelopes cepstrally
//!   smoothed by a `Lifter` (Smith, *Spectral Audio Signal Processing*, "Cross-Synthesis" and
//!   "Spectral Envelope by the Cepstral Windowing Method"), and `CrossSynthesizer` runs it on
//!   audio. It needs the `stft` feature, because the envelope runs a transform.
//!
//! The masks and rules are `no_std` and need only `alloc`, for the owned grids of the offline
//! functions. With the `stft` feature the crate is `std` and has two processors that run inside an
//! `Stft` of `tutti-dsp-stft`, `Hpss` (the separation, delayed by the median's lookahead) and
//! `Denoiser` (a gain rule against a profile).
//!
//! # Features
//!
//! - `stft` (off by default): `Hpss`, `Denoiser` and `CrossSynthesizer`, which run the masks, the
//!   gain rules and the cross-synthesis on audio inside an `Stft` of `tutti-dsp-stft`. It turns on
//!   the `fft` feature of `tutti-dsp-stft` and of `tutti-dsp-analysis`. The STFT needs `std`, so
//!   the feature makes the crate `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the mask and gain-rule settings,
//!   the noise profile, the search window, the range-checked values and, with `stft`, the `Part` an
//!   `Hpss` writes. It enables no `std` and no `stft`.
//! - `param` (off by default): `Margin`, `Power`, `OverSubtraction`, `SpectralFloor`, `Smoothing`,
//!   `KernelLength`, `MaskKind` and, with `stft`, `Lifter` are each a `tutti_param::ParamValue`, so
//!   each can be a `tutti_param::Param`. It enables no `std` and no `stft`.
//!
//! # Examples
//!
//! A ridge along time is harmonic, a ridge along frequency percussive:
//!
//! ```
//! use tutti_dsp_spectral_mask::{HpssConfig, hpss_masks};
//! use tutti_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};
//!
//! let (frames, bins) = (33, 33);
//! let mut magnitudes = Grid::<f64, Bin>::filled(0.0, FrameCount::new(frames), ColumnCount::new(bins));
//! for frame in 0..frames {
//!     *magnitudes.get_mut(FrameIndex::new(frame), ColumnIndex::new(8)).unwrap() = 1.0; // a partial
//! }
//! for bin in 0..bins {
//!     *magnitudes.get_mut(FrameIndex::new(16), ColumnIndex::new(bin)).unwrap() += 1.0; // a click
//! }
//! let masks = hpss_masks(magnitudes.as_view(), HpssConfig::default()).unwrap();
//! let cell = |frame, bin| (FrameIndex::new(frame), ColumnIndex::new(bin));
//! assert!(masks.harmonic[cell(4, 8)] > 0.99);
//! assert!(masks.percussive[cell(16, 20)] > 0.99);
//! ```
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
