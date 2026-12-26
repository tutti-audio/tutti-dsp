//! Audio analysis: features of a spectrum, an onset curve, a block and a peak.
//!
//! - **Spectral shape** of one magnitude frame ([`Spectrum`](tutti_spectrum::Spectrum)):
//!   [`spectral_centroid`], [`spectral_bandwidth`], [`spectral_flatness`], [`spectral_crest`],
//!   [`spectral_slope`] and [`spectral_rolloff`] (Peeters, 2004, "A large set of audio features for
//!   sound description"). Each is a pure function of one magnitude spectrum (`DC..=Nyquist`, one
//!   value per bin), so it runs over a row of a magnitude STFT or any magnitudes a caller already
//!   holds. A silent spectrum has no shape: every feature reads zero, rather than a division by
//!   nothing.
//! - **Onset novelty**: [`spectral_flux`], [`spectral_distance`] and [`high_frequency_content`]
//!   compare a frame with the one before (Bello et al., 2005; the high-frequency content after P. Masri's 1996 Bristol thesis, as Bello et al. give it); [`spectral_energy`] is
//!   a time-domain frame's L2 norm.
//! - **Onsets and tempo** from a novelty curve: [`pick_onsets`] keeps the peaks above
//!   `mean + k * sigma`, [`suppress_close_onsets`] keeps the stronger of a close pair,
//!   [`onset_lag`] is where a flux peak's instant lies in its frame, and [`estimate_tempo`] reads
//!   the tempo from the autocorrelation of the curve under a log-Gaussian prior.
//! - **Block readings**: [`stereo_reading`] is the correlation, balance and mid and side levels of
//!   a stereo block, [`StereoSums`] the mean products it is read from, which a meter smooths, and [`silence_regions`] the stretches of a signal above a threshold.
//! - **Waveforms for drawing**: a [`Waveform`] is the lowest and highest sample and the level of
//!   each block of a channel, made at once or in pieces ([`WaveformBuilder`]), and made coarser to zoom out.
//! - **Peaks and order statistics**: [`parabolic_peak`] refines a spectral peak by parabolic
//!   interpolation (after Julius O. Smith, *Spectral Audio Signal Processing*, "Sinusoidal Peak
//!   Interpolation"); [`median`] and
//!   [`local_maxima`] work on a curve.
//! - **Mel features**: [`MelFilterbank`] (a [`MelConfig`] of a [`MelScale`] and a [`MelNorm`]) turns
//!   a magnitude spectrum into band energies, [`Dct2`] is the orthonormal DCT-II and [`Mfcc`] is
//!   the filterbank, a logarithm and the DCT (Davis and Mermelstein, 1980).
//! - **Sequences over frames**: [`viterbi()`] decodes the best state path
//!   under a [`Transition`] ([`StickyTransition`], [`BandedTransition`]); [`track_beat_frames`]
//!   places beats on a novelty curve, a [`Series`](tutti_spectrum::Series) with one value per
//!   frame, by dynamic programming (Ellis, 2007).
//! - **Correlation** (the `fft` feature):
#![cfg_attr(
    feature = "fft",
    doc = "  [`Correlator`] is the circular cross-correlation of two signals through the FFT, and [`align()`] finds a take's delay against a reference by GCC-PHAT (Knapp and Carter, 1976)."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = "  `Correlator` is the circular cross-correlation of two signals through the FFT, and `align` finds a take's delay against a reference by GCC-PHAT (Knapp and Carter, 1976)."
)]
//!   A [`LagView`] reads a circular result as signed lags.
//! - **Cepstrum** (the `fft` feature):
#![cfg_attr(
    feature = "fft",
    doc = "  [`Cepstrum`] is the real and the complex cepstrum of a signal, the inverse transform of"
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = "  `Cepstrum` is the real and the complex cepstrum of a signal, the inverse transform of"
)]
//!   its log spectrum (Oppenheim and Schafer).
//! - **Linear prediction**: [`Lpc`] fits the all-pole model of a frame by the autocorrelation method
//!   and the Levinson-Durbin recursion, with its reflection coefficients and prediction error, and
//!   writes the spectral envelope (Makhoul, 1975).
//! - **Constant-Q**: [`Cqt`] (a [`CqtConfig`] and a window) turns the spectrum of a frame into
//!   coefficients on a logarithmic frequency axis, by the sparse kernel of Brown and Puckette
//!   (1992).
//! - **Levels and bands**: [`rms`] is a block's root-mean-square level; [`log_band_edges`] and
//!   [`octave_band_edges`] are the edges of bands on a logarithmic frequency axis, and
//!   [`bark_band_edges`] and [`erb_band_edges`] on the Bark and ERB-rate axes (with [`bark`],
//!   [`erb`] and [`erb_rate`], the conversions of Zwicker and Terhardt and of Glasberg and Moore).
//!
//! A shape mismatch between two spectra is a [`GridError`](tutti_spectrum::GridError), never a
//! comparison of the shorter part.
//!
//! The crate is `no_std` and needs only `alloc`, for the band edges, the filterbank's tables and the
//! decoders' paths. The `fft` feature adds the correlator and makes the crate `std`, because the FFT
//! is.
//!
//! # Features
//!
//! - `fft` (off by default): the cross-correlator (`Correlator`) and the cepstrum (`Cepstrum`). The real FFT needs `std`, so the feature makes the crate `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the settings: the configs of the tempo, silence, mel, constant-Q and alignment analyses, the mel scale and norm, and the range-checked orders and sizes; and of a `Waveform`, which an app keeps beside its file. It enables no `std`.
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
#![cfg_attr(not(any(test, feature = "fft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(feature = "fft")]
mod align;
mod auditory;
mod bands;
mod beat;
#[cfg(feature = "fft")]
mod cepstrum;
#[cfg(feature = "fft")]
mod correlator;
mod cqt;
mod dct;
mod finite;
mod lag;
mod level;
mod lpc;
mod mel;
mod mfcc;
mod novelty;
mod onset;
mod peak;
mod sequence;
mod silence;
mod spectral;
mod stereo;
mod tempo;
mod viterbi;
mod waveform;

#[cfg(feature = "fft")]
pub use align::{AlignConfig, AlignError, AlignInput, Alignment, align};
pub use auditory::{
    BARK_MAX_HZ, bark, bark_band_edges, bark_to_hz, erb, erb_band_edges, erb_rate, erb_rate_to_hz,
};
pub use bands::{BandEdgesError, MAX_BANDS, log_band_edges, octave_band_edges};
pub use beat::{BeatError, track_beat_frames};
#[cfg(feature = "fft")]
pub use cepstrum::{Cepstrum, CepstrumError, CepstrumSize};
#[cfg(feature = "fft")]
pub use correlator::{Correlator, CorrelatorError};
pub use cqt::{Cqt, CqtConfig, CqtError};
pub use dct::{Dct2, Dct2Error};
pub use lag::{LagPeak, LagView, LagViewError};
pub use level::rms;
pub use lpc::{Lpc, LpcError, LpcOrder};
pub use mel::{MelConfig, MelError, MelFilterbank, MelNorm, MelScale};
pub use mfcc::Mfcc;
pub use novelty::{high_frequency_content, spectral_distance, spectral_energy, spectral_flux};
pub use onset::{Onset, OnsetError, Sigmas, onset_lag, pick_onsets, suppress_close_onsets};
pub use peak::{ParabolicPeak, parabolic_peak};
pub use sequence::{local_maxima, median};
pub use silence::{Region, SilenceConfig, SilenceError, silence_regions};
pub use spectral::{
    spectral_bandwidth, spectral_centroid, spectral_crest, spectral_flatness, spectral_rolloff,
    spectral_slope,
};
pub use stereo::{StereoError, StereoReading, StereoSums, stereo_reading};
pub use tempo::{
    PriorSpread, TempoCandidate, TempoConfig, TempoError, TempoEstimate, estimate_tempo,
};
#[cfg(feature = "fft")]
pub use tutti_spectrum::FftFloat;
pub use viterbi::{
    BandedTransition, BandedTransitionError, MAX_BACK_POINTERS, StickyTransition, Transition,
    ViterbiError, viterbi,
};
pub use waveform::{Waveform, WaveformBlock, WaveformBuilder};

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
