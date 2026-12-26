//! Measures things about a sound: how loud it is, how bright, where the notes start, where the
//! beats are.
//!
//! You give these functions audio samples, or the *spectrum* of a short frame of audio (how strong
//! each frequency is). They give back numbers you can show or act on. To follow a sound over time,
//! cut it into frames and call them on each.
//!
//! # Quick start
//!
//! How loud is it? The *peak* is the largest sample, and the *RMS* level (root mean square) is a
//! kind of average that follows how strong a sound is over time. A sine that swings to 0.5:
//!
//! ```
//! use tutti_dsp_analysis::rms;
//!
//! // 480 Hz at 48,000 samples a second: one wave every 100 samples.
//! let tone: Vec<f32> = (0..4_800)
//!     .map(|n| 0.5 * (std::f64::consts::TAU * n as f64 / 100.0).sin() as f32)
//!     .collect();
//! let peak = tone.iter().fold(0.0f32, |p, s| p.max(s.abs()));
//! assert!((peak - 0.5).abs() < 1e-6);
//! // The RMS level of a sine is its peak over the square root of 2.
//! assert!((rms(&tone).get() - 0.5 / 2f64.sqrt()).abs() < 1e-6);
//! ```
//!
//! How fast is it? First make a *novelty curve*, one number per frame that jumps where a note or a
//! hit starts (an *onset*). Here the curve is written by hand, with a hit every half second:
//!
//! ```
//! use tutti_dsp_analysis::{TempoConfig, estimate_tempo};
//! use tutti_spectrum::Series;
//! use tutti_units::SampleRate;
//!
//! // 50 frames a second, and a hit every 25 frames.
//! let mut novelty = [0.0f64; 400];
//! for at in (0..400).step_by(25) {
//!     novelty[at] = 1.0;
//! }
//! let frame_rate = SampleRate::new(50.0).unwrap();
//! let estimate = estimate_tempo(Series::new(&novelty), frame_rate, &TempoConfig::new())?;
//! assert!((estimate.tempo.get() - 120.0).abs() < 0.5);
//! # Ok::<(), tutti_dsp_analysis::TempoError>(())
//! ```
//!
//! # What do you want to know?
//!
//! **How loud.** [`rms`] gives the level of a block. Loudness as people hear it is measured in
//! *LUFS*, defined by ITU-R BS.1770 and used by EBU R 128; for that use `LoudnessMeter` of
//! `tutti-dsp-dynamics`.
//!
//! **Where the sound is.** [`stereo_reading`] compares left and right. [`silence_regions`] finds
//! the stretches that are not silent. [`Waveform`] makes the outline you draw on screen.
//!
//! **How it sounds.** [`spectral_centroid`] says how bright it is, and [`spectral_flatness`] how
//! much like noise. [`Mfcc`] sums up its colour in a few numbers, through a [`MelFilterbank`].
//! [`Lpc`] finds its resonances.
//!
//! **Where notes start.** [`spectral_flux`] makes a novelty curve, and [`pick_onsets`] picks its
//! peaks.
//!
//! **Tempo and beats.** [`estimate_tempo`] reads the tempo from the curve, and
//! [`track_beat_frames`] places the beats.
//!
//! **Which notes.** [`Cqt`] is a spectrum with the same number of bins in every octave, as a piano
//! has keys.
//!
//! **Building blocks.** [`parabolic_peak`] places a peak between samples. [`median`] and
//! [`local_maxima`] work on curves. [`log_band_edges`] and its neighbours split the frequency axis
//! into bands. [`Dct2`] and [`viterbi()`] are the transform and the path search behind other things
//! here.
//!
//! With the `fft` feature, three more:
#![cfg_attr(
    feature = "fft",
    doc = "`align` ([`align()`]) finds how late one recording is against another, [`Correlator`] is the correlation behind it, and [`Cepstrum`] finds echoes."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = "`align` finds how late one recording is against another, `Correlator` is the correlation behind it, and `Cepstrum` finds echoes."
)]
//!
//! # Spectra
//!
//! A spectrum is a [`Spectrum`](tutti_spectrum::Spectrum) of `tutti-spectrum`. Its *bins* run from
//! 0 Hz to half the sample rate (the *Nyquist* frequency), each `sample_rate / frame_length` wide.
//! This crate does not compute it; an FFT does, for instance `tutti-dsp-stft`.
//!
//! Where two spectra must have the same width and do not, you get a
//! [`GridError`](tutti_spectrum::GridError).
//!
//! # Real-time use
//!
//! Measuring one frame or block does not allocate. Functions that return a list, and types that
//! build a table, do.
//!
//! # Crate features
//!
//! - `fft` (off by default): `align`, `Correlator` and `Cepstrum`. The FFT needs `std`, so this
//!   feature makes the crate use it.
//! - `serde` (off by default): `Serialize` and `Deserialize` for the configs of tempo, silence,
//!   mel, constant-Q and alignment, the mel scale and norm, the range-checked orders and sizes, and
//!   [`Waveform`]. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! Without `fft` the crate is `no_std` and needs `alloc`. It builds for `wasm32-unknown-unknown`.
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

/// The window shapes this crate's analyses take, re-exported.
pub use tutti_dsp_window;

/// The spectra, series and frame counts this crate reads and writes, re-exported.
pub use tutti_spectrum;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
