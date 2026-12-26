//! Tells what note a voice or an instrument is playing.
//!
//! A musical note repeats its waveform many times a second. That rate, in hertz (Hz, times a
//! second), is its *fundamental frequency*, and it is what we hear as the pitch: the A above middle
//! C is 440 Hz.
//!
//! This crate measures it for one note at a time, a singer or a flute, not a chord.
//!
//! # Quick start
//!
//! Name the note of a 440 Hz tone. A *frame* here is one short stretch of audio, long enough to
//! hold two waves of the lowest note searched:
//!
//! ```
//! use tutti_dsp_pitch::tutti_units::SampleRate;
//! use tutti_dsp_pitch::{PitchReading, Yin, YinConfig};
//!
//! // 48,000 samples a second.
//! let rate = SampleRate::new(48_000.0).unwrap();
//! let mut yin = Yin::new(YinConfig::new(rate))?;
//!
//! let tone: Vec<f32> = (0..yin.frame_len().get())
//!     .map(|n| (std::f64::consts::TAU * 440.0 * n as f64 / 48_000.0).sin() as f32)
//!     .collect();
//! let hz = yin.process(&tone)?.frequency().unwrap().get();
//! assert!((hz - 440.0).abs() < 0.5);
//!
//! // Counted in semitones, with A4 as note 69, as MIDI does.
//! let note = (69.0 + 12.0 * (hz / 440.0).log2()).round();
//! assert_eq!(note, 69.0);
//!
//! // Silence has no pitch.
//! let silence = vec![0.0f32; yin.frame_len().get()];
//! assert_eq!(yin.process(&silence)?, PitchReading::Unvoiced);
//! # Ok::<(), tutti_dsp_pitch::YinError>(())
//! ```
//!
//! To get the note by name, with how far off it is, pass the frequency to `Note::nearest_to` of
//! [`tutti-music`](https://github.com/tutti-audio/tutti-units/tree/main/crates/tutti-music).
//!
//! A frame with a pitch is called *voiced*, and one without (silence, noise, a drum hit)
//! *unvoiced*.
//!
//! # Which one should you use?
//!
//! - [`Yin`] reads one frame at once, and can run while the sound plays.
//! - [`Pyin`] reads a whole recording and returns its *pitch track*, one reading a frame. It makes
//!   fewer mistakes, because each frame is judged with its neighbours.
//! - [`median_filter`] removes single wrong readings from a track.
//! - [`penalize_jumps`] lowers the certainty of readings that leap further than a melody does.
//!
//! You cut the frames yourself, as far apart as you like.
//!
//! A common mistake of any detector is an *octave error*: reading half or twice the frequency.
//!
//! # Background
//!
//! [`Yin`] is the detector of de Cheveigné and Kawahara (2002), *J. Acoust. Soc. Am.* 111(4), and
//! [`Pyin`] the tracker of Mauch and Dixon, *ICASSP* 2014.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the settings of the two detectors
//!   and their range-checked values.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate needs `std`, with or without features, because it computes through an FFT (fast
//! Fourier transform). It builds for `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod filter;
mod pyin;
mod reading;
mod yin;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

pub use filter::{median_filter, penalize_jumps};
pub use pyin::{
    MAX_FRAMES, PitchTransitionWidth, Pyin, PyinConfig, PyinError, SwitchProbability, ThresholdMean,
};
pub use reading::PitchReading;
pub use yin::{MAX_PERIOD, Yin, YinConfig, YinError, YinThreshold};

/// The errors of the analyses this crate builds on, re-exported.
pub use tutti_dsp_analysis;

/// The series and frame counts this crate reads and writes, re-exported.
pub use tutti_spectrum;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
