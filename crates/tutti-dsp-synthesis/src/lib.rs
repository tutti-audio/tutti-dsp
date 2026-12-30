//! Make sounds from nothing: tones, envelopes that shape notes, drum heads, vowels and clicks.
//!
//! You ask for a frequency (the pitch, in hertz: cycles per second) and get back *samples*, the
//! numbers a sound card plays. The *sample rate* says how many of them make one second.
//!
//! # Quick start
//!
//! One second of A4, the 440 Hz note, at 48 000 samples a second:
//!
//! ```
//! use tutti_dsp_synthesis::tutti_units::{Amplitude, FrequencyRatio, SampleRate, Samples};
//! use tutti_dsp_synthesis::{AdditiveBank, Partial, Partials};
//!
//! // One sine wave. The bank plays at 440 Hz until you ask for something else.
//! let sine = Partial::new(FrequencyRatio::UNISON, Amplitude::UNITY);
//! let partials = Partials::try_from(&[sine][..]).unwrap();
//! let mut tone = AdditiveBank::<f32>::new(partials, SampleRate::HZ_48000, Samples::new(0));
//! let mut second = vec![0.0f32; 48_000];
//! tone.process(&mut second);
//!
//! // Each cycle goes down through zero once.
//! let cycles = second.windows(2).filter(|w| w[0] > 0.0 && w[1] <= 0.0).count();
//! assert_eq!(cycles, 440);
//! ```
//!
//! That tone starts and stops abruptly. An *envelope* is a volume curve over the life of a note,
//! and [`Envelope`] gives one value per sample to multiply with:
//!
//! ```
//! use tutti_dsp_synthesis::{Envelope, EnvelopeDesign, EnvelopeStages};
//! use tutti_units::{Normalized, SampleRate, Samples, Seconds};
//!
//! let rate = SampleRate::HZ_48000;
//! // Rise for 10 ms, fall for 100 ms to half volume, and after the key is let go fade in 200 ms.
//! let stages = EnvelopeStages::new(
//!     Seconds::new(0.01),
//!     Seconds::new(0.1),
//!     Normalized::new(0.5).unwrap(),
//!     Seconds::new(0.2),
//! );
//! let design = EnvelopeDesign::new(&stages, rate);
//! let mut envelope = Envelope::new(design);
//! envelope.start(design); // the key goes down
//!
//! let mut note = vec![1.0f32; 48_000]; // your tone goes here
//! for (i, sample) in note.iter_mut().enumerate() {
//!     if i == 24_000 {
//!         envelope.release(); // the key comes up at half a second
//!     }
//!     *sample *= envelope.level().get() as f32;
//!     envelope.advance(Samples::new(1));
//! }
//! assert_eq!((note[0], note[480], note[23_999], note[47_999]), (0.0, 1.0, 0.5, 0.0));
//! assert!(envelope.is_idle());
//! ```
//!
//! # Which should you use?
//!
//! To make a tone:
//!
//! - [`AdditiveBank`]: a sum of sine waves. You choose the loudness of each.
//! - [`WavetableOscillator`]: replays a stored waveform at any pitch.
//! - [`FmVoice`]: sine waves that bend each other, for bells, electric pianos and brass.
//! - [`Vosim`] and [`Fof`]: vowel-like tones, built from short bursts.
//! - [`Granular`]: a cloud of tiny pieces cut from a recording.
//!
//! To make a struck or filtered sound:
//!
//! - [`ModalBank`]: a struck object, such as a bar or a drum head. [`Modes`] describes it.
//! - [`FormantFilter`]: makes a buzz or a noise sound like a sung vowel.
//! - [`Click`]: a metronome.
//!
//! To shape a note or a setting over time:
//!
//! - [`Envelope`]: the usual delay, attack, hold, decay, sustain and release.
//! - [`PointEnvelope`]: any curve you draw as a list of points.
//!
//! For plain saw and square oscillators, noise and wobbles (low-frequency oscillators), see
//! `tutti-dsp-oscillator` and `tutti-dsp-noise`. Inside an audio graph, the source nodes of
//! `tutti-nodes-synthesis` wrap several of these types.
//!
//! # What the types share
//!
//! **One per voice.** A synthesizer plays one note at a time. For chords, make one per note.
//!
//! **Real-time use.** Constructors and `clone` allocate memory. Playing, and changing settings,
//! never do, so both are safe in an audio callback.
//!
//! **Changing settings.** `retarget` hands a playing voice new settings. The waveform carries on
//! from where it is, so a new pitch does not click.
//!
//! **Playing a note again.** Retriggering an [`Envelope`] starts its attack from the current
//! volume. A bank of voices that keeps its own levels uses [`EnvelopeDesign::enter`] for that.
//!
//! # Crate features
//!
//! - `fft` (off by default): adds `Wavetable::new`, which builds a table from whole waveforms
//!   with an FFT (fast Fourier transform). It makes the crate use `std`. Playing a table needs
//!   neither.
//! - `serde` (off by default): `Serialize` and `Deserialize` for the settings of the synthesizers
//!   and their range-checked values. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! Without `fft` the crate is `no_std` (with `alloc`). It has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(any(test, feature = "fft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod additive;
mod click;
mod driven;
mod envelope;
mod fm;
mod fof;
mod formant;
mod granular;
mod modal;
mod point_envelope;
mod rotor;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod vosim;
mod wavetable;

pub use additive::{
    AdditiveBank, AdditiveControls, HarmonicSeries, MAX_PARTIALS, Partial, PartialCount, Partials,
};
pub use click::{Click, ClickControls, ClickKind, ClickTone};
pub use envelope::{
    Envelope, EnvelopeCurve, EnvelopeDesign, EnvelopeLeg, EnvelopePace, EnvelopeSignals,
    EnvelopeStage, EnvelopeStages, EnvelopeStep,
};
pub use fm::{
    Algorithm, AlgorithmError, FmControls, FmPatch, FmProcessError, FmSignals, FmVoice,
    MAX_OPERATORS, Operator, OperatorCount, OperatorFrequency, OperatorSpec, Route,
};
pub use fof::{Fof, FofControls};
pub use formant::{FORMANTS, Formant, FormantControls, FormantFilter, Formants, Voice, Vowel};
pub use granular::{GrainScheduler, GrainSettings, GrainSource, GrainStart, Granular, MaxGrains};
pub use modal::{MAX_MODES, ModalBank, ModalControls, ModalSignals, Mode, ModeCount, Modes};
pub use point_envelope::{
    EnvelopePoint, EnvelopePoints, PointEnvelope, PointError, PointRepeat, PointStage, SegmentShape,
};
pub use vosim::{PulseCount, Vosim, VosimControls};
pub use wavetable::{
    TableSize, Wavetable, WavetableError, WavetableInterpolation, WavetableOscillator,
    WavetablePhase, WavetableStep,
};

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The oversampling settings and errors this crate takes and returns, re-exported.
pub use tutti_dsp_fir;

/// [`Modulation`](tutti_dsp_interpolation::Modulation) and the laws of this crate's envelopes,
/// re-exported.
pub use tutti_dsp_interpolation;

/// The window shapes a grain takes, re-exported.
pub use tutti_dsp_window;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
