//! Sound synthesis: a bank of sine partials, phase-modulation voices, a band-limited wavetable
//! oscillator, a granular engine, the multi-stage envelope and a metronome's click.
//!
//! - [`AdditiveBank`] is additive synthesis (Julius O. Smith, *Spectral Audio Signal Processing*,
//!   "Additive Synthesis"): [`Partial`]s, each a sine at a ratio of the played frequency and at an
//!   amplitude, in [`Partials`], which [`Partials::harmonics`] builds as the Fourier series of a
//!   [`HarmonicSeries`] waveform. Its spectrum holds exactly those partials, none above the Nyquist.
//! - [`ModalBank`] is modal synthesis (Julius O. Smith, *Physical Audio Signal Processing*, "Modal
//!   Expansion"): a struck body as [`Modes`], each a damped sinusoid at a frequency, a decay and a
//!   gain, rung by the input. [`Modes::circular_membrane`] and [`Modes::rectangular_membrane`] design
//!   the modes of a drum head: the circular one's frequencies are the zeros of the Bessel functions
//!   `J_m`.
//! - [`FmVoice`] is frequency (phase) modulation (Chowning 1973; SASP, "Frequency Modulation (FM) Synthesis"): an
//!   [`FmPatch`] of operators ([`OperatorSpec`]) wired by an [`Algorithm`], run at a multiple of the
//!   rate through the half-band oversampler of `tutti-dsp-fir`.
//! - [`FormantFilter`] is a vowel: five parallel resonant band-passes at the [`Formant`]s of
//!   [`Formants`], whose [`csound`](Formants::csound) table has five voices and five vowels.
//! - [`Vosim`] is the formant oscillator of Kaegi and Tempelaars: events of squared-sine pulses, a
//!   [`VosimControls`] formant, repeated at the fundamental each sample is given.
//! - [`Fof`] is the formant-wave-function oscillator of Rodet: a grain per period, a damped sinusoid
//!   under a raised-cosine onset ([`FofControls`]), the overlapping grains summed in a bounded set of
//!   slots.
//! - [`Granular`] is a cloud of windowed grains read from a [`GrainSource`], started at the onsets a
//!   [`GrainScheduler`] draws from its [`GrainSettings`].
//! - [`PointEnvelope`] is an envelope of points: per segment a time, a level and a shape (one of the caller's own too), with a
//!   sustain point and a repeat.
//! - [`Envelope`] is the delay, attack, hold, decay, sustain and release envelope: an
//!   [`EnvelopeDesign`] of [`EnvelopeStages`] and [`EnvelopeCurve`]s (a straight line, a dB line or a
//!   [`tutti_dsp_interpolation::Law`]), whose [`EnvelopeLeg`] of a stage is the closed form and the per-frame step a
//!   vector of voices reads. It runs from a per-frame gate and trigger with an offset signal for each
//!   stage control ([`EnvelopeSignals`]) and takes a new design while a stage moves without a jump.
//! - [`Click`] is a metronome's click: a short sine burst under a linear attack and release, in the
//!   tone of an accent or of a normal beat ([`ClickControls`]), started at any frame.
//!
//! [`WavetableOscillator`] plays single-cycle waveforms band-limited at every pitch from a
//! [`Wavetable`] of one level per octave, taken from levels band-limited already
//! ([`Wavetable::from_levels`]) or, with the `fft` feature, cut out of each waveform's spectrum.
//! A table runs backwards below 0 Hz ([`WavetableStep::signed`]), takes a phase offset for phase
//! modulation, and is read by the [`WavetableInterpolation`] a step names; a [`WavetablePhase`] is
//! an oscillator's phase where something else owns the table.
//! That feature makes the crate `std` because the FFT is; without it the crate is `no_std` and uses
//! `alloc`. It has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on `tutti-units`,
//! `tutti-buffers`, `tutti-dsp-oscillator`, `tutti-dsp-window`,
//! `tutti-dsp-interpolation`, `tutti-dsp-fir` (the oversampler), `tutti-dsp-noise`,
//! `tutti-dsp-section` and `thiserror`.
//!
//! # Voices
//!
//! Every synthesizer is built on the control side for one rate, where it allocates (so does a
//! `clone`), and nothing it holds grows afterwards: a polyphonic instrument builds one per voice,
//! or clones a built one. The phases run on across a `retarget`, so a change of frequency does not
//! click, and the additive bank and the FM voice own the ramps of their level (the FM voice's index and
//! feedback too), which take the `steps` frames they are built with.
//! A retrigger on a sounding voice does not reset its phases: the envelope attacks from its
//! current level ([`Envelope::retrigger`], or [`EnvelopeDesign::enter`] at the attack for a bank
//! that keeps the levels itself).
//!
//! # Features
//!
//! - `fft` (off by default): `Wavetable::new`, which builds a table from whole waveforms by a real FFT of each. The FFT needs `std`, so the feature makes the crate `std`. Playing a table needs neither.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the designs and controls of the synthesizers (the partials, the operator algorithm and patch, the modes, the envelope stages, the points and repeat of a point envelope, the formants, the click's tones and envelope and the grain, Vosim and FOF settings) with their range-checked values. It enables no `std`.
//!
//! # Examples
//!
//! A saw's first eight harmonics as additive partials, under an envelope that has reached its
//! sustain:
//!
//! ```
//! use tutti_dsp_synthesis::{
//!     AdditiveBank, AdditiveControls, Envelope, EnvelopeDesign, EnvelopeStages, HarmonicSeries,
//!     PartialCount, Partials,
//! };
//! use tutti_units::{Hz, Normalized, SampleRate, Samples, Seconds};
//!
//! let rate = SampleRate::HZ_48000;
//! let saw = Partials::harmonics(HarmonicSeries::Sawtooth, PartialCount::new(8).unwrap());
//! let mut bank = AdditiveBank::<f32>::new(saw, rate, Samples::new(480));
//! bank.retarget(&AdditiveControls { frequency: Hz::new(220.0), ..AdditiveControls::DEFAULT });
//!
//! let stages = EnvelopeStages::new(
//!     Seconds::new(0.01),
//!     Seconds::new(0.1),
//!     Normalized::new(0.5).unwrap(),
//!     Seconds::new(0.2),
//! );
//! let mut envelope = Envelope::new(EnvelopeDesign::new(&stages, rate));
//! envelope.start(EnvelopeDesign::new(&stages, rate));
//! envelope.advance(Samples::new(48_000));
//! assert_eq!(envelope.level().get(), 0.5);
//!
//! let mut block = [0.0f32; 64];
//! bank.process(&mut block);
//! ```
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
