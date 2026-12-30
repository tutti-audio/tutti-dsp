//! Puts a room around a sound: reverbs, early echoes and tools to widen a signal.
//!
//! *Reverb* is the wash of echoes a room adds to a sound. Its *reverberation time* (or T60) is how
//! long that wash takes to fall by 60 dB (decibels), a thousandth of its first strength.
//!
//! Every reverb here gives only the *wet* signal, its echoes. You keep the *dry* signal, the
//! original, and add the two in the proportion you like.
//!
//! # Quick start
//!
//! One click in mono goes through [`Freeverb`], then is added back to the echoes in stereo:
//!
//! ```
//! use tutti_dsp_reverb::Freeverb;
//! use tutti_dsp_reverb::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_reverb::tutti_units::SampleRate;
//!
//! let mut room = Freeverb::<f32>::new(SampleRate::HZ_44100);
//! let mut dry = [0.0f32; 4_410]; // a tenth of a second
//! dry[0] = 1.0;
//!
//! // Two output channels of 4,410 frames, the left one first.
//! let mut wet = [0.0f32; 2 * 4_410];
//! let mut block = Block::new(
//!     Planes::mono(&dry),
//!     PlanesMut::new(&mut wet, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! room.process(&mut block).unwrap();
//! // Nothing comes back before the sound has crossed the room once, 1,116 frames.
//! assert!(wet[..1_116].iter().all(|&y| y == 0.0));
//!
//! // Add the original on top, on both channels.
//! for channel in wet.chunks_mut(4_410) {
//!     for (out, &x) in channel.iter_mut().zip(&dry) {
//!         *out += x;
//!     }
//! }
//! assert_eq!(wet[0], 1.0);
//! ```
//!
//! A *frame* is one time step of audio, one sample for each channel. At 44,100 frames a second,
//! 1,116 frames are about 25 ms.
//!
//! # Which reverb should you use?
//!
//! - [`Freeverb`]: a general-purpose room with two settings, room size and damping. Start here.
//! - [`FdnReverb`]: rooms and halls where you choose the reverberation time, in seconds, for low,
//!   middle and high frequencies.
//! - [`PlateReverb`]: the dense, smooth sound of a studio plate, a sheet of metal that rings.
//! - [`SpringReverb`]: the chirping spring tank of a guitar amplifier.
//! - `Shimmer` (feature `fft`): a tail that climbs in pitch.
//!
//! To build or shape a room yourself:
//!
//! - [`EarlyReflections`]: the first few distinct echoes, from a list of delays and levels.
//!   [`ShoeboxRoom`] works that list out for a rectangular room.
//! - [`Decorrelator`]: makes a mono sound spread across two or more speakers.
//! - [`NestedAllPass`]: a *diffuser*, which smears echoes without changing the tone.
//! - [`Network`]: a description of a reverb that tells how long it rings without running it.
//!
//! # Pre-delay and width
//!
//! A *pre-delay* is a short gap before the reverb starts, which keeps the dry sound clear. None of
//! the reverbs has one: delay the input first, for example with an [`EarlyReflections`] of one tap,
//! or a [`Delay`](tutti_dsp_delay_line::Delay). Stereo width and wet level are yours to apply too.
//!
//! In an audio graph, `tutti-nodes-reverb` wraps these reverbs as nodes with those controls.
//!
//! # What the reverbs share
//!
//! **Changing settings.** `retarget` sets a new value, which is reached over about 20 ms so that
//! nothing clicks. `jump_to_target` skips the glide. The output does not depend on how you split
//! the stream into blocks.
//!
//! **Refused settings.** `retarget` returns an error, and changes nothing, for a value that can
//! never be valid, such as NaN or a decay of zero. A value outside the range is moved to the
//! nearest allowed one. `retarget_clamped` takes anything.
//!
//! **Tails.** The *tail* is how long a reverb keeps sounding after its input stops, until it is a
//! `floor` below the input's peak. The usual floor is
//! [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), 60 dB. `tail` may be longer than the true ring-out,
//! never shorter; a loop that loses nothing is [`Tail::Unbounded`](tutti_units::Tail::Unbounded).
//!
//! **Skipping silence.** `is_at_rest` says that silence in now gives silence out. Then `advance`
//! moves the settings on without processing.
//!
//! **Bad input.** A NaN or an infinity in the input comes out in the block that has it. The reverb
//! then clears its echoes, so the next block starts from silence. [`EarlyReflections`] and
//! [`Decorrelator`] have no feedback, so it just leaves after their longest delay.
//!
//! **Real time.** Only constructors, cloning and `network` allocate. Turn on *flush-to-zero* while
//! rendering, so that fading echoes do not become slow "subnormal" numbers.
//!
//! # Background
//!
//! The crate follows Julius O. Smith, *Physical Audio Signal Processing* (cited as *PASP*), at
//! <https://ccrma.stanford.edu/~jos/pasp/>. It is built on the delay lines of
//! `tutti-dsp-delay-line`.
//!
//! # Crate features
//!
//! - `fft` (off by default): `Shimmer`, an [`FdnReverb`] with a pitch shifter in its feedback. It
//!   makes the crate need `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` for the feedback matrices, the
//!   reverbs' layouts and controls, the shoebox room, taps, all-passes and the range-checked
//!   values.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` without `fft`, needs `alloc`, has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;
// `TAIL_FLOOR` is used by the docs, and by code only with `fft`.
use tutti_dsp_lti as _;

mod absorption;
mod chunk;
mod decorrelator;
mod early_reflections;
mod fdn_reverb;
mod freeverb;
mod loop_bound;
#[cfg(test)]
mod lowered;
mod matrix;
mod max_decay;
mod nested_all_pass;
mod network;
mod plate_reverb;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
#[cfg(feature = "fft")]
mod shimmer;
mod shoebox;
mod spring_reverb;
mod velvet;

pub use absorption::{Absorption, AbsorptionError};
pub use decorrelator::Decorrelator;
pub use early_reflections::{EarlyReflections, EarlyReflectionsError, MAX_TAP_DELAY};
pub use fdn_reverb::{FdnControlError, FdnControls, FdnError, FdnLayout, FdnReverb, MAX_LINES};
pub use freeverb::{Freeverb, FreeverbControls};
pub use matrix::{Circulant, Dense, Matrix, MatrixError, Reflection};
pub use max_decay::MaxDecay;
pub use nested_all_pass::NestedAllPass;
pub use network::{AllPass, Fdn, Line, Network, Stage, Tap};
pub use plate_reverb::{PlateControls, PlateError, PlateLayout, PlateReverb};
#[cfg(feature = "fft")]
pub use shimmer::Shimmer;
pub use shoebox::{Axis, Position, ReflectionOrder, ShoeboxError, ShoeboxRoom, Wall};
pub use spring_reverb::{
    SpringControlError, SpringControls, SpringError, SpringLayout, SpringLength, SpringReverb,
    StageCount,
};
pub use velvet::{VelvetDensity, VelvetLength, VelvetNoise, VelvetNoiseError, VelvetPulse};

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The poles of this crate's damping filters, re-exported.
pub use tutti_dsp_section;

/// The overlap settings and transform float the shimmer takes, re-exported.
#[cfg(feature = "fft")]
pub use tutti_dsp_stft;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a reverb, re-exported.
pub use tutti_dsp_processor;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
