//! Places a sound to the left, to the right or around the listener.
//!
//! Pan a mono source between speakers, turn 5.1 into stereo, make a source sound far away, or work
//! with ambisonics.
//!
//! A *frame* is one time step of audio: one sample for each channel. Processors read and write a
//! [`Block`](tutti_buffers::Block), which holds the input and the output one whole channel after
//! another.
//!
//! Inside an audio graph, the nodes of `tutti-nodes-spatial` do many of these jobs ready-made.
//!
//! # Quick start
//!
//! A *pan law* says how loud each speaker is as a source moves between them. Here a 440 Hz tone
//! sits half way to the right:
//!
//! ```
//! use tutti_dsp_spatial::tutti_units::Pan;
//! use tutti_dsp_spatial::{PanLaw, pan_gains};
//!
//! let tone: Vec<f32> = (0..480)
//!     .map(|n| (std::f32::consts::TAU * 440.0 * n as f32 / 48_000.0).sin())
//!     .collect();
//! let (left, right) = pan_gains::<f32>(Pan::new(0.5).unwrap(), PanLaw::Sine);
//! let speakers: [Vec<f32>; 2] = [left, right].map(|gain| tone.iter().map(|x| x * gain).collect());
//!
//! assert!(speakers[1][27] > speakers[0][27]); // the right speaker is louder
//! // This law keeps the loudness: the squares of the two gains sum to 1.
//! assert!((left * left + right * right - 1.0).abs() < 1e-6);
//! ```
//!
//! A *downmix* plays a mix made for many speakers on fewer. In 5.1 to stereo, the centre channel
//! goes to both sides 3 dB quieter. A decibel (dB) measures a ratio of levels, and -3 dB is a gain
//! of about 0.707:
//!
//! ```
//! use tutti_buffers::{Block, ChannelMap, Planes, PlanesMut, SoundSystem};
//! use tutti_dsp_spatial::Fold;
//!
//! let surround = ChannelMap::from(SoundSystem::Surround51);
//! let fold = Fold::<f64>::between(&surround, &ChannelMap::STEREO).unwrap();
//!
//! let input = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; // one frame, only the centre sounding
//! let mut output = [0.0; 2];
//! let mut block = Block::new(
//!     Planes::new(&input, fold.inputs()).unwrap(),
//!     PlanesMut::new(&mut output, fold.outputs()).unwrap(),
//! )
//! .unwrap();
//! fold.process(&mut block).unwrap();
//! assert_eq!(output, [core::f64::consts::FRAC_1_SQRT_2; 2]);
//! ```
//!
//! # Which type should you use?
//!
//! To place a sound:
//!
//! - [`pan_gains`]: a mono source between a left and a right speaker.
//! - [`balance_gains_in`]: a mixer strip's balance control, which turns one side down.
//! - [`SpeakerLayout`]: a source at a direction, over any ring or dome of speakers.
//! - [`DbapLayout`]: a source at a point in a room, over speakers at any positions.
//! - [`Distance`]: a source that is far away or moving, with its delay, level and Doppler shift.
//!
//! To listen with two ears (the first and the last need the `fft` feature):
//!
//! - `HrtfBinaural`: headphones. It filters a source the way a head would.
//! - [`ShadowCanceller`]: two loudspeakers, so that each ear hears its own channel.
//! - `CrosstalkFilters`: the same for a measured pair of loudspeakers.
//!
//! To change the channels of a signal:
//!
//! - [`Fold`]: one channel layout into another, such as 5.1 into stereo.
//! - [`MidSide`] and [`StereoWidening`]: the middle and the width of a stereo pair.
//! - [`Polarity`]: flip the sign of chosen channels.
//!
//! # Ambisonics
//!
//! *Ambisonics* stores a whole sphere of sound in a few channels that do not belong to any speaker.
//! You encode sources into it, turn it as a whole, and decode it for the speakers you have.
//!
//! - [`AmbisonicEncoder`] places a mono source, using the gains of [`Harmonics`].
//! - [`AmbisonicRotator`] turns the field, by a [`Rotation`].
//! - [`AmbisonicMirror`] flips it, and [`AmbisonicZoom`] pulls it toward one direction.
//! - [`AmbisonicDecoder`] makes the speaker signals.
//! - [`NearFieldCompensator`] corrects for sources and speakers being close to the listener.
//!
//! The *order* sets the detail: order `n` has `(n + 1)²` channels.
//!
//! The crate uses the **AmbiX** convention. Channels are in **ACN** order: channel `n² + n + m` for
//! degree `n` and index `m` in `-n..=n`. They are real spherical harmonics without the
//! Condon-Shortley phase, scaled **SN3D** (Schmidt semi-normalised) or N3D, which is SN3D times
//! `√(2n + 1)`.
//!
//! The first four channels are `w, y, z, x`. `w` is the sound from everywhere, `x` points ahead,
//! `y` to the left and `z` up. The coders refuse other orders and scalings with an
//! [`AmbisonicFormatError`]; [`Fold`] converts between them.
//!
//! # What the processors share
//!
//! - **Real-time use.** They allocate when built and not while processing, take no lock, and do a
//!   bounded amount of work.
//! - **Blocks.** Cutting a stream into blocks differently does not change the output. A new
//!   direction, gain or rotation is reached by a glide that the processor keeps.
//! - **Directions no speaker covers.** A direction outside every pair or triplet of speakers (or
//!   measurements) goes to the nearest one by angle.
//! - **Tiny numbers.** Float processors do not flush *subnormal* numbers (very close to zero, and
//!   slow on many CPUs). Run them under `flush_denormals::with_no_denormals`.
//!
//! # Bad input
//!
//! In the memoryless processors (pan, mid/side, polarity, the decoders), a NaN or an infinite
//! sample stays in its own frame. [`Distance`] clears its delay line at the end of the block.
//!
//! `retarget` reads a NaN or infinite angle as 0, which is the front. [`AmbisonicZoom::retarget`]
//! returns an error instead. [`AmbisonicEncoder::new`], [`Harmonics::new`] and
//! [`AmbisonicZoom::new`] refuse such an angle with a [`NonFiniteAngle`].
//!
//! # Background
//!
//! Zölzer (ed.), *DAFX*, "Spatial Effects"; Julius O. Smith, *Physical Audio Signal Processing*,
//! "Doppler Effect"; the panning papers of Pulkki; Gerzon, "Periphony: With-Height Sound
//! Reproduction", JAES 21(1), 1973; Nachbar, Zotter, Deleflie and Sontacchi, "AmbiX - A Suggested
//! Ambisonics Format", Ambisonics Symposium 2011.
//!
//! # Crate features
//!
//! - `fft` (off by default): `HrtfSet`, `HrtfBinaural` and `CrosstalkFilters`. Their FFT needs
//!   `std`, so this feature makes the crate `std`.
//! - `param` (off by default): [`SpreadAngle`] can be a `tutti_param::Param`, a setting another
//!   thread writes. It does not turn on `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` for the layouts, pan laws, folds,
//!   settings and range-checked values. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! Without `fft` the crate is `no_std` and needs `alloc`. It has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(any(test, feature = "fft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod ambisonic;
mod crosstalk;
mod dbap;
mod direction_set;
mod distance;
mod fold;
#[cfg(feature = "fft")]
mod hrtf;
mod pan;
mod polarity;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod speaker_layout;
mod stereo;

/// The gain `from` blended toward `to` at `t` of a glide: `to` itself once `t` is 1, where
/// `from + (to - from)` can round off it.
#[inline]
fn glided(from: f64, to: f64, t: f64) -> f64 {
    if t >= 1.0 { to } else { from + (to - from) * t }
}

pub use ambisonic::{
    AmbisonicDecoder, AmbisonicEncoder, AmbisonicFormatError, AmbisonicMirror, AmbisonicRotator,
    AmbisonicZoom, Dominance, Harmonics, HarmonicsError, MirrorAxis, NearFieldCompensator,
    NearFieldFilter, NearFieldRadius, NonFiniteAngle, Rotation, ZoomError,
};
#[cfg(feature = "fft")]
pub use crosstalk::{CrosstalkDesign, CrosstalkError, CrosstalkFilters, Regularisation};
pub use crosstalk::{ShadowCanceller, ShadowDelayError, ShadowGain, ShadowSetting};
pub use dbap::{DbapError, DbapLayout, Position, Rolloff};
pub use direction_set::{DirectionSet, DirectionSetError};
pub use distance::{Distance, DistanceDesign, DistanceError, ReferenceDistance};
pub use fold::{Fold, FoldEnd, FoldError, FoldLevels, Route};
#[cfg(feature = "fft")]
pub use hrtf::{HrtfBinaural, HrtfError, HrtfMeasurement, HrtfRateMismatch, HrtfSet};
pub use pan::{PanLaw, balance_gains_in, pan_gains};
pub use polarity::{ChannelOutOfRange, Polarity};
pub use speaker_layout::{LayoutError, RING, SpeakerLayout, SpreadAngle, VbapGains};
pub use stereo::{MidSide, StereoWidening};

/// The complex numbers this crate's frequency responses are given in, re-exported.
pub use num_complex;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The convolver responses and errors this crate takes and returns, re-exported.
#[cfg(feature = "fft")]
pub use tutti_dsp_fir;

/// The interpolation trait this crate's gains implement, re-exported.
pub use tutti_dsp_interpolation;

/// The analog filter designs this crate takes, re-exported.
pub use tutti_dsp_recursive_design;

/// [`Param`](tutti_param::Param) and the traits that let it hold this crate's settings,
/// re-exported.
#[cfg(feature = "param")]
pub use tutti_param;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
