//! Spatial audio, as in Zölzer (ed.), *DAFX* (chapter "Spatial Effects") and Julius O. Smith,
//! *Physical Audio Signal Processing* (chapter 5, "Doppler Effect"), with the panning of Pulkki and
//! the ambisonics of Gerzon, in the AmbiX convention.
//!
//! - [`balance_gains_in`] is a mixer strip's balance, the far side falling to silence.
//! - [`PanLaw`] and [`pan_gains`] place a mono source between two speakers: constant amplitude
//!   ([`Linear`](PanLaw::Linear)) or constant power ([`SquareRoot`](PanLaw::SquareRoot),
//!   [`Sine`](PanLaw::Sine)), or the compromise between them ([`Compromise`](PanLaw::Compromise),
//!   the "-4.5 dB" law).
//! - [`MidSide`] codes a left/right pair as mid and side, and [`StereoWidening`] scales the side.
//!   [`Polarity`] inverts channels.
//! - [`Distance`] simulates a source at a changing distance: it delays the input by the travel
//!   time, attenuates it and, if asked, low-passes it for the air. Moving it is the Doppler effect.
//! - [`SpeakerLayout`] cuts speakers into pairs or triplets, the *bases* a source direction lies
//!   between, and [`gains`](SpeakerLayout::gains) gives the [`VbapGains`] that pan a source to a
//!   direction (vector base amplitude panning), or, with a [`SpreadAngle`],
//!   [`mdap_gains`](SpeakerLayout::mdap_gains) spread over virtual sources round it
//!   (multiple-direction amplitude panning); a virtual source outside the speakers' bases is panned
//!   over imaginary speakers whose gains are dropped, as in [`AmbisonicDecoder::allrad`].
//! - [`DbapLayout`] pans a source at a [`Position`] to speakers at positions by their distances
//!   (distance-based amplitude panning), with a [`Rolloff`] in decibels per doubling of distance
//!   and a spatial blur: no hull, every speaker sounding.
//! - [`Fold`] converts a signal of one [`ChannelMap`](tutti_buffers::ChannelMap) into another's,
//!   built before audio processing starts and applied to a block without allocating: the ITU-R
//!   BS.775 downmix and its upmix, the fold of one speaker layout into another, and the conversion
//!   of one ambisonic format into another. [`Route`]s place channels by index.
//! - [`ShadowCanceller`] cancels the crosstalk of a binaural pair played over two loudspeakers: the
//!   recursive canceller of Atal and Schroeder, the exact inverse of a head-shadow plant.
//! - [`AmbisonicEncoder`], [`AmbisonicRotator`] and [`AmbisonicDecoder`] code a source into the
//!   spherical harmonics of its direction (ACN order, SN3D or N3D scaling), turn the sound field,
//!   and decode it to a layout. [`Harmonics`] and [`Rotation`] are the coefficients they apply.
//!   [`AmbisonicMirror`] reflects the field in a plane, as a sign on each channel, and
//!   [`AmbisonicZoom`] is Gerzon's first-order dominance control, a Lorentz boost of `w y z x`.
//!   [`NearFieldFilter`] and [`NearFieldCompensator`] are Daniel's distance coding filters: the
//!   near-field compensation of each ambisonic degree for a source radius and a loudspeaker radius.
//!
//! With the `fft` feature, which makes the crate depend on `std` because the FFT library does:
//!
//! - `HrtfSet` holds measured head-related impulse responses, brought to the rate they are played
//!   at, and `HrtfBinaural` renders a mono source at a direction through them with the partitioned
//!   convolver of `tutti-dsp-fir`, blending the responses of the base the direction lies in.
//! - `CrosstalkFilters` is the regularised inverse of a measured loudspeaker-to-ear plant, as the
//!   impulse responses of a `MatrixConvolver`.
//!
//! Every processor allocates when it is built and nothing after that. Direction, gains and
//! rotations move on a glide the processor owns, read in closed form from the frame, so output does
//! not depend on how the input is split into blocks.
//!
//! A NaN or an infinity in the input of the memoryless processors (pan, mid/side, polarity, the
//! decoders) is the frame it is in the output and nothing more. If one enters the state of
//! [`Distance`], its line is cleared at the end of that block. A direction, a rotation or a width
//! that is NaN or infinite never enters a glide: a retarget of a direction, a rotation or a gain
//! reads it as the front (an angle of 0), and the constructors that start from one refuse it with a
//! named error ([`NonFiniteAngle`]) or by the range of its type. A direction that no pair or
//! triplet of a layout or measurement set contains is the nearest speaker or measurement by angle.
//!
//! The processors are real-time safe unless their documentation says otherwise: no allocation, no
//! lock and no wait, in work bounded by a size fixed when they were built. A float processor does
//! not flush subnormal numbers: the caller runs it under `flush_denormals::with_no_denormals`.
//!
//! Without the feature the crate is `no_std` and uses `alloc`. The crate has no `unsafe`, builds
//! for `wasm32-unknown-unknown`, and depends on `tutti-units`, `tutti-buffers`,
//! `tutti-dsp-delay-line`, `tutti-dsp-section`, `tutti-dsp-interpolation`, `tutti-dsp-window`,
//! `tutti-dsp-recursive-design`, `tutti-dsp-lti`, `num-complex` and `thiserror`; the feature adds
//! `tutti-dsp-fir` and `realfft`.
//!
//! # Ambisonics
//!
//! The ambisonic types follow Gerzon, "Periphony: With-Height Sound Reproduction", JAES 21(1),
//! 1973: a sound field stored as the coefficients of its spherical harmonics, encoded from a
//! direction, rotated, and decoded to speakers.
//!
//! **The convention is AmbiX** (Nachbar, Zotter, Deleflie and Sontacchi, "AmbiX - A Suggested
//! Ambisonics Format", Ambisonics Symposium 2011): channels in **ACN** order, `acn = n² + n + m`
//! for the degree `n` and index `m` in `-n..=n`, with the real spherical harmonics without the
//! Condon-Shortley phase, scaled **SN3D** (Schmidt semi-normalised), in which a plane wave's
//! degree-`n` channels have squared sum 1. N3D is SN3D times `sqrt(2n + 1)` in degree `n`. The
//! first four channels are `1, y, z, x`, with `x` ahead, `y` to the left and `z` up: a source at
//! azimuth `φ` (counter-clockwise from the front) and elevation `θ` has `y = sin φ cos θ`,
//! `z = sin θ`, `x = cos φ cos θ`. The coders (encoder, decoders and [`Harmonics`]) take only this
//! order and these two scalings: Furse-Malham order, MaxN and the 2-D scalings are refused by name
//! ([`AmbisonicFormatError`]); [`Fold`] converts a signal between all of these formats.
//!
//! The harmonics of order up to 3 are exact in their closed form (the AmbiX paper's table); the
//! code builds them by the upward recurrence of the associated Legendre functions.
//!
//! # Features
//!
//! - `fft` (off by default): `HrtfBinaural`, the binaural renderer. It runs on the partitioned
//!   convolver of `tutti-dsp-fir`, whose FFT needs `std`, so the feature makes the crate `std`.
//! - `param` (off by default): `SpreadAngle` is a `tutti_param::ParamValue`, so a spread can be a
//!   `tutti_param::Param`. It enables no `std`.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the pan laws, the speaker and
//!   direction layouts, the folds and their routes, the distance, ambisonic and crosstalk settings,
//!   and the range-checked values. It enables no `std`.
//!
//! # Examples
//!
//! A constant-power pan, and a source between a stereo pair at plus and minus 30 degrees:
//!
//! ```
//! use tutti_dsp_spatial::{PanLaw, SpeakerLayout, pan_gains};
//! use tutti_units::{Azimuth, Direction, Elevation, Pan};
//!
//! // The centre is 3 dB down on each side.
//! let (left, right) = pan_gains::<f64>(Pan::default(), PanLaw::Sine);
//! assert!((left * left + right * right - 1.0).abs() < 1e-12);
//!
//! let direction = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
//! let stereo = SpeakerLayout::new(&[direction(30.0), direction(-30.0)]).unwrap();
//! let gains = stereo.gains(direction(10.0));
//! assert!(gains.as_slice()[0] > gains.as_slice()[1]); // nearer the left speaker
//! ```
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
