//! Spatial audio, as in Zölzer (ed.), *DAFX* (chapter "Spatial Effects") and Julius O. Smith,
//! *Physical Audio Signal Processing* (chapter 5, "Doppler Effect"), with the panning of Pulkki and the
//! ambisonics of Gerzon, in the AmbiX convention.
//!
//! - [`PanLaw`] and [`pan_gains`] place a mono source between two speakers: constant amplitude
//!   ([`Linear`](PanLaw::Linear)) or constant power ([`SquareRoot`](PanLaw::SquareRoot),
//!   [`Sine`](PanLaw::Sine)).
//! - [`MidSide`] codes a left/right pair as mid and side, and [`StereoWidening`] scales the side.
//!   [`Polarity`] inverts channels.
//! - [`Distance`] is a source heard through the time its sound takes, the level it loses and the highs
//!   the air takes: moving it is the Doppler effect.
//! - [`SpeakerLayout`] cuts speakers into pairs or triplets and [`gains`](SpeakerLayout::gains) gives
//!   the [`VbapGains`] that pan a source to a direction (vector base amplitude panning).
//! - [`AmbisonicEncoder`], [`AmbisonicRotator`] and [`AmbisonicDecoder`] code a source into the
//!   spherical harmonics of its direction (ACN order, SN3D or N3D scaling), turn the sound field, and
//!   decode it to a layout. [`Harmonics`] and [`Rotation`] are the coefficients they apply.
//!
//! With the `fft` feature, which makes the crate `std` because the FFT is:
//!
//! - `HrtfSet` holds measured head-related impulse responses, brought to the rate they are played at,
//!   and `HrtfBinaural` renders a mono source at a direction through them with the partitioned
//!   convolver of `tutti-dsp-fir`, blending the responses of the base the direction lies in.
//! - `MatrixConvolver` is a matrix of convolutions of `tutti-dsp-fir`'s convolver, `inputs` channels
//!   in and `outputs` out with an impulse response per path: a true stereo response, or the
//!   spherical-harmonic responses that decode ambisonics to the ears.
//!
//! Every processor allocates when it is built and nothing after that. Direction, gains and rotations
//! move on a glide the processor owns, read in closed form from the frame, so any cut of the stream
//! into blocks renders the same bits. A processor with state (the distance's line) resets a channel a
//! NaN or an infinity reached after the block that wrote it; the memoryless ones (pan, mid/side,
//! polarity, the ambisonic coders) have none to latch.
//!
//! Without the feature the crate is `no_std` and uses `alloc`.
#![forbid(unsafe_code)]
#![cfg_attr(not(any(test, feature = "fft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod ambisonic;
mod distance;
#[cfg(feature = "fft")]
mod hrtf;
#[cfg(feature = "fft")]
mod matrix_convolver;
mod pan;
mod polarity;
mod speaker_layout;
mod stereo;
#[cfg(test)]
mod testing;

pub use ambisonic::{
    AmbisonicDecoder, AmbisonicEncoder, AmbisonicFormatError, AmbisonicRotator, Harmonics,
    OrderMismatch, Rotation,
};
pub use distance::{Distance, DistanceDesign, DistanceError, ReferenceDistance};
#[cfg(feature = "fft")]
pub use hrtf::{HrtfBinaural, HrtfError, HrtfMeasurement, HrtfSet};
#[cfg(feature = "fft")]
pub use matrix_convolver::{MatrixConvolver, MatrixConvolverError};
pub use pan::{PanLaw, pan_gains};
pub use polarity::{ChannelOutOfRange, Polarity};
pub use speaker_layout::{LayoutError, SpeakerLayout, UncoveredDirection, VbapGains};
pub use stereo::{MidSide, StereoWidening};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
