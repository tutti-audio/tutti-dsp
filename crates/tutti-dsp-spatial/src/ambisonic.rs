//! Ambisonics (Gerzon, "Periphony: With-Height Sound Reproduction", JAES 21(1), 1973): a sound field
//! stored as the coefficients of its spherical harmonics, encoded from a direction, rotated, and
//! decoded to speakers.
//!
//! **The convention is AmbiX** (Nachbar, Zotter, Deleflie and Sontacchi, "AmbiX - A Suggested
//! Ambisonics Format", Ambisonics Symposium 2011): channels in **ACN** order,
//! `acn = n² + n + m` for the degree `n` and index `m` in `-n..=n`, with the real spherical
//! harmonics without the Condon-Shortley phase, scaled **SN3D** (Schmidt semi-normalised), in which a
//! plane wave's degree-`n` channels have squared sum 1. N3D is SN3D times `sqrt(2n + 1)` in degree `n`.
//! The first four channels are `1, y, z, x`, with `x` ahead, `y` to the left and `z` up: a source at
//! azimuth `φ` (counter-clockwise from the front) and elevation `θ` has
//! `y = sin φ cos θ`, `z = sin θ`, `x = cos φ cos θ`. The coders (encoder, decoders and
//! [`Harmonics`]) take only this order and these two scalings: Furse-Malham order, MaxN and the 2-D
//! scalings are refused by name ([`AmbisonicFormatError`]); [`Fold`](crate::Fold) converts a signal
//! between all of these formats.
//!
//! The harmonics of order up to 3 are exact in their closed form (the AmbiX paper's table); the code
//! builds them by the upward recurrence of the associated Legendre functions.

use tutti_buffers::{AmbisonicFormat, AmbisonicNormalization, AmbisonicOrdering};
use tutti_units::Real;

mod decoder;
mod glide;
mod harmonics;
mod mirror;
mod near_field;
mod rotation;
mod zoom;

pub use decoder::AmbisonicDecoder;
pub use harmonics::{AmbisonicEncoder, Harmonics, HarmonicsError};
pub use mirror::{AmbisonicMirror, MirrorAxis};
pub use near_field::{NearFieldCompensator, NearFieldFilter, NearFieldRadius};
pub use rotation::{AmbisonicRotator, OrderMismatch, Rotation};
pub use zoom::{AmbisonicZoom, Dominance, ZoomError};

/// An azimuth, or an angle of a rotation, that is NaN or infinite. A source cannot be placed there,
/// and a field cannot be turned by it: the glide would carry the NaN into every later direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("an angle that is NaN or infinite cannot place a source or turn a sound field")]
pub struct NonFiniteAngle;

/// An ambisonic format the coders do not support. Only ACN channel order with SN3D or N3D
/// normalization is supported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "{ordering:?} order with {normalization:?} scaling is not supported: ACN order with SN3D or N3D is"
)]
pub struct AmbisonicFormatError {
    /// The channel order of the format.
    pub ordering: AmbisonicOrdering,
    /// The scaling of the format.
    pub normalization: AmbisonicNormalization,
}

/// The factor over SN3D of the channels of degree `degree` in `format`'s scaling.
pub(crate) fn scale(format: AmbisonicFormat, degree: u8) -> Result<f64, AmbisonicFormatError> {
    match (format.ordering(), format.normalization()) {
        (AmbisonicOrdering::Acn, AmbisonicNormalization::Sn3d) => Ok(1.0),
        (AmbisonicOrdering::Acn, AmbisonicNormalization::N3d) => Ok(n3d_over_sn3d(degree)),
        (ordering, normalization) => Err(AmbisonicFormatError {
            ordering,
            normalization,
        }),
    }
}

/// The factor of N3D over SN3D in `degree`: `sqrt(2 degree + 1)`.
pub(crate) fn n3d_over_sn3d(degree: u8) -> f64 {
    <f64 as Real>::sqrt(f64::from(2 * u16::from(degree) + 1))
}

/// The degree of ACN channel `acn`: `floor(sqrt(acn))`.
pub(crate) const fn degree_of(acn: usize) -> u8 {
    acn.isqrt() as u8
}
