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
//! `y = sin φ cos θ`, `z = sin θ`, `x = cos φ cos θ`. Furse-Malham order and scaling, MaxN and the
//! 2-D scalings are not implemented ([`AmbisonicFormatError`]).
//!
//! The harmonics of order up to 3 are exact in their closed form (the AmbiX paper's table); the code
//! builds them by the upward recurrence of the associated Legendre functions.

use tutti_buffers::{AmbisonicFormat, AmbisonicNormalization, AmbisonicOrdering};

mod decoder;
mod glide;
mod harmonics;
mod rotation;

pub use decoder::AmbisonicDecoder;
pub use harmonics::{AmbisonicEncoder, Harmonics};
pub use rotation::{AmbisonicRotator, OrderMismatch, Rotation};

/// A format this crate does not code: it takes ACN order with SN3D or N3D scaling.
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
        (AmbisonicOrdering::Acn, AmbisonicNormalization::N3d) => {
            Ok(libm::sqrt(f64::from(2 * degree + 1)))
        }
        (ordering, normalization) => Err(AmbisonicFormatError {
            ordering,
            normalization,
        }),
    }
}

/// The degree of ACN channel `acn`: `floor(sqrt(acn))`.
pub(crate) const fn degree_of(acn: usize) -> u8 {
    let mut n = 0;
    while (n + 1) * (n + 1) <= acn {
        n += 1;
    }
    n as u8
}
