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
pub(crate) use harmonics::sn3d;
pub use harmonics::{AmbisonicEncoder, Harmonics, HarmonicsError};
pub use mirror::{AmbisonicMirror, MirrorAxis};
pub use near_field::{NearFieldCompensator, NearFieldFilter, NearFieldRadius};
pub use rotation::{AmbisonicRotator, Rotation};
pub use zoom::{AmbisonicZoom, Dominance, ZoomError};

/// The error for an azimuth or a rotation angle that is NaN or infinite.
///
/// No source can be placed there, and no field turned by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("an angle that is NaN or infinite cannot place a source or turn a sound field")]
pub struct NonFiniteAngle;

/// The error for an ambisonic format the coders do not support.
///
/// Only ACN channel order with SN3D or N3D scaling is supported. Use [`Fold`](crate::Fold) to
/// convert other formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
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
