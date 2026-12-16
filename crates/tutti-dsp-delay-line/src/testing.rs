//! The helpers the tests of this crate share that name its types.

use tutti_units::ReadPosition;

/// The position `frames` frames back, to the nearest `2^-32` frame.
pub(crate) fn pos(frames: f64) -> ReadPosition {
    ReadPosition::new((frames * ReadPosition::COUNTS_PER_FRAME).round() as u64)
}
