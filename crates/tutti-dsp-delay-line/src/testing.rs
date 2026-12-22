//! The helpers the tests of this crate share that name its types.

use tutti_units::ReadPosition;

/// The position `frames` frames back, to the nearest `2^-32` frame.
pub(crate) fn read_position(frames: f64) -> ReadPosition {
    ReadPosition::new((frames * ReadPosition::COUNTS_PER_FRAME).round() as u64)
}

/// A rate at which a time of `n / 1024` seconds is exactly `n` frames, in `f32` and in `f64`.
pub(crate) fn binary_rate() -> tutti_units::SampleRate {
    tutti_units::SampleRate::new(1024.0).unwrap()
}
