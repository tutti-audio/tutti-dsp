//! The helpers the tests of this crate share that name its types.

use tutti_units::ReadPosition;

/// The position `frames` frames back, to the nearest `2^-32` frame.
pub(crate) fn pos(frames: f64) -> ReadPosition {
    ReadPosition::new((frames * ReadPosition::COUNTS_PER_FRAME).round() as u64)
}

use tutti_dsp_lti::TAIL_FLOOR;

/// A rate at which a time of `n / 1024` seconds is exactly `n` frames, in `f32` and in `f64`.
pub(crate) fn binary_rate() -> tutti_units::SampleRate {
    tutti_units::SampleRate::new(1024.0).unwrap()
}

/// The inputs a ring-out is measured after, each ending at its last frame and followed by silence:
/// a unit impulse, `burst` frames of full-scale noise in `[-1, 1)` (which fills every delay line with
/// energy of every phase) and `burst` frames of a full-scale step (every line gets the same sign at
/// DC, the loop gain's highest, and the response rises monotonically so it stops at its peak). A burst
/// longer than the longest loop is the caller's.
pub(crate) fn stimuli(burst: usize) -> [(&'static str, Vec<f32>); 3] {
    let noise = tutti_dsp_fixtures::noise(burst, 0x7a11)
        .iter()
        .map(|&v| v as f32)
        .collect();
    [
        ("impulse", tutti_dsp_fixtures::impulse(1)),
        ("noise burst", noise),
        ("full-scale step", vec![1.0; burst]),
    ]
}

/// Asserts that every frame of `channels` at and after `tail` frames past the last of `input_frames`
/// of input is at most [`TAIL_FLOOR`] of the render's own peak.
///
/// The reference is the render's peak, not the input's: the floor is "below what it carried", and what
/// a loop carries is its own response (a loop builds a step up far past it). A tail of `T` after a last
/// input frame at index `n - 1` keeps frames `n ..= n - 1 + T`; the check starts at frame `n - 1 + T`,
/// the last frame the tail keeps.
///
/// # Panics
///
/// When the render is silent (it would prove nothing), or a frame at or past the tail is above the
/// floor or not a number.
#[track_caller]
pub(crate) fn assert_tail_covers(
    what: &str,
    input_frames: usize,
    tail: usize,
    channels: &[&[f32]],
) {
    let top = channels
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0f64, |p, &y| p.max(f64::from(y).abs()));
    assert!(top > 0.0, "{what}: the render is silent");
    let floor = TAIL_FLOOR.to_amplitude().get() * top;
    let from = input_frames - 1 + tail;
    let above = |y: &f32| y.is_nan() || f64::from(y.abs()) > floor;
    let last = channels
        .iter()
        .filter_map(|c| c.iter().rposition(above))
        .max();
    assert!(
        last.is_none_or(|l| l < from),
        "{what}: frame {last:?} is above {floor:e} past the tail ({tail} frames after {input_frames} of input)"
    );
}
