//! The cover check the reverbs' tail tests share.

use tutti_units::Db;

/// Asserts that every frame of `channels` from `tail` frames past the end of `input` on is at most
/// `floor` of the input's own peak, which is the reference a tail is stated against: a
/// stimulus that fills the loop makes the render's peak many times the input's, and a floor measured from
/// that peak would hide a tail that falls short.
///
/// # Panics
///
/// When `input` is silent, or a frame past the tail is above the floor or not a number.
#[track_caller]
pub(crate) fn assert_tail_covers_input_peak<F: Copy + Into<f64>>(
    what: &str,
    input: &[F],
    tail: usize,
    floor: Db,
    channels: &[&[F]],
) {
    let peak = input.iter().fold(0.0f64, |p, &x| p.max(x.into().abs()));
    assert!(peak > 0.0, "{what}: the input is silent");
    let floor = floor.to_amplitude().get() * peak;
    let from = input.len() + tail;
    let above = |&y: &F| {
        let y: f64 = y.into();
        y.is_nan() || y.abs() > floor
    };
    let last = channels
        .iter()
        .filter_map(|c| c.iter().rposition(above))
        .max();
    assert!(
        last.is_none_or(|l| l < from),
        "{what}: frame {last:?} is above {floor:e} of the input's peak past the tail ({tail} frames after {} of input)",
        input.len()
    );
}
