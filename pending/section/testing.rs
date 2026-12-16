//! The signals and checks the tests of the smoother and the follower share.

use tutti_units::Real;

/// `frames` of an `f64` signal that needs more than 24 significant bits: frame `k` is
/// `(0x2000_0001 + 3k) / 2^31`, an odd 29-bit integer over a power of two, so an `f32` cannot hold
/// it and a processor that narrows to `f32` anywhere returns a different value.
pub(crate) fn wide_signal(frames: usize) -> Vec<f64> {
    const BASE: i64 = 0x2000_0001;
    const SCALE: f64 = 2_147_483_648.0;
    (0..frames as i64)
        .map(|k| (BASE + 3 * k) as f64 / SCALE)
        .collect()
}

/// Asserts `got` and `want` have one length and agree to `tolerance` at every frame; the failure
/// names the first frame that does not (a NaN never agrees), with both values.
#[track_caller]
pub(crate) fn assert_close<F: Real>(got: &[F], want: &[F], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "block lengths differ");
    let diff = |i: usize| (Into::<f64>::into(got[i]) - Into::<f64>::into(want[i])).abs();
    if let Some(i) = (0..got.len()).find(|&i| diff(i).is_nan() || diff(i) > tolerance) {
        panic!(
            "frame {i}: got {} want {} (|diff| {:e} over tolerance {tolerance:e})",
            got[i],
            want[i],
            diff(i)
        );
    }
}
