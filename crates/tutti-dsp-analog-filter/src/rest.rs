//! The end of a ring.

use tutti_dsp_section::negligible;
use tutti_units::Real;

/// Sets `state` to 0 once every value of it is under [`negligible()`], as the linear sections do.
///
/// Under flush-to-zero a step under the smallest normal float is 0, so a state stops shrinking while
/// it is still normal. Near 0 each saturator is the identity to the last bit, and the output of a
/// state is its value times a gain of no more than some tens, so a state this small makes no output
/// of any size. A filter that oscillates by itself holds its state far above the level.
#[inline(always)]
pub(crate) fn snap<F: Real, const N: usize>(state: &mut [F; N]) {
    let level = negligible::<F>();
    if state.iter().all(|s| s.abs() < level) {
        *state = [F::ZERO; N];
    }
}
