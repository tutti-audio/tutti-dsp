//! What the reverbs share in how they cut a block.

use tutti_buffers::{Float, Planes};
use tutti_units::SampleRate;

/// The frames between steps of the control ramps: a reverb works once at the start of each chunk
/// (it takes a step of each ramp and sets its coefficients from them) and then runs the chunk's
/// frames with them fixed. Chunks are counted from the first frame since the last reset and not
/// from a call's edge, so the output does not depend on how the input is cut into blocks.
pub(crate) const CHUNK: usize = 32;

/// The length of the 20 ms ramp of a control, in chunks at `rate`: at least one.
pub(crate) fn ramp_chunks(rate: SampleRate) -> usize {
    (libm::round(0.02 * rate.get() / CHUNK as f64) as usize).max(1)
}

/// `scale` times the sum of the input's channels over `frames[from..from + out.len()]`, written to
/// `out`: the mean of the channels when `scale` is one over their count.
#[inline]
pub(crate) fn mix_down<F: Float>(input: &Planes<'_, F>, from: usize, scale: F, out: &mut [F]) {
    out.fill(F::ZERO);
    for plane in input.iter() {
        for (o, &x) in out.iter_mut().zip(&plane[from..]) {
            *o += x;
        }
    }
    for o in out {
        *o *= scale;
    }
}
