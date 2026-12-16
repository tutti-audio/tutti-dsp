//! The helpers the tests of the processors share: rendering a planar signal block by block.

use core::ops::Range;

use tutti_buffers::{Block, ChannelCount, Float, Planes, PlanesMut};

/// Renders planar `input` of `channels` through `each` in blocks of `cut` frames (the last one
/// shorter): `each(frames, block)` gets the frame range of the block in the whole signal and the
/// block. Returns the planar output.
pub(crate) fn render<F: Float>(
    channels: ChannelCount,
    input: &[F],
    cut: usize,
    mut each: impl FnMut(Range<usize>, &mut Block<'_, F>),
) -> Vec<F> {
    let frames = input.len() / channels.count();
    let mut out = vec![F::ZERO; input.len()];
    let planes = Planes::new(input, channels).unwrap();
    let mut dst = PlanesMut::new(&mut out, channels).unwrap();
    let mut start = 0;
    while start < frames {
        let end = (start + cut).min(frames);
        let mut block = Block::new(planes.slice(start..end), dst.slice_mut(start..end)).unwrap();
        each(start..end, &mut block);
        start = end;
    }
    out
}

/// `20 log10 |x|`.
pub(crate) fn db(x: f64) -> f64 {
    20.0 * x.abs().log10()
}

/// The amplitude of `db` decibels.
pub(crate) fn amp(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The cuts every block-independence test renders at: one frame, an odd length, a chunk, a
/// length that is not a multiple of one, and the whole signal.
pub(crate) const CUTS: [usize; 5] = [1, 7, 64, 100, usize::MAX];

/// The true peak of `x` between the frames `skip` and `x.len() - skip`: the largest magnitude of the
/// band-limited reconstruction, found by evaluating a Hann-windowed sinc of 64 taps either side at
/// sixteen points between every two frames. A reference that does not use the crate's
/// oversampler, so a limiter built on it is checked against something else.
pub(crate) fn true_peak(x: &[f64], skip: usize) -> f64 {
    const HALF: isize = 32;
    const PHASES: usize = 16;
    let mut peak = 0.0f64;
    for n in skip..x.len() - skip {
        for j in 0..PHASES {
            let frac = j as f64 / PHASES as f64;
            let mut y = 0.0;
            for m in -HALF + 1..=HALF {
                let t = m as f64 - frac;
                let sinc = if t == 0.0 {
                    1.0
                } else {
                    (core::f64::consts::PI * t).sin() / (core::f64::consts::PI * t)
                };
                let window = 0.5 + 0.5 * (core::f64::consts::PI * t / HALF as f64).cos();
                let index = n as isize + m;
                if let Some(&v) = usize::try_from(index).ok().and_then(|i| x.get(i)) {
                    y += v * sinc * window;
                }
            }
            peak = peak.max(y.abs());
        }
    }
    peak
}
