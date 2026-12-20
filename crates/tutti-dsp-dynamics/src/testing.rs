//! The helpers the tests of the processors share: rendering a planar signal block by block, and
//! the decibel conversions of a plain float.

use core::ops::Range;

use tutti_buffers::{Block, ChannelCount, Float};
use tutti_units::Db;

/// Renders planar `input` of `channels` through `each` in blocks of `cut` frames (the last one
/// shorter): `each(frames, block)` gets the frame range of the block in the whole signal and the
/// block. Returns the planar output.
///
/// A processor of this crate has as many output channels as input channels, so this is
/// [`tutti_dsp_fixtures::render`] with one width for both; the fixture takes the two.
pub(crate) fn render<F: Float>(
    channels: ChannelCount,
    input: &[F],
    cut: usize,
    each: impl FnMut(Range<usize>, &mut Block<'_, F>),
) -> Vec<F> {
    tutti_dsp_fixtures::render(channels, channels, input, cut, each)
}

/// `20 log10 |x|`, the level of a gain that may be negative (a phase), which an `Amplitude`, and
/// so [`Db::from_amplitude`], is not.
pub(crate) fn db(x: f64) -> f64 {
    20.0 * x.abs().log10()
}

/// The amplitude of `db` decibels.
pub(crate) fn amp(db: f64) -> f64 {
    Db::new(db).to_amplitude().get()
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

/// The floor, in dB under a distance, at which a one-pole's approach has left nothing a float of `F`
/// can show: twice its mantissa's bits at 6.02 dB a bit (-277 dB in `f32`, -626 dB in `f64`).
pub(crate) fn exact_floor<F: Float>() -> Db {
    let half = F::lit(0.5);
    let mut step = F::ONE;
    let mut bits = 0u32;
    while F::ONE + step * half > F::ONE {
        step *= half;
        bits += 1;
    }
    Db::new(-12.04 * f64::from(bits))
}

/// The frames of a `tail` to count on: 0 for a tail that is none, never or not known.
pub(crate) fn silence_frames(tail: tutti_units::Tail) -> usize {
    match tail {
        tutti_units::Tail::Finite(frames) => frames.get(),
        _ => 0,
    }
}

/// The frames a one-pole of the slower of `attack` and `release` seconds at 48 kHz takes to fall from
/// a value of 1 to the smallest floats, where the renderer's flush-to-zero takes it to 0: 745 time
/// constants.
pub(crate) fn flush_frames(attack: f64, release: f64) -> usize {
    (745.0 * 48_000.0 * attack.max(release)).ceil() as usize + 64
}

/// `x` with every sample under 1e-19 in magnitude taken to 0: the output of a state-variable
/// section that has rung out ends in a limit cycle of values near the smallest normal float, which a
/// run of silence of another length leaves in another phase and a skipped call leaves as it was.
pub(crate) fn without_the_cycle<F: Float>(x: Vec<F>) -> Vec<F> {
    x.into_iter()
        .map(|v| {
            if v.abs() < F::from_design(1e-19) {
                F::ZERO
            } else {
                v
            }
        })
        .collect()
}
