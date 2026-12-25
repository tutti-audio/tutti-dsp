//! The helpers the tests of the processors share: rendering a planar signal block by block, and
//! the decibel conversions of a plain float.

use core::ops::Range;

use tutti_buffers::{Block, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_units::{Db, Tail};

/// `frames` as offsets that are added to a control.
pub(crate) fn linear<F>(frames: &[F]) -> Modulation<'_, F> {
    Modulation {
        law: Offset::Linear,
        frames,
    }
}

/// `frames` as offsets in octaves.
pub(crate) fn octaves<F>(frames: &[F]) -> Modulation<'_, F> {
    Modulation {
        law: Offset::Octaves,
        frames,
    }
}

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
pub(crate) fn decibels(x: f64) -> f64 {
    20.0 * x.abs().log10()
}

/// The amplitude of `db` decibels.
pub(crate) fn amplitude(db: f64) -> f64 {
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
pub(crate) fn silence_frames(tail: Tail) -> usize {
    match tail {
        Tail::Finite(frames) => frames.get(),
        _ => 0,
    }
}

/// The frames a one-pole of the slower of `attack` and `release` seconds at 48 kHz takes to fall from
/// a value of 1 to the smallest floats, where the renderer's flush-to-zero takes it to 0: 745 time
/// constants.
pub(crate) fn flush_frames(attack: f64, release: f64) -> usize {
    (745.0 * 48_000.0 * attack.max(release)).ceil() as usize + 64
}

/// The dB a gain may be from where it goes and still be within `floor` of the input's peak, with
/// `lift` dB of gain at rest: a gain off by `d` dB is off by `d ln 10 / 20` of itself.
pub(crate) fn gain_within(floor: Db, lift: f64) -> f64 {
    floor.to_amplitude().get() * 20.0 / core::f64::consts::LN_10 / 10f64.powf(lift / 20.0)
}

/// The floor a follower of a gain counts to for that, from `travel` dB away.
pub(crate) fn followed(floor: Db, travel: f64, lift: f64) -> Db {
    let over = 20.0 * (travel * core::f64::consts::LN_10 / 20.0).log10() + lift;
    Db::new(floor.get() - over.max(0.0))
}

/// What the runner a [`assert_resumes_as_rested`] compares with has heard.
pub(crate) enum Rested {
    /// Silence alone: the runner as it starts.
    Unheard,
    /// The same `before`, then silence for this many frames more: for a runner that holds what it
    /// reached on silence, and so does not come back to where it started. A multiple of every grid
    /// the runner designs on.
    Longer(usize),
}

/// A runner that plays `before`, is then silent for the tail it states to `floor`, and hears `after`
/// answers it as one that `rested` does: their outputs differ by at most `floor`
/// of the peak of `before`.
///
/// `play(runner, input, key)` runs the frames through a runner and returns its output; a runner
/// with no key input ignores `key`. `before` is its own key, and `after` is heard with `key`. A
/// tail that is not known yet is asked again after 64 frames of silence, as a node asks. The one
/// that rested is given as many frames in all as the other (and `Rested::Longer`'s more), so that
/// what either does on a grid of frames falls on the same ones.
pub(crate) fn assert_resumes_as_rested<P>(
    what: &str,
    mut moved: P,
    mut rested: P,
    [before, after, key]: [&[f64]; 3],
    (floor, heard): (Db, Rested),
    tail: impl Fn(&P, Db) -> Tail,
    mut play: impl FnMut(&mut P, &[f64], &[f64]) -> Vec<f64>,
) {
    let peak = |x: &[f64]| x.iter().fold(0.0f64, |most, v| most.max(v.abs()));
    play(&mut moved, before, before);
    let mut silent = 0;
    let stated = loop {
        match tail(&moved, floor) {
            Tail::Unknown => {
                assert!(silent < 1 << 22, "{what}: no tail after {silent} frames");
                play(&mut moved, &[0.0; 64], &[0.0; 64]);
                silent += 64;
            }
            stated => break stated.samples().expect("a finite tail").get(),
        }
    };
    let zeros = vec![0.0; stated];
    play(&mut moved, &zeros, &zeros);
    let frames = match heard {
        Rested::Unheard => before.len() + silent + stated,
        Rested::Longer(more) => {
            play(&mut rested, before, before);
            silent + stated + more
        }
    };
    let zeros = vec![0.0; frames];
    play(&mut rested, &zeros, &zeros);
    let moved = play(&mut moved, after, key);
    let rested = play(&mut rested, after, key);
    assert!(peak(&rested) > 0.0, "{what}: nothing came out to compare");
    let worst = moved
        .iter()
        .zip(&rested)
        .fold(0.0f64, |most, (a, b)| most.max((a - b).abs()));
    let bound = floor.to_amplitude().get() * peak(before);
    assert!(worst <= bound, "{what}: {worst:e} over {bound:e}");
}
