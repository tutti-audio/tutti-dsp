use core::cell::Cell;
use core::f64::consts::TAU;
use core::num::{NonZeroU32, NonZeroUsize};

use tutti_buffers::{ChannelCount, Planes};
use tutti_dsp_interpolation::{FadeLaw, WindowedSinc};
use tutti_dsp_window::CosineWindow;

use super::*;
use crate::{BandLimit, Crossfade, Direction, Loop, LoopMode, LoopType, ReadRate, SampleLayout};

const FRAMES: usize = 40;
const START: i64 = 12;
const END: i64 = 22;
const LENGTH: i64 = END - START;

fn counts(frames: f64) -> PlaybackPosition {
    PlaybackPosition::new((frames * ReadPosition::COUNTS_PER_FRAME) as i128)
}

/// The positions `from`, `from + step` and so on: `frames` of them and the one after.
fn path(from: f64, step: f64, frames: usize) -> Vec<PlaybackPosition> {
    (0..=frames)
        .map(|n| counts(from + step * n as f64))
        .collect()
}

/// A ramp whose frame `n` is `n + 1`, so no frame reads as silence.
fn ramp() -> Vec<f64> {
    (0..FRAMES).map(|n| n as f64 + 1.0).collect()
}

fn sinc(max_rate: f64) -> BandLimit<f64> {
    let kernel = WindowedSinc::new(1.0, 16.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    BandLimit::new(&kernel, ReadRate::new(max_rate).unwrap()).unwrap()
}

/// The frames of `reader`'s sample at `positions`, and which of them were missing.
fn along<A: FrameAccess<Sample = f64>>(
    reader: &SampleReader,
    sample: &A,
    interpolation: Interpolation<'_, f64>,
    positions: &[PlaybackPosition],
) -> (Vec<Vec<f64>>, Vec<bool>) {
    let frames = positions.len() - 1;
    let channels = sample.channels();
    let mut out = vec![f64::NAN; frames * channels.count()];
    let mut missing = vec![true; frames];
    let read = reader
        .read_along(
            sample,
            interpolation,
            positions,
            &mut PlanesMut::new(&mut out, channels).unwrap(),
            &mut missing,
        )
        .unwrap();
    assert_eq!(
        read.missing,
        Samples::new(missing.iter().filter(|&&m| m).count())
    );
    (out.chunks(frames).map(<[f64]>::to_vec).collect(), missing)
}

fn looped(loop_type: LoopType, repeats: Option<u32>) -> Loop {
    let span = Samples::new(START as usize)..Samples::new(END as usize);
    let looped = Loop::new(span).unwrap().with_type(loop_type).unwrap();
    match repeats {
        Some(n) => looped.with_repeats(NonZeroU32::new(n).unwrap()),
        None => looped,
    }
}

fn layout(loop_mode: LoopMode, direction: Direction) -> SampleLayout {
    SampleLayout::new(Samples::new(FRAMES))
        .unwrap()
        .with_direction(direction)
        .unwrap()
        .with_loop(loop_mode)
        .unwrap()
}

/// The ramp in playback order: what a playback frame of the sample holds, 0 outside it.
fn played(direction: Direction, k: i64) -> f64 {
    if !(0..FRAMES as i64).contains(&k) {
        0.0
    } else if direction == Direction::Forward {
        k as f64 + 1.0
    } else {
        (FRAMES as i64 - k) as f64
    }
}

/// The loop's start and end in playback frames.
fn span(direction: Direction) -> (i64, i64) {
    match direction {
        Direction::Forward => (START, END),
        Direction::Reverse => (FRAMES as i64 - END, FRAMES as i64 - START),
    }
}

/// The frame of the sequence that sounds `k` frames after its start with a hard loop: the passes
/// written out one after another, and after the last repeat the rest of the sample.
fn sequence(direction: Direction, loop_: Option<(LoopType, Option<u32>)>, k: i64) -> f64 {
    let w = |k| played(direction, k);
    let Some((loop_type, repeats)) = loop_ else {
        return w(k);
    };
    let (start, end) = span(direction);
    let repeats = repeats.map(i64::from);
    match loop_type {
        LoopType::Forward => match repeats {
            _ if k < end => w(k),
            Some(r) if k >= end + r * LENGTH => w(k - r * LENGTH),
            _ => w(start + (k - start) % LENGTH),
        },
        LoopType::Alternating => {
            let (turn_at, period) = (end - 1, 2 * (LENGTH - 1));
            match repeats {
                _ if k <= turn_at => w(k),
                Some(r) if k > turn_at + r * period => w(k - r * period),
                _ => {
                    let turn = (k - turn_at) % period;
                    if turn < LENGTH {
                        w(turn_at - turn)
                    } else {
                        w(start + turn - (LENGTH - 1))
                    }
                }
            }
        }
        LoopType::Backward => {
            let anchor = end - 1;
            match repeats {
                _ if k <= anchor => w(k),
                Some(r) if k > anchor + r * LENGTH => w(k - r * LENGTH),
                _ => {
                    let m = (k - anchor - 1) % LENGTH;
                    if m < LENGTH - 1 {
                        w(end - 2 - m)
                    } else {
                        w(end - 1)
                    }
                }
            }
        }
    }
}

/// The position past which nothing sounds, or `None` for a loop without end.
fn silent_from(loop_: Option<(LoopType, Option<u32>)>) -> Option<i64> {
    match loop_ {
        None => Some(FRAMES as i64),
        Some((_, None)) => None,
        Some((LoopType::Alternating, Some(r))) => {
            Some(FRAMES as i64 + i64::from(r) * 2 * (LENGTH - 1))
        }
        Some((_, Some(r))) => Some(FRAMES as i64 + i64::from(r) * LENGTH),
    }
}

/// Linear or Catmull-Rom between the frames of `u` around `position`.
fn between(cubic: bool, u: impl Fn(i64) -> f64, position: f64) -> f64 {
    let k = position.floor() as i64;
    let t = position - k as f64;
    if !cubic {
        return u(k) + (u(k + 1) - u(k)) * t;
    }
    let (a, b, c, d) = (u(k - 1), u(k), u(k + 1), u(k + 2));
    b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
}

/// Linear and cubic read the played sequence at every position, seams, turns and the region's
/// ends included, for every loop type, direction and count, and the sinc its frames at whole
/// positions. Before 0 and past the last repeat is silence.
#[test]
fn every_position_reads_the_played_sequence() {
    let sample = ramp();
    let band = sinc(4.0);
    let loops = [
        None,
        Some((LoopType::Forward, None)),
        Some((LoopType::Forward, Some(2))),
        Some((LoopType::Alternating, None)),
        Some((LoopType::Alternating, Some(2))),
        Some((LoopType::Backward, None)),
        Some((LoopType::Backward, Some(2))),
    ];
    for loop_ in loops {
        for direction in [Direction::Forward, Direction::Reverse] {
            let mode = loop_.map_or(LoopMode::NoLoop, |(loop_type, repeats)| {
                LoopMode::Continuous(looped(loop_type, repeats))
            });
            let reader = SampleReader::new(layout(mode, direction));
            for (interpolation, from, step) in [
                (Interpolation::Linear, -3.5, 0.3125),
                (Interpolation::CubicHermite, -3.5, 0.3125),
                (Interpolation::Sinc(&band), -3.0, 1.0),
            ] {
                let frames = (100.0 / step) as usize;
                let positions = path(from, step, frames);
                let (out, missing) =
                    along(&reader, &Planes::mono(&sample), interpolation, &positions);
                assert!(!missing.contains(&true));
                let cubic = matches!(interpolation, Interpolation::CubicHermite);
                for (n, &y) in out[0].iter().enumerate() {
                    let p = from + step * n as f64;
                    let sounds = p >= 0.0 && silent_from(loop_).is_none_or(|end| p < end as f64);
                    let want = if sounds {
                        between(cubic, |k| sequence(direction, loop_, k), p)
                    } else {
                        0.0
                    };
                    assert!(
                        (y - want).abs() <= 1e-9,
                        "{loop_:?} {direction:?} {interpolation:?} at {p}: {y}, not {want}"
                    );
                }
            }
        }
    }
}

/// A crossfaded pass blends its last frames with those one pass back (forward) or mirrored past the
/// loop's end (backward), at the law's gains, read at positions whose taps do not reach across a
/// seam.
#[test]
fn a_crossfaded_loop_reads_the_blend() {
    let sample = ramp();
    let fade = 4;
    for loop_type in [LoopType::Forward, LoopType::Backward] {
        for direction in [Direction::Forward, Direction::Reverse] {
            let looped = looped(loop_type, None)
                .with_crossfade(Crossfade {
                    frames: NonZeroUsize::new(fade).unwrap(),
                    law: FadeLaw::EqualPower,
                })
                .unwrap();
            let reader = SampleReader::new(layout(LoopMode::Continuous(looped), direction));
            let (start, end) = span(direction);
            let forward = loop_type == LoopType::Forward;
            let anchor = if forward { start } else { end - 1 } as f64;
            let length = LENGTH as f64;
            let w = |k| played(direction, k);
            for cubic in [false, true] {
                let interpolation = if cubic {
                    Interpolation::CubicHermite
                } else {
                    Interpolation::Linear
                };
                let positions = path(2.0, 0.3125, 200);
                let (out, _) = along(&reader, &Planes::mono(&sample), interpolation, &positions);
                let mut blended = 0;
                for (n, &y) in out[0].iter().enumerate() {
                    let p = 2.0 + 0.3125 * n as f64;
                    let q = if p >= anchor + length {
                        anchor + (p - anchor) % length
                    } else {
                        p
                    };
                    let seam = |at: f64| (q - at).abs() < 2.0;
                    if seam(anchor) || seam(anchor + length) {
                        continue;
                    }
                    // The pass at `q`, on a ramp: straight on, or downward from the anchor.
                    let pass = |q: f64| {
                        if forward || q < anchor {
                            between(cubic, w, q)
                        } else {
                            between(cubic, w, anchor - (q - anchor))
                        }
                    };
                    let into = q - (anchor + length - fade as f64 - 1.0);
                    let want = if into > 0.0 {
                        blended += 1;
                        let u = into / (fade as f64 + 1.0);
                        let s = u.powi(3) * (6.0 * u * u - 15.0 * u + 10.0);
                        let (out, incoming) = ((s * TAU / 4.0).cos(), (s * TAU / 4.0).sin());
                        let lead_in = if forward {
                            between(cubic, w, q - length)
                        } else {
                            between(cubic, w, 2.0 * anchor + length - q)
                        };
                        out * pass(q) + incoming * lead_in
                    } else {
                        pass(q)
                    };
                    assert!(
                        (y - want).abs() <= 1e-9,
                        "{loop_type:?} {direction:?} cubic {cubic} at {p}: {y}, not {want}"
                    );
                }
                assert!(blended > 20, "{blended}");
            }
        }
    }
}

/// The sinc takes its cutoff from the step to the next position, frame by frame: a tone at 0.35
/// cycles a frame passes where the step is 1 and is at most -80 dB where it is 2, inside one call.
#[test]
fn the_sinc_cutoff_follows_the_local_step() {
    let frequency = 0.35;
    let sample: Vec<f64> = (0..1_024)
        .map(|n| (TAU * frequency * n as f64).sin())
        .collect();
    let reader = SampleReader::new(SampleLayout::new(Samples::new(1_024)).unwrap());
    let band = sinc(4.0);
    let steps: Vec<f64> = (0..200)
        .map(|n| if (n / 20) % 2 == 0 { 1.0 } else { 2.0 })
        .collect();
    let mut at = 100.3;
    let mut positions = vec![counts(at)];
    for step in &steps {
        at += step;
        positions.push(counts(at));
    }
    let (out, _) = along(
        &reader,
        &Planes::mono(&sample),
        Interpolation::Sinc(&band),
        &positions,
    );
    for (n, (&y, &step)) in out[0].iter().zip(&steps).enumerate() {
        let p = positions[n].get() as f64 / ReadPosition::COUNTS_PER_FRAME;
        if step == 1.0 {
            let want = (TAU * frequency * p).sin();
            assert!((y - want).abs() <= 0.012, "frame {n}: {y}, not {want}");
        } else {
            assert!(y.abs() <= 1e-4, "frame {n}: {y} passes");
        }
    }
}

/// No output frame depends on the block it is in, the last frame of a block included.
#[test]
fn blocks_do_not_change_the_output() {
    let sample: Vec<f64> = (0..FRAMES).map(|n| (n as f64 * 0.9).sin()).collect();
    let band = sinc(4.0);
    let reader = SampleReader::new(layout(
        LoopMode::Continuous(looped(LoopType::Forward, None)),
        Direction::Forward,
    ));
    let mut positions = vec![counts(0.0)];
    let mut at = 0.0;
    for n in 0..120 {
        at += 0.5 + 0.03 * n as f64;
        positions.push(counts(at));
    }
    let run = |block: usize| -> Vec<u64> {
        (0..120)
            .step_by(block)
            .flat_map(|from| {
                let to = 120.min(from + block);
                let (out, _) = along(
                    &reader,
                    &Planes::mono(&sample),
                    Interpolation::Sinc(&band),
                    &positions[from..=to],
                );
                out[0].iter().map(|y| y.to_bits()).collect::<Vec<_>>()
            })
            .collect()
    };
    let whole = run(120);
    for block in [1, 7, 64] {
        assert!(run(block) == whole, "blocks of {block}");
    }
}

/// A sample of which `absent` says what is not there. It refuses to be asked for anything outside
/// itself, and counts what it is asked.
struct Holed<'a, M> {
    planes: Planes<'a, f64>,
    absent: M,
    asked: Cell<usize>,
}

impl<'a, M: Fn(usize, usize) -> bool> Holed<'a, M> {
    fn new(planes: Planes<'a, f64>, absent: M) -> Self {
        Self {
            planes,
            absent,
            asked: Cell::new(0),
        }
    }
}

impl<M: Fn(usize, usize) -> bool> FrameAccess for Holed<'_, M> {
    type Sample = f64;

    fn frames(&self) -> Samples {
        self.planes.frames()
    }

    fn channels(&self) -> ChannelCount {
        self.planes.channels()
    }

    fn get(&self, channel: usize, frame: usize) -> Option<f64> {
        assert!(
            channel < self.channels().count() && frame < self.frames().get(),
            "asked for channel {channel} frame {frame}"
        );
        self.asked.set(self.asked.get() + 1);
        (!(self.absent)(channel, frame)).then(|| self.planes.plane(channel)[frame])
    }
}

/// A position before 0 or past the region is silent and nothing is asked for it, so it is not
/// missing; and a tap outside the sample is silence without being asked.
#[test]
fn silence_outside_is_not_missing() {
    let sample = ramp();
    let holed = Holed::new(Planes::mono(&sample), |_, _| true);
    let reader = SampleReader::new(layout(LoopMode::NoLoop, Direction::Forward));
    // Past what a `ReadPosition` counts, by exactly its range.
    let far = PlaybackPosition::new(1 << 64);
    let mut positions = path(-50.0, 0.5, 99);
    positions.truncate(99);
    positions.extend(path(40.0, 0.5, 20));
    positions.push(far);
    positions.push(far);
    let (out, missing) = along(&reader, &holed, Interpolation::CubicHermite, &positions);
    assert!(out[0].iter().all(|&y| y == 0.0), "{out:?}");
    assert!(!missing.contains(&true));
    assert_eq!(holed.asked.get(), 0);

    // Taps past either end of the sample, from positions inside it.
    let holed = Holed::new(Planes::mono(&sample), |_, _| false);
    for position in [0.5, 39.5] {
        let (out, _) = along(
            &reader,
            &holed,
            Interpolation::CubicHermite,
            &path(position, 1.0, 1),
        );
        let want = between(true, |k| played(Direction::Forward, k), position);
        assert!((out[0][0] - want).abs() <= 1e-12);
    }
}

/// Exactly the frames that reach an absent one are silent, in every channel, and missing; the
/// others are read as from the whole sample.
#[test]
fn absent_frames_are_silent_and_counted() {
    let samples: Vec<f64> = ramp().into_iter().chain(ramp()).collect();
    let planes = Planes::new(&samples, ChannelCount::STEREO).unwrap();
    let hole = 20..26;
    for direction in [Direction::Forward, Direction::Reverse] {
        // Only the second channel lacks it.
        let holed = Holed::new(planes, |c, i| c == 1 && hole.contains(&i));
        let reader = SampleReader::new(layout(LoopMode::NoLoop, direction));
        for (interpolation, taps) in [
            (Interpolation::Linear, 0..=1),
            (Interpolation::CubicHermite, -1..=2),
        ] {
            let positions = path(0.0, 0.25, 159);
            let (out, missing) = along(&reader, &holed, interpolation, &positions);
            let (whole, _) = along(&reader, &planes, interpolation, &positions);
            for (n, &lost) in missing.iter().enumerate() {
                let p = 0.25 * n as f64;
                let k = p.floor() as i64;
                let reached = if p.fract() == 0.0 {
                    0..=0
                } else {
                    taps.clone()
                };
                let want = reached.into_iter().any(|j| {
                    let stored = match direction {
                        Direction::Forward => k + j,
                        Direction::Reverse => FRAMES as i64 - 1 - (k + j),
                    };
                    (20..26).contains(&stored)
                });
                assert_eq!(lost, want, "{direction:?} {interpolation:?} at {p}");
                for c in 0..2 {
                    let want = if lost { 0.0 } else { whole[c][n] };
                    assert_eq!(out[c][n], want, "{direction:?} channel {c} at {p}");
                }
            }
        }
    }
}

/// A crossfade's lead-in is asked for too: where it alone is absent, the blended frames are
/// missing and the others are not.
#[test]
fn an_absent_lead_in_is_missing() {
    let sample = ramp();
    let holed = Holed::new(Planes::mono(&sample), |_, i| (16..20).contains(&i));
    let looped = Loop::new(Samples::new(20)..Samples::new(30))
        .unwrap()
        .with_crossfade(Crossfade {
            frames: NonZeroUsize::new(4).unwrap(),
            law: FadeLaw::EqualAmplitude,
        })
        .unwrap();
    let reader = SampleReader::new(layout(LoopMode::Continuous(looped), Direction::Forward));
    // Frames 21 to 29.5: the blend is past 25, and its lead-in is ten frames back.
    let (_, missing) = along(&reader, &holed, Interpolation::Linear, &path(21.0, 0.5, 18));
    for (n, &lost) in missing.iter().enumerate() {
        let p = 21.0 + 0.5 * n as f64;
        assert_eq!(lost, p > 25.0, "at {p}");
    }
}

/// A released reader reads through its loop, and a read along does not move it.
#[test]
fn a_released_key_stays_released() {
    let sample = ramp();
    let mode = LoopMode::UntilRelease(looped(LoopType::Forward, None));
    let mut reader = SampleReader::new(layout(mode, Direction::Forward));
    let positions = path(30.0, 1.0, 8);
    let (round, _) = along(
        &reader,
        &Planes::mono(&sample),
        Interpolation::Linear,
        &positions,
    );
    assert_eq!(
        round[0][0],
        sequence(Direction::Forward, Some((LoopType::Forward, None)), 30)
    );
    reader.release();
    let position = reader.position();
    let (through, _) = along(
        &reader,
        &Planes::mono(&sample),
        Interpolation::Linear,
        &positions,
    );
    assert_eq!(through[0], (31..39).map(f64::from).collect::<Vec<_>>());
    assert_eq!(reader.position(), position);
}

/// A view of another length or width is refused by name and nothing is written.
#[test]
fn a_refused_read_writes_nothing() {
    let sample = ramp();
    let reader = SampleReader::new(layout(LoopMode::NoLoop, Direction::Forward));
    let positions = path(0.0, 1.0, 4);
    let frames = |expected, found| {
        ReadError::Block(BlockMismatch::Frames {
            expected: Samples::new(expected),
            found: Samples::new(found),
        })
    };
    let mut out = [7.0; 4];
    let mut missing = [true; 5];
    let mut try_read = |sample: Planes<'_, f64>, positions, missing: &mut [bool], stereo| {
        let channels = if stereo {
            ChannelCount::STEREO
        } else {
            ChannelCount::MONO
        };
        let mut view = PlanesMut::new(&mut out, channels).unwrap();
        reader.read_along(
            &sample,
            Interpolation::Linear,
            positions,
            &mut view,
            missing,
        )
    };
    assert_eq!(
        try_read(
            Planes::mono(&sample[..39]),
            &positions,
            &mut missing[..4],
            false
        ),
        Err(ReadError::SampleFrames {
            expected: Samples::new(40),
            found: Samples::new(39),
        })
    );
    assert_eq!(
        try_read(
            Planes::mono(&sample),
            &positions[..4],
            &mut missing[..4],
            false
        ),
        Err(frames(5, 4))
    );
    assert_eq!(
        try_read(Planes::mono(&sample), &positions, &mut missing[..5], false),
        Err(frames(4, 5))
    );
    assert_eq!(
        try_read(
            Planes::mono(&sample),
            &positions[..3],
            &mut missing[..2],
            true
        ),
        Err(ReadError::Block(BlockMismatch::Output {
            expected: ChannelCount::MONO,
            found: ChannelCount::STEREO,
        }))
    );
    assert_eq!(out, [7.0; 4]);
    assert!(missing.iter().all(|&m| m));
}
