use tutti_units::{ReadPosition, Samples};

use super::*;
use crate::{DelayLine, InterpolationMode};

const CUBIC: InterpolationMode = InterpolationMode::CubicHermite;

/// `frames` frames and `sixteenths` sixteenths of one.
fn at(frames: u64, sixteenths: u64) -> ReadPosition {
    ReadPosition::new((frames << 32) + (sixteenths << 28))
}

fn frames(n: usize) -> Samples {
    Samples::new(n)
}

/// The delays, in sixteenths of a frame, that a search over periodic trajectories found to make a
/// plain cubic loop grow fastest at each feedback: they swap between two fractions every frame.
const WORST: [(f64, &[u64]); 4] = [
    (0.85, &[120, 72]),
    (0.99, &[119, 70, 118, 70, 118, 71, 117, 71]),
    (0.85, &[376, 392]),
    (0.99, &[392, 376]),
];

/// The delay of frame `n` of a periodic trajectory of sixteenths.
fn of(trajectory: &[u64], n: usize) -> ReadPosition {
    ReadPosition::new(trajectory[n % trajectory.len()] << 28)
}

/// A loud start and then `rest` frames of silence.
fn burst(n: usize) -> f64 {
    match n {
        0..64 => [1.0, -0.7, 0.9, 1.0, -1.0, 0.3, -0.9, 0.8][n % 8],
        _ => 0.0,
    }
}

/// A plain cubic loop grows in silence through each of these trajectories; a feedback line's every
/// frame stays within its input and `p` of the peak of the `T` frames before it, `p = min(5 g / 4,
/// (3 + g) / 4)`, `T` the longest delay and 1288 frames, the invariant of the ring-out's proof.
#[test]
fn a_loop_through_its_worst_trajectories_does_not_grow() {
    for (gain, trajectory) in WORST {
        let reach = 32 + 1288;
        let p = f64::min(1.25 * gain, (3.0 + gain) / 4.0);
        let mut plain = DelayLine::<f64>::new(frames(32));
        let mut line = FeedbackLine::<f64>::new(frames(32), CUBIC);
        let mut v: Vec<f64> = Vec::new();
        let (mut grown, mut kept, mut early) = (0.0f64, 0.0f64, 0.0f64);
        for n in 0..6_000 {
            let d = of(trajectory, n);
            let y = plain.tick(burst(n), d, gain, CUBIC);
            let z = line.tick(burst(n), d, gain);
            v.push(line.read(ReadPosition::ZERO));
            let before = v[n.saturating_sub(reach)..n]
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(
                v[n].abs() <= burst(n).abs() + p * before + 1e-12,
                "{gain} at {n}: {} past {p} of {before}",
                v[n]
            );
            assert!(z.abs() <= 1.25 / (1.0 - p), "{gain} at {n}: {z}");
            if n < 500 {
                early = early.max(z.abs());
            }
            if n >= 5_500 {
                grown = grown.max(y.abs());
                kept = kept.max(z.abs());
            }
        }
        assert!(
            grown > 1e6,
            "{gain} {trajectory:?}: the plain loop, {grown}"
        );
        assert!(kept <= early, "{gain} {trajectory:?}: {early} then {kept}");
    }
}

/// Where no value can pass the limit the line is the plain loop, bit for bit, through the same delays:
/// a cubic read at 0.75 and under, a linear and a nearest read at any feedback. At 0.99 a cubic loop
/// differs.
#[test]
fn up_to_the_feedback_where_it_can_act_the_line_is_the_plain_loop() {
    let run = |mode, gain| {
        let mut plain = DelayLine::<f64>::new(frames(32));
        let mut line = FeedbackLine::<f64>::new(frames(32), mode);
        let mut same = true;
        for (n, (_, trajectory)) in (0..2_000).zip(WORST.iter().cycle()) {
            let d = of(trajectory, n);
            let y = plain.tick(burst(n), d, gain, mode);
            same &= line.tick(burst(n), d, gain).to_bits() == y.to_bits();
        }
        same
    };
    assert!(run(CUBIC, 0.75));
    assert!(!run(CUBIC, 0.99));
    assert!(run(InterpolationMode::Linear, 0.99));
    assert!(run(InterpolationMode::Nearest, 0.99));
}

/// A line holding zeros but for a crest half-way between `age` and `age + 1` frames back, `-1 1 1
/// -1`, which a cubic read answers 1.25, and a frame of 2 at `loud` frames back.
fn crest(capacity: usize, age: usize, loud: usize) -> FeedbackLine<f64> {
    let mut line = FeedbackLine::new(frames(capacity), CUBIC);
    let oldest = loud.max(age + 2);
    for back in (0..=oldest).rev() {
        let x = if back == loud {
            2.0
        } else if back == age || back == age + 1 {
            1.0
        } else if back + 1 == age || back == age + 2 {
            -1.0
        } else {
            0.0
        };
        line.push(x);
    }
    line
}

/// The limit at feedback `g` is `(3 + g) / (4 g)` of the largest frame of a window that holds the
/// 1024 frames either side of the read and nothing 1288 frames past it: a crest of 1.25 over frames
/// of 1 is fed back as that, and as itself where a frame of 2 is within the window.
#[test]
fn the_limit_is_the_peak_of_a_window_around_the_read() {
    let g: f64 = 0.99;
    let limit = (3.0 + g) / (4.0 * g);
    // The loop reads a frame nearer than its delay, so a delay of `age + 1.5` taps the crest.
    for age in [1_300usize, 1_411, 1_537, 1_800] {
        let fed = |loud: usize| crest(4_000, age, loud).loop_tap(at(age as u64 + 1, 8), g);
        for near in [age - 1_024, age - 300, age + 300, age + 1_024] {
            assert_eq!(fed(near), 1.25, "{age}: a loud frame at {near}");
        }
        for far in [age - 1_290, age + 1_290] {
            assert!(
                (fed(far) - limit).abs() < 1e-12,
                "{age}: at {far}, {}",
                fed(far)
            );
        }
    }
}

/// A line that comes to rest, or is reset, forgets the peaks of what it stored: it then limits as a
/// new line does.
#[test]
fn a_line_at_rest_has_forgotten_its_peaks() {
    let g: f64 = 0.99;
    let limit = (3.0 + g) / (4.0 * g);
    let fed = |line: &mut FeedbackLine<f64>| {
        for x in [-1.0, 1.0, 1.0, -1.0] {
            line.push(x);
        }
        line.loop_tap(at(2, 8), g)
    };
    let loud = || {
        let mut line = FeedbackLine::<f64>::new(frames(8), CUBIC);
        line.push(2.0);
        line
    };
    let mut ringing = loud();
    assert_eq!(fed(&mut ringing), 1.25);
    let mut rested = loud();
    for _ in 0..16 {
        rested.push(0.0);
    }
    assert!(rested.is_at_rest());
    assert!((fed(&mut rested) - limit).abs() < 1e-12);
    let mut reset = loud();
    reset.reset();
    assert!((fed(&mut reset) - limit).abs() < 1e-12);
}
