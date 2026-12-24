//! The point envelope's figures: the level of each segment along its shape, the sustain, the
//! repeat, and new points taken mid-segment. Each is a closed form of the authored times, in
//! frames at a kilohertz.

use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use tutti_dsp_interpolation::{Curvature, Decades, Exponent, Law};
use tutti_units::{Bipolar, SampleRate, Samples, Seconds};

use super::*;

const RATE: f64 = 1_000.0;

fn rate() -> SampleRate {
    SampleRate::new(RATE).unwrap()
}

fn point<S>(frames: f64, level: f64, shape: S) -> EnvelopePoint<S> {
    EnvelopePoint {
        time: Seconds::new(frames / RATE),
        level: Bipolar::new(level).unwrap(),
        shape,
    }
}

fn line(frames: f64, level: f64) -> EnvelopePoint<Law> {
    point(frames, level, Law::Linear)
}

fn points<S>(points: &[EnvelopePoint<S>]) -> EnvelopePoints<'_, S> {
    EnvelopePoints {
        points,
        sustain: None,
        repeat: None,
    }
}

fn sustained(points: &[EnvelopePoint<Law>], sustain: usize) -> EnvelopePoints<'_, Law> {
    EnvelopePoints {
        points,
        sustain: Some(sustain),
        repeat: None,
    }
}

fn started<S: SegmentShape>(given: EnvelopePoints<'_, S>) -> PointEnvelope<S> {
    let mut envelope = PointEnvelope::new(8, rate());
    envelope.start(given).unwrap();
    envelope
}

fn levels<S: SegmentShape>(envelope: &mut PointEnvelope<S>, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    envelope.process(&mut out);
    out
}

fn close(got: &[f64], want: &[f64], case: &str) {
    assert_eq!(got.len(), want.len());
    for (n, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-12, "{case}: frame {n} is {g}, not {w}");
    }
}

/// Each segment moves from the level before to its point's level along its own shape, over its own
/// time: `a + (b - a) g(n / N)`, with a negative level reached like any other.
#[test]
fn each_segment_follows_its_shape_between_its_levels() {
    let laws = [
        Law::Linear,
        Law::PowerIn(Exponent::new(3.0).unwrap()),
        Law::Exp(Curvature::new(-5.0).unwrap()),
        Law::Smootherstep,
        Law::Logarithmic(Decades::new(2.4).unwrap()),
        Law::Hold,
    ];
    for first in laws {
        for second in laws {
            let given = [point(40.0, 1.0, first), point(25.0, -0.5, second)];
            let mut envelope = started(points(&given));
            let got = levels(&mut envelope, 75);
            let want: Vec<f64> = (0..75)
                .map(|n| {
                    let n = f64::from(n);
                    if n < 40.0 {
                        first.eval_in(n / 40.0)
                    } else if n < 65.0 {
                        1.0 + (-1.5) * second.eval_in((n - 40.0) / 25.0)
                    } else {
                        -0.5
                    }
                })
                .collect();
            close(&got, &want, "shapes");
            assert!(envelope.is_finished());
            assert_eq!(envelope.stage(), PointStage::Finished);
        }
    }
}

/// A shape of the caller's own, such as a table: the segment ends at the point's level whatever
/// the table says, and a level past the range is limited.
#[test]
fn a_table_shapes_a_segment() {
    #[derive(Clone, Copy, PartialEq)]
    struct Table(&'static [f64; 3]);
    impl SegmentShape for Table {
        fn at(self, progress: f64) -> f64 {
            let x = progress * 2.0;
            let i = (x as usize).min(1);
            self.0[i] + (self.0[i + 1] - self.0[i]) * (x - i as f64)
        }
    }
    static TABLE: [f64; 3] = [0.0, 1.5, 0.5];
    let mut envelope = started(points(&[point(10.0, 0.8, Table(&TABLE))]));
    let got = levels(&mut envelope, 12);
    let want = [
        0.0, 0.24, 0.48, 0.72, 0.96, 1.0, 1.0, 0.88, 0.72, 0.56, 0.8, 0.8,
    ];
    close(&got, &want, "table");
}

/// The envelope rests at its sustain point until the release, which goes on to the segment after
/// it; released on the way there, it goes on from the level it is at.
#[test]
fn a_sustain_point_rests_until_the_release() {
    let given = [line(10.0, 1.0), line(10.0, 0.5), line(20.0, 0.0)];
    let mut envelope = started(sustained(&given, 1));
    envelope.advance(Samples::new(500));
    assert_eq!(envelope.stage(), PointStage::Sustain(1));
    assert_eq!(envelope.level().get(), 0.5);
    envelope.release();
    assert_eq!(envelope.stage(), PointStage::Moving(2));
    let got = levels(&mut envelope, 24);
    let want: Vec<f64> = (0..24)
        .map(|n| 0.5 * (1.0 - f64::from(n) / 20.0).max(0.0))
        .collect();
    close(&got, &want, "after release");
    assert!(envelope.is_finished());

    // Released 4 frames into the first segment, at 0.4: down to 0 over the whole 20 frames.
    let mut envelope = started(sustained(&given, 1));
    envelope.advance(Samples::new(4));
    envelope.release();
    let got = levels(&mut envelope, 5);
    let want: Vec<f64> = (0..5).map(|n| 0.4 * (1.0 - f64::from(n) / 20.0)).collect();
    close(&got, &want, "early release");

    // With no sustain point a release changes nothing.
    let mut envelope = started(points(&given));
    envelope.advance(Samples::new(5));
    envelope.release();
    assert_eq!(envelope.stage(), PointStage::Moving(0));
}

/// A repeat goes round the segments after `from` up to the sustain point, from the level it is at,
/// a set number of times and then rests; or for as long as the key is down.
#[test]
fn a_repeat_goes_round_before_the_sustain_point() {
    let given = [
        line(4.0, 1.0),
        line(2.0, 0.0),
        line(4.0, 0.5),
        line(2.0, 0.0),
    ];
    let segment = |from: f64, to: f64, n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| from + (to - from) * i as f64 / n as f64)
            .collect()
    };
    let round = [segment(0.5, 0.0, 2), segment(0.0, 0.5, 4)].concat();
    let repeat = |times| EnvelopePoints {
        points: &given,
        sustain: Some(2),
        repeat: Some(PointRepeat {
            from: 0,
            times: NonZeroU32::new(times),
        }),
    };
    for times in [1u32, 3] {
        let mut envelope = started(repeat(times));
        let mut want = [
            segment(0.0, 1.0, 4),
            segment(1.0, 0.0, 2),
            segment(0.0, 0.5, 4),
        ]
        .concat();
        for _ in 0..times {
            want.extend_from_slice(&round);
        }
        want.extend([0.5; 7]);
        close(&levels(&mut envelope, want.len()), &want, "counted");
        assert_eq!(envelope.stage(), PointStage::Sustain(2), "{times}");
    }
    // Without a count it goes round until the release.
    let mut envelope = started(repeat(0));
    envelope.advance(Samples::new(10 + 6 * 100 + 3));
    assert_eq!(envelope.stage(), PointStage::Moving(2));
    assert_eq!(envelope.level().get(), 0.125);
    envelope.release();
    let got = levels(&mut envelope, 3);
    close(&got, &[0.125, 0.0625, 0.0], "released in a repeat");
    assert!(envelope.is_finished());
}

/// A retrigger starts the points again from the current level.
#[test]
fn a_retrigger_starts_from_the_current_level() {
    let given = [line(10.0, 1.0), line(10.0, 0.0)];
    let mut envelope = started(points(&given));
    envelope.advance(Samples::new(15));
    envelope.retrigger();
    let got = levels(&mut envelope, 3);
    close(&got, &[0.5, 0.55, 0.6], "retrigger");
}

/// A segment of no time takes no frame, and a repeat of no time is not taken.
#[test]
fn a_segment_of_no_time_takes_no_frame() {
    let given = [line(0.0, 0.75), line(0.0, 0.25), line(4.0, 1.0)];
    let mut envelope = started(points(&given));
    close(&levels(&mut envelope, 3), &[0.25, 0.4375, 0.625], "zero");
    let none = [line(2.0, 0.5), line(0.0, 0.5)];
    let mut envelope = started(EnvelopePoints {
        points: &none,
        sustain: Some(1),
        repeat: Some(PointRepeat {
            from: 0,
            times: None,
        }),
    });
    envelope.advance(Samples::new(1_000_000));
    assert_eq!(envelope.stage(), PointStage::Sustain(1));
}

/// New points do not move the level: a new time keeps the fraction of the way, a new level runs on
/// from where it is over the time left, and a resting level moves over 5 ms.
#[test]
fn new_points_are_taken_without_a_step() {
    let given = [line(100.0, 1.0), line(100.0, 0.0)];
    let mut envelope = started(points(&given));
    envelope.advance(Samples::new(25));
    // Twice the time: a quarter along still.
    let slower = [line(200.0, 1.0), line(100.0, 0.0)];
    envelope.retarget(points(&slower)).unwrap();
    assert_eq!(envelope.level().get(), 0.25);
    let got = levels(&mut envelope, 3);
    close(&got, &[0.25, 0.255, 0.26], "new time");
    // A new level: from 0.265 to 0.53 over the three quarters of 200 frames that were left.
    envelope
        .retarget(points(&[line(200.0, 0.53), line(100.0, 0.0)]))
        .unwrap();
    let left = (1.0 - 0.265) * 200.0;
    let before = envelope.level().get();
    assert!((before - 0.265).abs() < 1e-12);
    envelope.advance(Samples::new(1));
    let step = envelope.level().get() - before;
    assert!((step - (0.53 - 0.265) / left).abs() < 1e-12, "{step}");

    // At rest the level moves to the new one over 5 ms.
    let mut envelope = started(sustained(&given, 0));
    envelope.advance(Samples::new(200));
    envelope
        .retarget(sustained(&[line(100.0, 0.5), line(100.0, 0.0)], 0))
        .unwrap();
    let got = levels(&mut envelope, 7);
    close(&got, &[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.5], "rest");
    assert_eq!(envelope.stage(), PointStage::Sustain(0));
}

/// A change too sudden for its time left takes the 5 ms glide, never more than 2 in 10 frames,
/// and an equal set of points changes nothing.
#[test]
fn no_retarget_moves_faster_than_the_glide() {
    let given = [line(100.0, 1.0), line(100.0, 0.0)];
    let mut envelope = started(points(&given));
    envelope.advance(Samples::new(99));
    envelope
        .retarget(points(&[line(100.0, -1.0), line(100.0, 0.0)]))
        .unwrap();
    let mut last = envelope.level().get();
    for _ in 0..30 {
        envelope.advance(Samples::new(1));
        let level = envelope.level().get();
        assert!(
            (level - last).abs() <= 1.0 / 5.0 + 1e-12,
            "{last} to {level}"
        );
        last = level;
    }
    // Sent again during the glide they caused, the same points do not restart it.
    let steep = [point(100.0, -1.0, Law::Smootherstep), line(100.0, 0.0)];
    let mut once = started(points(&given));
    let mut again = started(points(&given));
    for envelope in [&mut once, &mut again] {
        envelope.advance(Samples::new(99));
        envelope.retarget(points(&steep)).unwrap();
    }
    for n in 0..30 {
        again.retarget(points(&steep)).unwrap();
        assert_eq!(again.level(), once.level(), "frame {n}");
        once.advance(Samples::new(1));
        again.advance(Samples::new(1));
    }
    let mut same = started(points(&given));
    let mut plain = started(points(&given));
    same.advance(Samples::new(37));
    plain.advance(Samples::new(37));
    same.retarget(points(&given)).unwrap();
    assert_eq!(levels(&mut same, 100), levels(&mut plain, 100));
}

/// A segment of a fractional length ends between two frames, and the next starts from there.
#[test]
fn a_fractional_segment_hands_its_remainder_on() {
    let given = [line(2.5, 1.0), line(2.5, 0.0)];
    let mut envelope = started(points(&given));
    close(
        &levels(&mut envelope, 7),
        &[0.0, 0.4, 0.8, 0.8, 0.4, 0.0, 0.0],
        "fraction",
    );
}

/// Cut into any calls, the same frames read the same levels, bit for bit.
#[test]
fn chunks_do_not_change_the_levels() {
    let given = [
        point(3.7, 1.0, Law::Smootherstep),
        line(2.3, 0.1),
        line(5.5, 0.6),
        line(7.9, 0.0),
    ];
    let repeated = EnvelopePoints {
        points: &given,
        sustain: Some(2),
        repeat: Some(PointRepeat {
            from: 0,
            times: NonZeroU32::new(5),
        }),
    };
    let mut whole = started(repeated);
    let want = levels(&mut whole, 120);
    for chunk in [1usize, 3, 7, 50] {
        let mut envelope = started(repeated);
        let mut n = 0;
        while n < want.len() {
            assert_eq!(envelope.level().get(), want[n], "chunk {chunk} at {n}");
            envelope.advance(Samples::new(chunk));
            n += chunk;
        }
    }
}

/// A list of points that cannot run is refused, and changes nothing.
#[test]
fn a_refused_list_changes_nothing() {
    let given = [line(10.0, 1.0), line(10.0, 0.0)];
    let mut envelope: PointEnvelope = PointEnvelope::new(2, rate());
    assert_eq!(envelope.start(points::<Law>(&[])), Err(PointError::Empty));
    assert!(envelope.is_finished());
    envelope.retrigger();
    assert_eq!(envelope.level().get(), 0.0);
    envelope.start(points(&given)).unwrap();
    envelope.advance(Samples::new(5));
    let three = [line(1.0, 1.0); 3];
    assert_eq!(
        envelope.retarget(points(&three)),
        Err(PointError::TooMany {
            points: 3,
            capacity: 2
        })
    );
    assert_eq!(
        envelope.retarget(sustained(&given, 2)),
        Err(PointError::SustainPastPoints {
            sustain: 2,
            points: 2
        })
    );
    for (sustain, from) in [(None, 0), (Some(1), 1)] {
        assert_eq!(
            envelope.retarget(EnvelopePoints {
                points: &given,
                sustain,
                repeat: Some(PointRepeat { from, times: None }),
            }),
            Err(PointError::RepeatNotBeforeSustain { from })
        );
    }
    assert_eq!(envelope.level().get(), 0.5);
    assert_eq!(envelope.stage(), PointStage::Moving(0));
}

/// A shape that is a number of the caller's table, read through the `_by` methods, at every place
/// the envelope reads a level: the segments, a release, a retrigger and new points.
///
/// Curve 0 is `[0, 0.75, 1]` and curve 1 `[0, 0.25, 1]`, read by straight lines between entries,
/// so halfway along a segment is three quarters and a quarter of its way.
#[test]
fn a_curve_of_the_callers_table_shapes_every_reading() {
    let tables: Vec<[f64; 3]> = vec![[0.0, 0.75, 1.0], [0.0, 0.25, 1.0]];
    let read = |curve: usize, progress: f64| {
        let x = progress * 2.0;
        let i = (x as usize).min(1);
        let table = tables[curve];
        table[i] + (table[i + 1] - table[i]) * (x - i as f64)
    };
    let given = [point(10.0, 0.8, 0_usize), point(10.0, 0.0, 1_usize)];
    let sustained = EnvelopePoints {
        points: &given,
        sustain: Some(0),
        repeat: None,
    };
    let start = || {
        let mut envelope = PointEnvelope::new(8, rate());
        envelope.start(sustained).unwrap();
        envelope
    };

    let mut envelope = start();
    let mut got = vec![0.0f64; 11];
    envelope.process_by(&mut got, read);
    let want = [
        0.0, 0.12, 0.24, 0.36, 0.48, 0.6, 0.64, 0.68, 0.72, 0.76, 0.8,
    ];
    close(&got, &want, "rise");

    // Released halfway up, at 0.6, it falls along curve 1: a quarter of the way at halfway.
    let mut envelope = start();
    envelope.advance(Samples::new(5));
    envelope.release_by(read);
    envelope.advance(Samples::new(5));
    close(&[envelope.level_by(read).get()], &[0.45], "release");

    // Retriggered there, it rises from 0.45 to 0.8 along curve 0.
    envelope.retrigger_by(read);
    envelope.advance(Samples::new(5));
    close(&[envelope.level_by(read).get()], &[0.7125], "retrigger");

    // Halfway up, at 0.6, the point's level moves to 0.2: what is left of the time runs from there.
    let mut envelope = start();
    envelope.advance(Samples::new(5));
    let moved = [point(10.0, 0.2, 0_usize), given[1]];
    envelope
        .retarget_by(
            EnvelopePoints {
                points: &moved,
                ..sustained
            },
            read,
        )
        .unwrap();
    close(&[envelope.level_by(read).get()], &[0.6], "retarget");
    envelope.advance(Samples::new(5));
    close(&[envelope.level_by(read).get()], &[0.2], "retargeted");

    // At rest, a new level is glided to from the level the shape left.
    let mut envelope = start();
    envelope.advance(Samples::new(100));
    let rest = [point(10.0, 0.5, 0_usize), given[1]];
    envelope
        .retarget_by(
            EnvelopePoints {
                points: &rest,
                ..sustained
            },
            read,
        )
        .unwrap();
    close(&[envelope.level_by(read).get()], &[0.8], "glide");
    envelope.advance(Samples::new(5));
    close(&[envelope.level_by(read).get()], &[0.5], "glided");
}
