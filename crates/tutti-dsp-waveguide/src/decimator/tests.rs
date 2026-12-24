use super::*;
use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fixtures::noise;
use tutti_units::{Db, Samples, Tail};

use crate::testing::rings_to;

const FACTORS: [OversamplingFactor; 3] = [
    OversamplingFactor::X2,
    OversamplingFactor::X4,
    OversamplingFactor::X8,
];

/// `frames` output frames of a source that gives `x(n)` at the higher rate's frame `n`.
fn run(d: &mut Decimator<f64>, frames: usize, x: impl Fn(usize) -> f64) -> Vec<f64> {
    let times = d.factor().get();
    (0..frames)
        .map(|frame| {
            let mut n = frame * times;
            d.tick(|| {
                let at = n;
                n += 1;
                x(at)
            })
        })
        .collect()
}

/// An impulse at the start of the higher-rate signal comes out as the linear-phase response of the
/// half-bands, centred on the reported latency: it peaks there, and the frames either side of it
/// are equal in pairs, which they are only if the delay is exactly that whole number of frames.
#[test]
fn the_latency_is_the_delay_of_an_impulse() {
    for factor in FACTORS {
        let mut d = Decimator::<f64>::new(factor);
        let latency = d.latency().get().get();
        let y = run(&mut d, 2 * latency + 8, |n| if n == 0 { 1.0 } else { 0.0 });
        let peak = (0..y.len())
            .max_by(|&a, &b| y[a].abs().total_cmp(&y[b].abs()))
            .unwrap();
        assert_eq!(peak, latency, "{factor:?}");
        for k in 1..=latency {
            assert!(
                (y[latency + k] - y[latency - k]).abs() < 1e-12,
                "{factor:?}: {k} frames off the centre"
            );
        }
    }
}

/// A source of peak 1 signed against the response reaches the gain the tail lowers its floor by,
/// and no source passes it.
#[test]
fn the_gain_is_the_most_a_peak_grows() {
    for factor in FACTORS {
        let times = factor.get();
        let mut d = Decimator::<f64>::new(factor);
        let gain = d.gain().to_amplitude().get();
        let frames = 2 * d.latency().get().get() + 2;
        // The response, a tap a higher-rate frame: an impulse at each phase of a frame.
        let mut h = vec![0.0; frames * times];
        for phase in 0..times {
            d.reset();
            let y = run(&mut d, frames, |n| if n == phase { 1.0 } else { 0.0 });
            for (frame, v) in y.iter().enumerate() {
                if frame * times >= phase {
                    h[frame * times - phase] = *v;
                }
            }
        }
        d.reset();
        // Output frame `m` reads the source frame `n` through `h[m * times - n]`.
        let m = frames - 1;
        let worst = run(&mut d, frames, |n| {
            (m * times).checked_sub(n).map_or(0.0, |k| h[k].signum())
        });
        assert!(
            (worst[m] - gain).abs() < 1e-9,
            "{factor:?}: {} for {gain}",
            worst[m]
        );
        assert!(gain > 1.2, "{factor:?}: the half-bands overshoot, {gain}");
        d.reset();
        let other = noise(frames * times, 7);
        let y = run(&mut d, frames, |n| other[n].signum());
        assert!(y.iter().all(|v| v.abs() <= gain + 1e-12), "{factor:?}");
    }
}

/// A source that goes silent after a number of higher-rate frames gives exactly 0 from the latency
/// and the tail after the frames of the sample rate they make, and not from long before.
#[test]
fn the_tail_covers_the_response_after_the_source_stops() {
    for factor in FACTORS {
        for driven in [2, 7, 64, 129] {
            let mut d = Decimator::<f64>::new(factor);
            let latency = d.latency().get().get();
            let tail = d
                .tail(Tail::Finite(Samples::new(driven)))
                .samples()
                .unwrap()
                .get();
            let y = run(&mut d, latency + tail + 3 * latency, |n| {
                if n < driven { 1.0 } else { 0.0 }
            });
            let last = y.iter().rposition(|&v| v != 0.0).unwrap();
            assert!(last < latency + tail, "{factor:?}, {driven}: {last}");
            // And it is no longer than it needs to be.
            assert!(last + 3 >= latency + tail, "{factor:?}, {driven}: {last}");
        }
    }
}

/// The delay lines are at rest only once silence has emptied them, and then give exactly 0.
#[test]
fn at_rest_is_every_line_empty() {
    for factor in FACTORS {
        let mut d = Decimator::<f64>::new(factor);
        assert!(d.is_at_rest());
        run(&mut d, 40, |_| 0.5);
        let mut frames = 0;
        while !d.is_at_rest() {
            run(&mut d, 1, |_| 0.0);
            frames += 1;
            assert!(frames < 1_000);
        }
        let y = run(&mut d, 200, |_| 0.0);
        assert!(y.iter().all(|&v| v == 0.0), "{factor:?}");
    }
}

#[test]
fn a_frame_allocates_nothing() {
    for factor in FACTORS {
        let mut d = Decimator::<f32>::new(factor);
        assert_no_alloc(|| {
            for _ in 0..200 {
                d.tick(|| 0.25);
            }
            d.reset();
        });
    }
}

#[test]
fn a_drained_tail_covers_what_the_half_bands_still_hold() {
    let floor = Db::new(-200.0);
    for factor in FACTORS {
        let fed = noise(960 * 8, 3);
        let mut d = Decimator::<f64>::new(factor);
        run(&mut d, 960, |n| fed[n]);
        // A source that still gives `source` frames of the loop, and none after.
        for source in [0, 1, 640] {
            let loop_tail = match source {
                0 => Tail::None,
                _ => Tail::Finite(Samples::new(source)),
            };
            let now = d.drained_tail(loop_tail, Amplitude::new(0.0).unwrap());
            let y = run(
                &mut d.clone(),
                4_800,
                |n| if n < source { fed[n] } else { 0.0 },
            );
            let ring = rings_to(&y, 1.0, floor);
            let frames = now.samples().expect("a finite tail").get();
            assert!(ring < frames, "{factor:?}, {source}: {ring} past {frames}");
        }
    }
}

/// Where the loop is under the level for ever, the half-bands' tail is over as soon as nothing they
/// hold is above it: they need not hold exact zeros, which a ring that only falls takes far longer
/// to give.
#[test]
fn a_tail_ends_once_the_half_bands_hold_nothing_above_the_level() {
    let level = Amplitude::new(1e-3).unwrap();
    for factor in FACTORS {
        let mut d = Decimator::<f64>::new(factor);
        run(&mut d, 960, |_| 0.5);
        assert_ne!(d.drained_tail(Tail::None, level), Tail::None, "{factor:?}");
        let mut frames = 0;
        while d.drained_tail(Tail::None, level) != Tail::None {
            let y = run(&mut d, 1, |_| 1e-4);
            assert!(y[0].abs() <= 0.5 * d.gain().to_amplitude().get());
            frames += 1;
            assert!(frames < 1_000, "{factor:?}");
        }
        // From here on the output is under the gain times the level.
        let y = run(&mut d, 200, |_| 1e-3);
        let most = d.gain().to_amplitude().get() * level.get();
        assert!(y.iter().all(|&v| v.abs() <= most), "{factor:?}");
        assert!(!d.is_at_rest());
    }
}
