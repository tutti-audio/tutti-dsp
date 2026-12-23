use tutti_dsp_fixtures::{assert_close, assert_tail_covers, noise, sine, tail_stimuli};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use tutti_dsp_fixtures::render;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;
const C: f64 = 343.0;

fn metres(r: f64) -> Metres {
    Metres::new(r).unwrap()
}

/// The path length that is `frames` whole frames of delay at 48 kHz and 343 m/s.
fn whole(frames: usize) -> f64 {
    C * frames as f64 / RATE.get()
}

fn fresh_distance(design: &DistanceDesign) -> Distance<f64> {
    Distance::new(ChannelCount::MONO, RATE, design).unwrap()
}

fn at_rest(design: &DistanceDesign, r: f64) -> Distance<f64> {
    let mut distance = fresh_distance(design);
    distance.retarget(metres(r));
    distance.jump_to_target();
    distance
}

fn run(distance: &mut Distance<f64>, input: &[f64], cut: usize) -> Vec<f64> {
    render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        input,
        cut,
        |_, b| distance.process(b).unwrap(),
    )
}

/// An impulse arrives `r / c` seconds later, which is `n` whole frames for `r = c n / fs`, at the
/// gain `r_ref / max(r, r_ref)`, and nowhere else.
#[test]
fn an_impulse_arrives_after_the_distance_over_the_speed_at_the_inverse_distance_level() {
    let design = DistanceDesign::new(metres(100.0));
    for n in [1usize, 100, 480, 4800] {
        let r = whole(n);
        let mut distance = at_rest(&design, r);
        let mut input = vec![0.0; n + 200];
        input[0] = 1.0;
        let out = run(&mut distance, &input, 128);
        let gain = 1.0 / r.max(1.0);
        for (i, y) in out.iter().enumerate() {
            let want = if i == n { gain } else { 0.0 };
            assert!(
                (y - want).abs() < 1e-9,
                "n {n} frame {i}: {y} against {want}"
            );
        }
    }
}

/// The level is `r_ref / max(r, r_ref)`: 6 dB for every doubling beyond the reference, and 1 inside
/// it, whatever the reference is.
#[test]
fn the_level_follows_the_inverse_distance_law_beyond_the_reference() {
    for reference in [1.0, 2.5] {
        let design = DistanceDesign {
            reference: ReferenceDistance::new(reference).unwrap(),
            ..DistanceDesign::new(metres(100.0))
        };
        let mut previous: Option<f64> = None;
        for r in [
            0.1,
            reference,
            2.0 * reference,
            4.0 * reference,
            8.0 * reference,
        ] {
            let mut distance = at_rest(&design, r);
            let out = run(&mut distance, &vec![1.0; 3000], 3000);
            let level = out[2999];
            assert!(
                (level - reference / r.max(reference)).abs() < 1e-12,
                "{r}: {level}"
            );
            if let Some(near) = previous.filter(|_| r > reference) {
                assert!((near / level - 2.0).abs() < 1e-9, "6 dB a doubling at {r}");
            }
            previous = Some(level);
        }
    }
}

/// The distance saturates at the design's farthest.
#[test]
fn a_source_beyond_the_farthest_is_heard_at_it() {
    let design = DistanceDesign::new(metres(10.0));
    let mut far = at_rest(&design, 1000.0);
    let mut edge = at_rest(&design, 10.0);
    let input = noise(2000, 3);
    assert_eq!(run(&mut far, &input, 500), run(&mut edge, &input, 500));
}

/// The first frequency of a sine out of `distance` when it moves its path length at `u` metres a
/// second from `start` metres, retargeted every `block` frames, read between two frames.
fn doppler_ratio(u: f64, slew: f64, start: f64, from: usize, to: usize) -> f64 {
    const BLOCK: usize = 64;
    let design = DistanceDesign {
        glide: Samples::new(BLOCK),
        slew,
        ..DistanceDesign::new(metres(400.0))
    };
    let mut distance = at_rest(&design, start);
    let frames = to + BLOCK;
    let f = 1000.0;
    let input = sine(frames, Hz::new(f), RATE);
    let mut out = Vec::new();
    for (b, block) in input.chunks(BLOCK).enumerate() {
        let r = start + u * ((b + 1) * BLOCK) as f64 / RATE.get();
        distance.retarget(metres(r.max(0.0)));
        out.extend(render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            block,
            BLOCK,
            |_, b| distance.process(b).unwrap(),
        ));
    }
    // The upward zero crossings, each placed between its two frames.
    let crossings: Vec<f64> = (from..to)
        .filter(|&n| out[n] < 0.0 && out[n + 1] >= 0.0)
        .map(|n| n as f64 + (-out[n]) / (out[n + 1] - out[n]))
        .collect();
    let cycles = (crossings.len() - 1) as f64;
    let span = crossings[crossings.len() - 1] - crossings[0];
    cycles / span * RATE.get() / f
}

/// A source receding at `v` plays at `c / (c + v)` of its pitch and one approaching at `c / (c - v)`
/// (PASP, "Doppler Effect"): the path of the sound that arrives grows at `u = v c / (c + v)` and
/// shrinks at `u = v c / (c - v)`.
#[test]
fn the_doppler_pitch_of_a_moving_source_is_c_over_c_plus_or_minus_v() {
    for v in [5.0, 20.0, 35.0] {
        let receding = doppler_ratio(v * C / (C + v), DELAY_SLEW, 100.0, 30_000, 46_000);
        assert!(
            (receding / (C / (C + v)) - 1.0).abs() < 2e-3,
            "receding at {v}: {receding}"
        );
        let approaching = doppler_ratio(-v * C / (C - v), DELAY_SLEW, 150.0, 30_000, 46_000);
        assert!(
            (approaching / (C / (C - v)) - 1.0).abs() < 2e-3,
            "approaching at {v}: {approaching}"
        );
    }
}

/// A flyby faster than the default slew (about 43 m/s) needs its own: at 150 m/s approaching, a slew
/// of 1 gives `c / (c - v)`.
#[test]
fn a_faster_source_needs_its_own_slew() {
    let v = 150.0;
    let u = -v * C / (C - v);
    assert!(
        u.abs() / C > DELAY_SLEW,
        "the flyby is past the default slew"
    );
    let ratio = doppler_ratio(u, 1.0, 60.0, 5000, 10_500);
    assert!((ratio / (C / (C - v)) - 1.0).abs() < 3e-3, "{ratio}");
}

/// With the default slew a faster source is followed at the slew: the pitch is clamped to `1 + slew`.
#[test]
fn the_default_slew_holds_the_pitch_bend_to_one_plus_the_slew() {
    let v = 150.0;
    let u = -v * C / (C - v);
    let ratio = doppler_ratio(u, DELAY_SLEW, 150.0, 20_000, 40_000);
    assert!((ratio / (1.0 + DELAY_SLEW) - 1.0).abs() < 4e-3, "{ratio}");
}

/// A distance sent once, moving, renders the same bits for any cut of the stream.
#[test]
fn a_moving_distance_renders_the_same_bits_for_any_cut() {
    let design = DistanceDesign {
        air_cutoff: Some(Hz::new(8000.0)),
        ..DistanceDesign::new(metres(100.0))
    };
    let input = noise(6000, 11);
    let run_cut = |cut: usize| {
        let mut distance = at_rest(&design, 2.0);
        distance.retarget(metres(40.0));
        run(&mut distance, &input, cut)
    };
    let whole = run_cut(6000);
    for cut in [1, 7, 64, 1000] {
        assert_eq!(run_cut(cut), whole, "cut {cut}");
    }
}

/// With absorption the steady response is the one-pole's: at distance `r` the cutoff is
/// `fc r_ref / r`, the pole `exp(-2 pi fc / fs)` and the gain at `w` is `(1 - a) / |1 - a e^{-jw}|`,
/// times the level `r_ref / r`.
#[test]
fn air_absorption_is_a_one_pole_whose_cutoff_falls_with_the_distance() {
    for reference in [1.0, 2.0] {
        let design = DistanceDesign {
            reference: ReferenceDistance::new(reference).unwrap(),
            air_cutoff: Some(Hz::new(8575.0)),
            ..DistanceDesign::new(metres(100.0))
        };
        // 1200 whole frames of delay, so the read is exact and the figures are the one-pole's alone.
        let r = whole(1200);
        let cutoff = 8575.0 * reference / r;
        let a = (-core::f64::consts::TAU * cutoff / RATE.get()).exp();
        for f in [500.0, 2000.0, 8000.0] {
            let w = core::f64::consts::TAU * f / RATE.get();
            let pole = (1.0 - a) / ((1.0 - a * w.cos()).powi(2) + (a * w.sin()).powi(2)).sqrt();
            let level = reference / r;
            let mut distance = at_rest(&design, r);
            let out = run(&mut distance, &sine(8000, Hz::new(f), RATE), 8000);
            // The last 2400 frames hold a whole number of periods of each frequency.
            let rms = (out[5600..].iter().map(|y| y * y).sum::<f64>() / 2400.0).sqrt();
            let amplitude = rms * core::f64::consts::SQRT_2;
            assert!(
                (amplitude / (pole * level) - 1.0).abs() < 1e-3,
                "reference {reference}, {f} Hz: {amplitude} against {}",
                pole * level
            );
        }
    }
}

/// Absorption keeps the DC gain at the level law's: the air removes highs, not the body.
#[test]
fn the_air_leaves_dc_at_the_inverse_distance_level() {
    let design = DistanceDesign {
        air_cutoff: Some(Hz::new(4000.0)),
        ..DistanceDesign::new(metres(100.0))
    };
    let mut distance = at_rest(&design, 12.0);
    let out = run(&mut distance, &vec![1.0; 8000], 8000);
    assert!((out[7999] - 1.0 / 12.0).abs() < 1e-9);
}

/// The tail covers the ring-out of the delay and the air, for the distance it is aimed at.
#[test]
fn the_tail_covers_the_ring_out() {
    let design = DistanceDesign {
        air_cutoff: Some(Hz::new(3000.0)),
        ..DistanceDesign::new(metres(100.0))
    };
    for (what, input) in tail_stimuli(500) {
        for r in [0.5, 3.0, 40.0] {
            let mut distance = Distance::<f32>::new(ChannelCount::MONO, RATE, &design).unwrap();
            distance.retarget(metres(r));
            distance.jump_to_target();
            let Tail::Finite(tail) = distance.tail(TAIL_FLOOR) else {
                panic!("a finite tail")
            };
            let frames = input.len() + tail.get() + 2000;
            let mut padded = input.clone();
            padded.resize(frames, 0.0);
            let out = render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                &padded,
                256,
                |_, b| distance.process(b).unwrap(),
            );
            assert_tail_covers(
                &format!("{what} at {r} m"),
                &input,
                tail.get(),
                TAIL_FLOOR,
                &[&out],
            );
        }
    }
    for r in [0.5, 3.0, 40.0] {
        let run = |x: &[f32]| {
            let mut distance = Distance::<f32>::new(ChannelCount::MONO, RATE, &design).unwrap();
            distance.retarget(metres(r));
            distance.jump_to_target();
            vec![render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                256,
                |_, b| distance.process(b).unwrap(),
            )]
        };
        let mut at_rest = Distance::<f32>::new(ChannelCount::MONO, RATE, &design).unwrap();
        at_rest.retarget(metres(r));
        at_rest.jump_to_target();
        let Tail::Finite(tail) = at_rest.tail(TAIL_FLOOR) else {
            panic!("a finite tail")
        };
        let h = run(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1)).remove(0);
        tutti_dsp_fixtures::assert_tail_covers_worst_input(
            &format!("at {r} m"),
            &[&h],
            tail.get(),
            TAIL_FLOOR,
            tail.get(),
            run,
        );
    }
}

/// The tail to a floor covers the ring-out down to that floor: at -120 dB, as the nodes ask, as at -60,
/// and a lower floor never gives a shorter tail.
#[test]
fn the_tail_covers_the_ring_out_to_the_floor_asked() {
    let design = DistanceDesign {
        air_cutoff: Some(Hz::new(3000.0)),
        ..DistanceDesign::new(metres(100.0))
    };
    for floor in [Db::new(-40.0), TAIL_FLOOR, Db::new(-120.0)] {
        for (what, input) in tail_stimuli(500) {
            for r in [0.5, 40.0] {
                let mut distance = Distance::<f32>::new(ChannelCount::MONO, RATE, &design).unwrap();
                distance.retarget(metres(r));
                distance.jump_to_target();
                let Tail::Finite(tail) = distance.tail(floor) else {
                    panic!("a finite tail")
                };
                let mut padded = input.clone();
                padded.resize(input.len() + tail.get() + 2000, 0.0);
                let out = render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &padded,
                    256,
                    |_, b| distance.process(b).unwrap(),
                );
                assert_tail_covers(
                    &format!("{what} at {r} m, {} dB", floor.get()),
                    &input,
                    tail.get(),
                    floor,
                    &[&out],
                );
            }
        }
    }
    let distance = at_rest(&design, 10.0);
    let tail = |floor| distance.tail(floor).samples().unwrap().get();
    assert!(tail(Db::new(-120.0)) > tail(TAIL_FLOOR));
    assert!(tail(TAIL_FLOOR) > tail(Db::new(-40.0)));
    // Without air the tail is the delay and the read, exact in frames, whatever the floor.
    let dry = at_rest(&DistanceDesign::new(metres(100.0)), whole(480));
    for floor in [Db::new(-40.0), Db::new(-120.0)] {
        assert_eq!(dry.tail(floor), Tail::Finite(Samples::new(480 + SPREAD)));
    }
}

/// The distance has arrived at rest, after a jump and after a retarget to the target it has; a move
/// takes the longer of the glide and the frames the slew allows, and the distance has arrived on
/// the frame the move ends, not before and not after, whatever the cut of the stream.
#[test]
fn the_distance_says_when_it_has_arrived() {
    let design = DistanceDesign {
        glide: Samples::new(64),
        slew: 0.5,
        ..DistanceDesign::new(metres(300.0))
    };
    let mut distance = fresh_distance(&design);
    assert!(distance.is_arrived());
    distance.retarget(metres(1.0));
    assert!(distance.is_arrived(), "a retarget to where it is");
    let mut distance = at_rest(&design, 1.0);
    assert!(distance.is_arrived());
    // Glide-bound: 1 m to 2 m needs 140 frames of delay, 280 at a slew of 0.5, more than the 64.
    // Slew-bound and glide-bound moves, each as many frames as the delay needs at the slew or the glide.
    for (to, expected) in [
        (1.1, 64),
        (2.0, (((2.0 - 1.0) / C * 48_000.0) / 0.5f64).ceil() as usize),
        (
            100.0,
            (((100.0 - 1.0) / C * 48_000.0) / 0.5f64).ceil() as usize,
        ),
    ] {
        for cut in [1, 7, 64, 500] {
            let mut distance = at_rest(&design, 1.0);
            distance.retarget(metres(to));
            assert!(!distance.is_arrived(), "to {to}");
            let input = vec![0.0; expected + 200];
            let mut frames = 0;
            while frames < expected {
                let n = cut.min(expected - frames);
                run(&mut distance, &input[..n], n);
                frames += n;
                assert_eq!(
                    distance.is_arrived(),
                    frames >= expected,
                    "to {to} after {frames}"
                );
            }
            // Retargeting to the same target again leaves it arrived.
            distance.retarget(metres(to));
            assert!(distance.is_arrived());
        }
    }
    distance.retarget(metres(50.0));
    assert!(!distance.is_arrived());
    distance.jump_to_target();
    assert!(distance.is_arrived());
}

/// The tail is the delay and the air's ring for the distance asked, so a farther source rings longer.
#[test]
fn the_tail_grows_with_the_distance() {
    let design = DistanceDesign::new(metres(100.0));
    let distance = fresh_distance(&design);
    let tail = |r| {
        distance
            .tail_at(metres(r), TAIL_FLOOR)
            .samples()
            .unwrap()
            .get()
    };
    // No air_cutoff: the delay and the two frames of a linear read.
    assert_eq!(tail(whole(480)), 480 + SPREAD);
    assert!(tail(40.0) > tail(3.0));
}

/// A NaN in a block is dropped with the block that wrote it: the next block starts from silence, as a
/// fresh source does. Without the air it is passed on; the air's one-pole keeps its last finite value.
#[test]
fn a_nan_is_dropped_with_the_block_that_wrote_it() {
    for air_cutoff in [None, Some(Hz::new(5000.0))] {
        let design = DistanceDesign {
            air_cutoff,
            ..DistanceDesign::new(metres(50.0))
        };
        let mut distance = at_rest(&design, 0.5);
        let mut fresh = at_rest(&design, 0.5);
        let mut bad = vec![0.25; 256];
        bad[10] = f64::NAN;
        let out = run(&mut distance, &bad, 256);
        assert_eq!(out.iter().any(|y| y.is_nan()), air_cutoff.is_none());
        let silence = vec![0.0; 512];
        assert_eq!(
            run(&mut distance, &silence, 512),
            run(&mut fresh, &silence, 512)
        );
    }
}

/// A block of another width is refused and the distance does not move.
#[test]
fn a_wrong_block_is_refused_before_anything_moves() {
    let design = DistanceDesign::new(metres(100.0));
    let mut distance = at_rest(&design, 1.0);
    distance.retarget(metres(50.0));
    let before = distance.tail(TAIL_FLOOR);
    let mut stereo = vec![0.0; 2 * 64];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&[0.0; 2 * 64], ChannelCount::STEREO).unwrap(),
        tutti_buffers::PlanesMut::new(&mut stereo, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(distance.process(&mut block).is_err());
    assert_eq!(distance.tail(TAIL_FLOOR), before);
}

/// A slew that cannot move a delay is refused at construction by name.
#[test]
fn a_slew_that_is_not_above_zero_is_refused() {
    for slew in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let design = DistanceDesign {
            slew,
            ..DistanceDesign::new(metres(10.0))
        };
        let err = Distance::<f32>::new(ChannelCount::MONO, RATE, &design).unwrap_err();
        assert!(matches!(err, DistanceError::Slew(_)));
    }
}

/// Channels are independent copies of one source at one distance.
#[test]
fn every_channel_is_the_same_source() {
    let design = DistanceDesign::new(metres(100.0));
    let mut stereo = Distance::<f64>::new(ChannelCount::STEREO, RATE, &design).unwrap();
    stereo.retarget(metres(7.0));
    stereo.jump_to_target();
    let one = noise(1500, 5);
    let input: Vec<f64> = one.iter().chain(&one).copied().collect();
    let out = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &input,
        300,
        |_, b| stereo.process(b).unwrap(),
    );
    let mut mono = at_rest(&design, 7.0);
    let want = run(&mut mono, &one, 300);
    assert_close(&out[..1500], &want, 0.0);
    assert_close(&out[1500..], &want, 0.0);
}

#[test]
fn a_reference_distance_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: ReferenceDistance::new,
        get: ReferenceDistance::get,
        valid: &[0.001, 0.5, 1.0, 100.0],
        invalid: &[
            0.0,
            0.0009,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// A farthest distance whose delay does not fit the longest line is refused by name, with the frames
/// it needs and the line's capacity.
#[test]
fn a_farthest_distance_longer_than_the_longest_line_is_refused() {
    let design = DistanceDesign::new(metres(2_000_000.0));
    let err = Distance::<f32>::new(ChannelCount::MONO, RATE, &design).unwrap_err();
    // 2e6 m at 343 m/s is 5830.9 s, which is 279 884 337 frames at 48 kHz, plus the line's one.
    let frames = (2_000_000.0 / C * RATE.get()).ceil() as usize + 1;
    assert_eq!(
        err,
        DistanceError::TooLong {
            frames,
            capacity: MAX_CAPACITY
        }
    );
    assert!(frames > MAX_CAPACITY.get());
    // A line that fits is built, as far as the cap: about 120 km at 48 kHz.
    let fits = DistanceDesign::new(metres(100_000.0));
    assert!(Distance::<f32>::new(ChannelCount::MONO, RATE, &fits).is_ok());
}

/// While the distance moves the tail is the one of the farther of where it is and where it goes: with
/// the move just begun that is where it was, not the target.
#[test]
fn the_tail_while_moving_is_the_one_of_the_distance_it_moves_from() {
    let design = DistanceDesign {
        air_cutoff: Some(Hz::new(3000.0)),
        ..DistanceDesign::new(metres(100.0))
    };
    let mut distance = at_rest(&design, 40.0);
    distance.retarget(metres(0.5));
    assert_eq!(
        distance.tail(TAIL_FLOOR),
        distance.tail_at(metres(40.0), TAIL_FLOOR)
    );
    assert_ne!(
        distance.tail(TAIL_FLOOR),
        distance.tail_at(metres(0.5), TAIL_FLOOR)
    );
    // The other way: moving out, the tail is the target's.
    let mut distance = at_rest(&design, 0.5);
    distance.retarget(metres(40.0));
    assert_eq!(
        distance.tail(TAIL_FLOOR),
        distance.tail_at(metres(40.0), TAIL_FLOOR)
    );
}

/// A distance sent again before every block is the target already set: the glide keeps going and
/// lands, where a restart each block would never arrive.
#[test]
fn a_distance_sent_again_every_block_lands() {
    let design = DistanceDesign {
        glide: Samples::new(64),
        ..DistanceDesign::new(metres(100.0))
    };
    let mut distance = at_rest(&design, 1.0);
    // 0.2 m is 28 frames of delay, which the slew spreads over 224 frames: a move that lands in 1024.
    let target = 1.2;
    let out = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &vec![1.0; 1024],
        16,
        |_, b| {
            distance.retarget(metres(target));
            distance.process(b).unwrap();
        },
    );
    // At rest at the target the level is 1 / target.
    assert!((out[1023] - 1.0 / target).abs() < 1e-9, "{}", out[1023]);
}

/// `advance` on a source at rest is a run of silence, bit for bit, wherever in the move it ends.
#[test]
fn advance_matches_rendering_silence_along_the_move() {
    let design = DistanceDesign::new(metres(100.0));
    let x = noise(1_024, 3);
    for skipped in [0usize, 1, 7, 100, 479, 480, 481, 20_000] {
        let mut ran = at_rest(&design, 1.0);
        ran.retarget(metres(3.0));
        let mut skip = ran.clone();
        run(&mut ran, &vec![0.0; skipped], 100);
        skip.advance(Samples::new(skipped));
        assert_eq!(skip.is_arrived(), ran.is_arrived(), "{skipped}");
        assert_eq!(run(&mut skip, &x, 61), run(&mut ran, &x, 61), "{skipped}");
    }
}
