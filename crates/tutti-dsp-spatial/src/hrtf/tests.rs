use tutti_buffers::PlanesMut;
use tutti_dsp_fixtures::{assert_close, assert_tail_covers, noise, sine};
use tutti_units::{Azimuth, Elevation, Hz};

use super::*;
use tutti_dsp_fixtures::convolve;
use tutti_dsp_fixtures::{channel, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const LEN: usize = 100;
const AZIMUTHS: [f64; 4] = [0.0, 90.0, 180.0, -90.0];

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

/// The responses of the measurement `k` of a horizontal ring: seeded noise that dies away.
fn responses(k: usize) -> [Vec<f64>; 2] {
    let ear = |seed: u64| -> Vec<f64> {
        noise(LEN, seed)
            .iter()
            .enumerate()
            .map(|(n, v)| v * (-(n as f64) / 30.0).exp())
            .collect()
    };
    [ear(100 + k as u64), ear(200 + k as u64)]
}

fn set(partition: usize) -> Arc<HrtfSet<f64>> {
    let irs: Vec<[Vec<f64>; 2]> = (0..4).map(responses).collect();
    let measurements: Vec<HrtfMeasurement<'_, f64>> = AZIMUTHS
        .iter()
        .zip(&irs)
        .map(|(&a, [left, right])| HrtfMeasurement {
            direction: direction(a, 0.0),
            left,
            right,
        })
        .collect();
    Arc::new(HrtfSet::new(&measurements, RATE, RATE, Samples::new(partition)).unwrap())
}

fn render_binaural(renderer: &mut HrtfBinaural<f64>, x: &[f64], cut: usize) -> Vec<f64> {
    render(ChannelCount::MONO, ChannelCount::STEREO, x, cut, |_, b| {
        renderer.process(b).unwrap()
    })
}

/// The blend `Σ w h` of the responses of both ears, by weights over the four measurements.
fn blended(weights: [f64; 4]) -> [Vec<f64>; 2] {
    let mut blend = [vec![0.0; LEN], vec![0.0; LEN]];
    for (k, &w) in weights.iter().enumerate() {
        for (ear, ir) in blend.iter_mut().zip(responses(k)) {
            for (b, v) in ear.iter_mut().zip(ir) {
                *b += w * v;
            }
        }
    }
    blend
}

fn heard(out: &[f64], ear: usize) -> &[f64] {
    channel(out, ChannelCount::STEREO, ear)
}

/// At a measured direction the output is the convolution with that measurement's responses, by the
/// definition of the convolution, for each ear: HRTF convolution against direct convolution.
#[test]
fn at_a_measured_direction_the_output_is_the_direct_convolution_with_its_responses() {
    let set = set(32);
    let x = noise(1000, 1);
    for (k, &azimuth) in AZIMUTHS.iter().enumerate() {
        let mut renderer = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(azimuth, 0.0),
            Samples::new(50),
        )
        .unwrap();
        let out = render_binaural(&mut renderer, &x, 100);
        for (ear, ir) in responses(k).iter().enumerate() {
            assert_close(heard(&out, ear), &convolve(&x, ir), 1e-10);
        }
    }
}

/// Between two measurements the output is the convolution with the blend of their responses, weighted
/// by the direction's coordinates in the pair, scaled to sum to 1. The pair (0, 90 degrees) solves
/// `g1 (1, 0) + g2 (0, 1) = (cos a, sin a)`: `g = (cos a, sin a)`.
#[test]
fn between_measurements_the_output_is_the_convolution_with_the_blended_responses() {
    let set = set(32);
    let x = noise(800, 2);
    for azimuth in [10.0f64, 30.0, 45.0, 80.0] {
        let (g1, g2) = (azimuth.to_radians().cos(), azimuth.to_radians().sin());
        let weights = [g1 / (g1 + g2), g2 / (g1 + g2), 0.0, 0.0];
        let mut renderer = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(azimuth, 0.0),
            Samples::new(50),
        )
        .unwrap();
        let out = render_binaural(&mut renderer, &x, 64);
        for (ear, ir) in blended(weights).iter().enumerate() {
            assert_close(heard(&out, ear), &convolve(&x, ir), 1e-10);
        }
    }
}

/// A source that is raised is heard at its bearing, as the ring of measurements has no height.
#[test]
fn a_ring_of_measurements_hears_a_raised_source_at_its_bearing() {
    let set = set(32);
    let x = noise(400, 3);
    let run = |elevation| {
        let mut renderer = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(30.0, elevation),
            Samples::new(50),
        )
        .unwrap();
        render_binaural(&mut renderer, &x, 400)
    };
    assert_eq!(run(0.0), run(45.0));
}

/// A move glides: frame `i` after the retarget has the weights `from + (to - from) (i + 1) / n`, so the
/// output is `(1 - t) y_a + t y_b` of the two convolutions, `t = (i + 1) / n`, and after the glide it is
/// the new filter's. The vertex that joins the blend was cold, so this is also the history replayed
/// into it: its convolution is the one of the whole signal.
#[test]
fn a_move_glides_between_the_two_filters_and_the_new_vertex_hears_the_whole_signal() {
    let set = set(32);
    let x = noise(900, 4);
    let steps = 100;
    let mut renderer = HrtfBinaural::new(
        Arc::clone(&set),
        RATE,
        direction(0.0, 0.0),
        Samples::new(steps),
    )
    .unwrap();
    let mut out = render_binaural(&mut renderer, &x[..300], 64);
    renderer.retarget(direction(90.0, 0.0));
    // The rest of the signal, from frame 300: the render of the whole stream is `out` then this.
    out.extend(
        render(
            ChannelCount::MONO,
            ChannelCount::STEREO,
            &x[300..],
            64,
            |_, b| renderer.process(b).unwrap(),
        )
        .iter(),
    );
    // `out` holds channels back to back per call: take each call's two channels apart.
    let (first, second) = out.split_at(2 * 300);
    let rest = &second[..2 * 600];
    for (ear, (ia, ib)) in responses(0).iter().zip(responses(1).iter()).enumerate() {
        let (ya, yb) = (convolve(&x, ia), convolve(&x, ib));
        let before = &first[ear * 300..(ear + 1) * 300];
        assert_close(before, &ya[..300], 1e-10);
        let after = &rest[ear * 600..(ear + 1) * 600];
        for i in 0..600 {
            let t = (((i + 1) as f64) / steps as f64).min(1.0);
            let want = (1.0 - t) * ya[300 + i] + t * yb[300 + i];
            assert!(
                (after[i] - want).abs() < 1e-10,
                "ear {ear} frame {}",
                300 + i
            );
        }
    }
}

/// With no move the render is the same bits for any cut of the stream.
#[test]
fn any_cut_renders_the_same_bits() {
    let set = set(16);
    let x = noise(700, 5);
    let run = |cut| {
        let mut renderer = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(120.0, 0.0),
            Samples::new(40),
        )
        .unwrap();
        render_binaural(&mut renderer, &x, cut)
    };
    let whole = run(700);
    for cut in [1, 9, 64, 65, 300] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// Two measurements at plus and minus 30 degrees: nothing behind them or above them is in a base.
fn pair(partition: usize) -> Arc<HrtfSet<f64>> {
    let irs: Vec<[Vec<f64>; 2]> = (0..2).map(responses).collect();
    let measurements: Vec<HrtfMeasurement<'_, f64>> = [30.0, -30.0]
        .iter()
        .zip(&irs)
        .map(|(&a, [left, right])| HrtfMeasurement {
            direction: direction(a, 0.0),
            left,
            right,
        })
        .collect();
    Arc::new(HrtfSet::new(&measurements, RATE, RATE, Samples::new(partition)).unwrap())
}

/// A direction no base contains is the nearest measurement by angle, whether the renderer is built at
/// it or moved to it, and a second move to it changes nothing.
#[test]
fn a_direction_no_base_contains_is_the_nearest_measurement() {
    let set = pair(32);
    let x = noise(400, 6);
    // Behind the pair, 100 degrees from the first and 130 from the second, and the mirror image.
    for (azimuth, nearest) in [(100.0, 0), (-100.0, 1), (170.0, 0), (-170.0, 1)] {
        assert!(set.directions().covered(direction(azimuth, 0.0)).is_none());
        let mut built = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(azimuth, 0.0),
            Samples::new(8),
        )
        .unwrap();
        let out = render_binaural(&mut built, &x, 400);
        let mut moved =
            HrtfBinaural::new(Arc::clone(&set), RATE, direction(0.0, 0.0), Samples::new(8))
                .unwrap();
        moved.retarget(direction(azimuth, 0.0));
        let steps = 8;
        let moved_out = render_binaural(&mut moved, &x, 400);
        let mut twice =
            HrtfBinaural::new(Arc::clone(&set), RATE, direction(0.0, 0.0), Samples::new(8))
                .unwrap();
        twice.retarget(direction(azimuth, 0.0));
        twice.retarget(direction(azimuth, 0.0));
        assert_eq!(render_binaural(&mut twice, &x, 400), moved_out);
        for (ear, ir) in responses(nearest).iter().enumerate() {
            let want = convolve(&x, ir);
            assert_close(heard(&out, ear), &want, 1e-10);
            // The glide has landed after its steps; from then the output is the measurement's.
            assert_close(&heard(&moved_out, ear)[steps..], &want[steps..], 1e-10);
        }
    }
}

/// The output rings for the response's length and is silent after it; there is no latency.
#[test]
fn the_tail_is_the_response_and_there_is_no_latency() {
    let set = set(32);
    let mut renderer = HrtfBinaural::new(
        Arc::clone(&set),
        RATE,
        direction(45.0, 0.0),
        Samples::new(8),
    )
    .unwrap();
    assert_eq!(renderer.latency(), Latency::ZERO);
    let Tail::Finite(tail) = renderer.tail(tutti_units::Db::new(-60.0)) else {
        panic!("a finite tail")
    };
    assert_eq!(tail.get(), LEN - 1);
    let mut x = vec![0.0f64; 600];
    x[0] = 1.0;
    let out = render_binaural(&mut renderer, &x, 100);
    // An impulse at frame 0 rings through frame `tail` (the response's last tap) and no further.
    for ear in 0..2 {
        let ring: Vec<f32> = heard(&out, ear).iter().map(|&v| v as f32).collect();
        assert_tail_covers(
            &format!("ear {ear}"),
            &[1.0],
            tail.get(),
            tutti_dsp_lti::TAIL_FLOOR,
            &[&ring],
        );
        assert!(
            heard(&out, ear)[tail.get() + 1..]
                .iter()
                .all(|v| v.abs() < 1e-12),
            "ear {ear}"
        );
        assert!(
            heard(&out, ear)[tail.get()].abs() > 1e-9,
            "the last tap is the tail's last frame"
        );
    }
    assert!(
        heard(&out, 0)[..4].iter().any(|v| v.abs() > 1e-3),
        "the head of the response is at frame 0"
    );
}

/// `reset` clears the signal and keeps the convolvers' positions: a renderer that ran sound and was
/// reset renders as one that ran as many frames of silence, bit for bit.
#[test]
fn a_reset_renderer_is_one_that_ran_silence() {
    let set = set(32);
    let x = noise(500, 7);
    let mut used = HrtfBinaural::new(
        Arc::clone(&set),
        RATE,
        direction(60.0, 0.0),
        Samples::new(8),
    )
    .unwrap();
    render_binaural(&mut used, &noise(300, 8), 128);
    used.reset();
    let mut silent = HrtfBinaural::new(
        Arc::clone(&set),
        RATE,
        direction(60.0, 0.0),
        Samples::new(8),
    )
    .unwrap();
    render_binaural(&mut silent, &[0.0; 300], 128);
    assert_eq!(
        render_binaural(&mut used, &x, 77),
        render_binaural(&mut silent, &x, 77)
    );
}

/// A block of another width is refused.
#[test]
fn a_wrong_block_is_refused() {
    let set = set(32);
    let mut renderer =
        HrtfBinaural::new(Arc::clone(&set), RATE, direction(0.0, 0.0), Samples::new(8)).unwrap();
    let input = [0.0f64; 16];
    let mut output = [0.0f64; 16];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(renderer.process(&mut block).is_err());
}

/// A set of responses that cannot be rendered is refused by name.
#[test]
fn a_bad_set_is_refused_by_name() {
    let ir = [0.5f32; 8];
    let measured_set = |left: &'static [f32], right: &'static [f32], second: f64| {
        let measurements = [
            HrtfMeasurement {
                direction: direction(0.0, 0.0),
                left: &ir,
                right: &ir,
            },
            HrtfMeasurement {
                direction: direction(second, 0.0),
                left,
                right,
            },
        ];
        HrtfSet::<f32>::new(&measurements, RATE, RATE, Samples::new(8)).map(|_| ())
    };
    assert_eq!(
        measured_set(&[0.0; 7], &[0.0; 8], 90.0),
        Err(HrtfError::Length {
            measurement: 1,
            expected: 8,
            found: 7
        })
    );
    assert_eq!(
        measured_set(&[f32::NAN; 8], &[0.0; 8], 90.0),
        Err(HrtfError::NotFinite { measurement: 1 })
    );
    assert!(matches!(
        measured_set(&[0.0; 8], &[0.0; 8], 0.0),
        Err(HrtfError::Directions(DirectionSetError::Coincident { .. }))
    ));
    let none: [HrtfMeasurement<'_, f32>; 0] = [];
    assert_eq!(
        HrtfSet::<f32>::new(&none, RATE, RATE, Samples::new(8)).map(|_| ()),
        Err(HrtfError::Directions(DirectionSetError::Empty))
    );
    let empty = [HrtfMeasurement {
        direction: direction(0.0, 0.0),
        left: &[] as &[f32],
        right: &[],
    }];
    assert_eq!(
        HrtfSet::<f32>::new(&empty, RATE, RATE, Samples::new(8)).map(|_| ()),
        Err(HrtfError::Empty)
    );
    let one = [HrtfMeasurement {
        direction: direction(0.0, 0.0),
        left: &ir,
        right: &ir,
    }];
    assert!(matches!(
        HrtfSet::<f32>::new(&one, RATE, RATE, Samples::ZERO),
        Err(HrtfError::Convolver(_))
    ));
}

/// A response measured at another rate is read at the new rate: a sine of `f` stays a sine of `f`, a
/// constant stays constant, and the length scales with the rates.
#[test]
fn a_response_is_brought_to_the_rate_it_is_played_at() {
    let from = SampleRate::new(44_100.0).unwrap();
    let frequency = Hz::new(1_000.0);
    let measured = sine(400, frequency, from);
    for to in [
        RATE,
        SampleRate::new(96_000.0).unwrap(),
        SampleRate::new(22_050.0).unwrap(),
    ] {
        let out = resample(&measured, from, to);
        assert_eq!(out.len(), (400.0 * to.get() / from.get()).ceil() as usize);
        let want = sine(out.len(), frequency, to);
        // The window's truncation is at the ends: compare the interior.
        let margin = 40;
        assert_close(
            &out[margin..out.len() - margin],
            &want[margin..out.len() - margin],
            2e-3,
        );
        let flat = resample(&vec![1.0; 400], from, to);
        assert!(
            flat[margin..flat.len() - margin]
                .iter()
                .all(|v| (v - 1.0).abs() < 1e-3)
        );
    }
    assert_eq!(resample(&measured, from, from), measured);
}

/// A set at another rate renders at the new rate: the response is what `resample` makes it.
#[test]
fn a_set_at_another_rate_has_the_resampled_length() {
    let irs = [noise(100, 1), noise(100, 2)];
    let measurements = [
        HrtfMeasurement {
            direction: direction(0.0, 0.0),
            left: &irs[0],
            right: &irs[1],
        },
        HrtfMeasurement {
            direction: direction(90.0, 0.0),
            left: &irs[1],
            right: &irs[0],
        },
    ];
    let set = HrtfSet::<f64>::new(
        &measurements,
        SampleRate::new(44_100.0).unwrap(),
        RATE,
        Samples::new(32),
    )
    .unwrap();
    assert_eq!(set.response_len().get(), 109);
    assert_eq!(set.len(), 2);
}

/// A sphere of measurements: a ring of twelve at the horizon, one above and one below.
const SPHERE: usize = 14;

fn sphere_direction(k: usize) -> Direction {
    match k {
        12 => direction(0.0, 90.0),
        13 => direction(0.0, -90.0),
        _ => direction(30.0 * k as f64, 0.0),
    }
}

fn sphere(partition: usize) -> Arc<HrtfSet<f64>> {
    let irs: Vec<[Vec<f64>; 2]> = (0..SPHERE).map(responses).collect();
    let measurements: Vec<HrtfMeasurement<'_, f64>> = irs
        .iter()
        .enumerate()
        .map(|(k, [left, right])| HrtfMeasurement {
            direction: sphere_direction(k),
            left,
            right,
        })
        .collect();
    Arc::new(HrtfSet::new(&measurements, RATE, RATE, Samples::new(partition)).unwrap())
}

/// The weights of the measurements of `set` at `direction`: the coordinates in its base scaled to sum
/// to 1.
fn weights_at(set: &HrtfSet<f64>, direction: Direction) -> Vec<f64> {
    let solution = set.directions().solve(direction);
    let sum: f64 = solution.weights[..solution.arity].iter().sum();
    let mut weights = vec![0.0; set.len()];
    for (&vertex, &w) in solution
        .vertices
        .iter()
        .zip(&solution.weights[..solution.arity])
    {
        weights[vertex] = w / sum;
    }
    weights
}

/// More measurements than the pool has voices: a walk of moves, some made in the middle of a glide and
/// some to a base that shares no vertex with the last two, renders `y = Σ_k w_k(t) (x * h_k)(t)` at every
/// frame, `w_k` gliding from the weights in force to the base's coordinates in `steps` frames. A vertex
/// that joins is heard from the frame it joins, with no replay of the input.
#[test]
fn a_walk_over_more_measurements_than_voices_is_the_blend_of_their_convolutions() {
    let set = sphere(16);
    assert!(set.len() > 9);
    let steps = 100;
    let x = noise(1500, 40);
    // The frame of each move and its direction: a move inside the glide of the one before it, to a base
    // that shares no vertex with the two before it, has nine measurements with weight.
    let moves = [
        (0, direction(15.0, 40.0)),
        (130, direction(195.0, -40.0)),
        (170, direction(75.0, 60.0)),
        (400, direction(135.0, 30.0)),
        (410, direction(315.0, -50.0)),
        (900, direction(105.0, -65.0)),
        (1000, direction(15.0, 5.0)),
        (1040, direction(255.0, 70.0)),
    ];
    let mut renderer =
        HrtfBinaural::new(Arc::clone(&set), RATE, moves[0].1, Samples::new(steps)).unwrap();
    // The weights the test follows: the glide from `from` to `to`, `since` frames after it began.
    let mut from = weights_at(&set, moves[0].1);
    let mut to = from.clone();
    let mut since = steps;
    let mut want = [vec![0.0; x.len()], vec![0.0; x.len()]];
    let convolved: Vec<[Vec<f64>; 2]> = (0..SPHERE)
        .map(|k| {
            let [left, right] = responses(k);
            [convolve(&x, &left), convolve(&x, &right)]
        })
        .collect();
    let mut out = [Vec::new(), Vec::new()];
    let mut at_frame = 0;
    let mut next_move = 1;
    while at_frame < x.len() {
        if next_move < moves.len() && moves[next_move].0 == at_frame {
            let t = (since as f64 / steps as f64).min(1.0);
            for (f, &o) in from.iter_mut().zip(&to) {
                *f += (o - *f) * t;
            }
            to = weights_at(&set, moves[next_move].1);
            since = 0;
            renderer.retarget(moves[next_move].1);
            next_move += 1;
        }
        let stop = moves.get(next_move).map_or(x.len(), |m| m.0);
        let n = (stop - at_frame).min(64);
        let block = render(
            ChannelCount::MONO,
            ChannelCount::STEREO,
            &x[at_frame..at_frame + n],
            n,
            |_, b| renderer.process(b).unwrap(),
        );
        for ear in 0..2 {
            out[ear].extend_from_slice(&block[ear * n..(ear + 1) * n]);
            for i in 0..n {
                let t = (((since + i + 1) as f64) / steps as f64).min(1.0);
                want[ear][at_frame + i] = (0..SPHERE)
                    .map(|k| (from[k] + (to[k] - from[k]) * t) * convolved[k][ear][at_frame + i])
                    .sum();
            }
        }
        since += n;
        at_frame += n;
    }
    for ear in 0..2 {
        assert_close(&out[ear], &want[ear], 1e-9);
    }
}

/// Moves made faster than the glide pile up fading vertices past the nine voices: the render stays
/// finite, and once the last glide is over the output is the convolution with the blend of the last
/// direction's responses, whatever was dropped on the way.
#[test]
fn moves_faster_than_the_glide_converge_on_the_last_direction() {
    let set = sphere(16);
    let steps = 100;
    let x = noise(1200, 41);
    let mut renderer = HrtfBinaural::new(
        Arc::clone(&set),
        RATE,
        direction(15.0, 40.0),
        Samples::new(steps),
    )
    .unwrap();
    let last = direction(255.0, -30.0);
    let walk = [
        direction(195.0, -40.0),
        direction(75.0, 60.0),
        direction(255.0, -20.0),
        direction(135.0, 30.0),
        direction(315.0, -50.0),
        direction(15.0, 5.0),
        direction(105.0, -65.0),
        last,
    ];
    let mut out = Vec::new();
    for (i, &direction) in walk.iter().enumerate() {
        renderer.retarget(direction);
        let part = &x[i * 40..(i + 1) * 40];
        out.extend(render(
            ChannelCount::MONO,
            ChannelCount::STEREO,
            part,
            40,
            |_, b| renderer.process(b).unwrap(),
        ));
    }
    // The first 320 frames are the walk; the rest is the last direction's blend after its glide.
    assert!(out.iter().all(|v| v.is_finite()));
    let rest = &x[walk.len() * 40..];
    let tail = render(
        ChannelCount::MONO,
        ChannelCount::STEREO,
        rest,
        64,
        |_, b| renderer.process(b).unwrap(),
    );
    let weights = weights_at(&set, last);
    for ear in 0..2 {
        let convolved: Vec<Vec<f64>> = (0..SPHERE)
            .map(|k| convolve(&x, &responses(k)[ear]))
            .collect();
        let want: Vec<f64> = (0..x.len())
            .map(|n| (0..SPHERE).map(|k| weights[k] * convolved[k][n]).sum())
            .collect();
        let got = channel(&tail, ChannelCount::STEREO, ear);
        // After the last glide (100 frames after the last move at frame 320).
        let skip = steps;
        assert_close(&got[skip..], &want[walk.len() * 40 + skip..], 1e-9);
    }
}

/// How many directions the large set holds: the order of a measured database (the sets of 440 to 2818
/// directions the `DirectionSet` docs name).
const LARGE: usize = 400;

/// `LARGE` directions spread over the sphere on a spiral of equal-area bands and the golden angle.
fn large_direction(k: usize) -> Direction {
    let golden = core::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let z = 1.0 - (2 * k + 1) as f64 / LARGE as f64;
    let azimuth = (k as f64 * golden).to_degrees();
    direction(
        (azimuth + 180.0).rem_euclid(360.0) - 180.0,
        z.asin().to_degrees(),
    )
}

/// The directions the large set is probed at, between its measurements.
fn probes(n: usize) -> Vec<Direction> {
    (0..n)
        .map(|k| {
            let u = (k as f64 * 0.618_033_988_749_895).fract();
            let v = (k as f64 * 0.754_877_666_246_693).fract();
            direction(360.0 * u - 180.0, (2.0 * v - 1.0).asin().to_degrees())
        })
        .collect()
}

/// The set of `LARGE` measurements whose response at index `k` is `ir(k)`, for both ears.
fn large(ir: impl Fn(usize) -> [Vec<f64>; 2]) -> Arc<HrtfSet<f64>> {
    let irs: Vec<[Vec<f64>; 2]> = (0..LARGE).map(ir).collect();
    let measurements: Vec<HrtfMeasurement<'_, f64>> = irs
        .iter()
        .enumerate()
        .map(|(k, [left, right])| HrtfMeasurement {
            direction: large_direction(k),
            left,
            right,
        })
        .collect();
    Arc::new(HrtfSet::new(&measurements, RATE, RATE, Samples::new(16)).unwrap())
}

fn noisy(k: usize) -> [Vec<f64>; 2] {
    [noise(40, 1000 + k as u64), noise(40, 5000 + k as u64)]
}

/// A set of several hundred measurements renders each measured direction as the direct convolution with
/// that measurement's responses, each ear.
#[test]
fn a_large_set_at_a_measured_direction_is_the_direct_convolution_with_its_responses() {
    let set = large(noisy);
    let x = noise(500, 7);
    for k in (0..LARGE).step_by(37) {
        let mut renderer =
            HrtfBinaural::new(Arc::clone(&set), RATE, large_direction(k), Samples::new(50))
                .unwrap();
        let out = render_binaural(&mut renderer, &x, 100);
        for (ear, ir) in noisy(k).iter().enumerate() {
            assert_close(heard(&out, ear), &convolve(&x, ir), 1e-10);
        }
    }
}

/// Between measurements of a large set the output is the direct convolution with the blend of the
/// responses of the base's vertices, weighted by the coordinates scaled to sum to 1; several
/// directions, and a move between them lands on each as a new renderer does.
#[test]
fn a_large_set_between_measurements_is_the_direct_convolution_with_the_blended_responses() {
    let set = large(noisy);
    let x = noise(500, 8);
    let mut renderer =
        HrtfBinaural::new(Arc::clone(&set), RATE, large_direction(0), Samples::new(30)).unwrap();
    for direction in probes(12) {
        let solution = set.directions().solve(direction);
        let sum: f64 = solution.weights[..solution.arity].iter().sum();
        let mut blend = [vec![0.0; 40], vec![0.0; 40]];
        for (&vertex, &w) in solution
            .vertices
            .iter()
            .zip(&solution.weights)
            .take(solution.arity)
        {
            for (ear, ir) in blend.iter_mut().zip(noisy(vertex)) {
                for (b, v) in ear.iter_mut().zip(ir) {
                    *b += w / sum * v;
                }
            }
        }
        renderer.retarget(direction);
        renderer.jump_to_target();
        renderer.reset();
        let out = render_binaural(&mut renderer, &x, 100);
        for (ear, ir) in blend.iter().enumerate() {
            assert_close(heard(&out, ear), &convolve(&x, ir), 1e-10);
        }
    }
}

/// The weights of a large set blend the measurements that surround the source, found without the
/// solver: responses that are the measurement's own unit vector (its coordinates as the first three
/// taps) blend to a vector whose direction is the source's, with a length near 1 (the vertices are a
/// few degrees from it) and the same from every direction probed.
#[test]
fn a_large_sets_blend_of_the_unit_vectors_points_at_the_source() {
    let set = large(|k| {
        let d = large_direction(k);
        let (a, e) = (d.azimuth.to_radians().get(), d.elevation.to_radians().get());
        let mut ir = vec![0.0; 40];
        ir[..3].copy_from_slice(&[e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]);
        [ir.clone(), ir]
    });
    let mut impulse = vec![0.0; 64];
    impulse[0] = 1.0;
    let mut renderer =
        HrtfBinaural::new(Arc::clone(&set), RATE, large_direction(0), Samples::new(30)).unwrap();
    for direction in probes(300) {
        renderer.retarget(direction);
        renderer.jump_to_target();
        renderer.reset();
        let out = render_binaural(&mut renderer, &impulse, 64);
        let got = [heard(&out, 0)[0], heard(&out, 0)[1], heard(&out, 0)[2]];
        let (a, e) = (
            direction.azimuth.to_radians().get(),
            direction.elevation.to_radians().get(),
        );
        let want = [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()];
        let length = (got[0] * got[0] + got[1] * got[1] + got[2] * got[2]).sqrt();
        assert!(
            length > 0.98 && length <= 1.0 + 1e-12,
            "{direction:?}: {length}"
        );
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g / length - w).abs() < 1e-9,
                "{direction:?}: {got:?} against {want:?}"
            );
        }
    }
}

/// A NaN or an infinity in the input passes through the convolvers and leaves them
/// `ir_len + 2 * partition` frames after the last one, and after a reset nothing of them remains.
#[test]
fn a_nan_in_the_input_leaves_the_renderer_within_the_documented_frames() {
    let partition = 32;
    let set = set(partition);
    let hit = 10;
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = noise(600, 12);
        x[hit] = poison;
        let mut renderer = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(30.0, 0.0),
            Samples::new(50),
        )
        .unwrap();
        let out = render_binaural(&mut renderer, &x, 64);
        let bound = hit + LEN + 2 * partition;
        for ear in 0..2 {
            let ear = heard(&out, ear);
            assert!(!ear[hit].is_finite(), "the frame that carried it");
            assert!(
                ear.iter().skip(bound).all(|v| v.is_finite()),
                "{poison}: a non-finite sample after frame {bound}"
            );
            // The poison is in the output for a while, not only at its own frame.
            assert!(ear[hit + 1..hit + LEN / 2].iter().any(|v| !v.is_finite()));
        }
        // After a reset the renderer is as one that ran silence as long: nothing of the poison
        // remains.
        renderer.reset();
        let y = noise(300, 13);
        let after = render_binaural(&mut renderer, &y, 64);
        let mut silent = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(30.0, 0.0),
            Samples::new(50),
        )
        .unwrap();
        render_binaural(&mut silent, &[0.0; 600], 64);
        assert_eq!(after, render_binaural(&mut silent, &y, 64));
    }
}

/// A direction whose azimuth is NaN or infinite is the front, in `new` and in `retarget`, and nothing
/// latches: a later finite direction renders finite and ends on its filter.
#[test]
fn a_direction_that_is_not_finite_is_the_front() {
    let set = set(32);
    let x = noise(400, 14);
    for azimuth in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let run = |first: Direction| {
            let mut built =
                HrtfBinaural::new(Arc::clone(&set), RATE, first, Samples::new(50)).unwrap();
            let mut renderer = HrtfBinaural::new(
                Arc::clone(&set),
                RATE,
                direction(180.0, 0.0),
                Samples::new(50),
            )
            .unwrap();
            renderer.retarget(first);
            (
                render_binaural(&mut built, &x, 64),
                render_binaural(&mut renderer, &x, 64),
            )
        };
        assert_eq!(
            run(direction(azimuth, 0.0)),
            run(direction(0.0, 0.0)),
            "azimuth {azimuth}"
        );
        let mut renderer = HrtfBinaural::new(
            Arc::clone(&set),
            RATE,
            direction(0.0, 0.0),
            Samples::new(50),
        )
        .unwrap();
        renderer.retarget(direction(azimuth, 0.0));
        renderer.retarget(direction(90.0, 0.0));
        let out = render_binaural(&mut renderer, &x, 64);
        assert!(out.iter().all(|v| v.is_finite()), "azimuth {azimuth}");
        for (ear, ir) in responses(1).iter().enumerate() {
            let want = convolve(&x, ir);
            assert_close(&heard(&out, ear)[100..], &want[100..], 1e-9);
        }
    }
}

/// The f32 renderer is the direct convolution of the f32-rounded response, within `len` roundings.
#[test]
fn the_f32_renderer_matches_the_direct_convolution_of_its_responses() {
    let irs: Vec<[Vec<f32>; 2]> = (0..4)
        .map(|k| responses(k).map(|ear| ear.iter().map(|&v| v as f32).collect()))
        .collect();
    let measurements: Vec<HrtfMeasurement<'_, f32>> = AZIMUTHS
        .iter()
        .zip(&irs)
        .map(|(&a, [left, right])| HrtfMeasurement {
            direction: direction(a, 0.0),
            left,
            right,
        })
        .collect();
    let set = Arc::new(HrtfSet::<f32>::new(&measurements, RATE, RATE, Samples::new(32)).unwrap());
    let x: Vec<f32> = noise(700, 21).iter().map(|&v| v as f32).collect();
    let mut renderer = HrtfBinaural::new(
        Arc::clone(&set),
        RATE,
        direction(90.0, 0.0),
        Samples::new(50),
    )
    .unwrap();
    let out = render(ChannelCount::MONO, ChannelCount::STEREO, &x, 64, |_, b| {
        renderer.process(b).unwrap()
    });
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    for (ear, ir) in irs[1].iter().enumerate() {
        let ir64: Vec<f64> = ir.iter().map(|&v| f64::from(v)).collect();
        let want: Vec<f32> = convolve(&x64, &ir64).iter().map(|&v| v as f32).collect();
        assert_close(
            channel(&out, ChannelCount::STEREO, ear),
            &want,
            LEN as f64 * 1.2e-7,
        );
    }
}

/// A ring of four measurements whose responses are `len` frames.
fn long_set(len: usize, partition: usize) -> Arc<HrtfSet<f64>> {
    let irs: Vec<[Vec<f64>; 2]> = (0..4)
        .map(|k| [noise(len, 300 + k), noise(len, 400 + k)])
        .collect();
    let measurements: Vec<HrtfMeasurement<'_, f64>> = AZIMUTHS
        .iter()
        .zip(&irs)
        .map(|(&a, [left, right])| HrtfMeasurement {
            direction: direction(a, 0.0),
            left,
            right,
        })
        .collect();
    Arc::new(HrtfSet::new(&measurements, RATE, RATE, Samples::new(partition)).unwrap())
}

/// `advance(n)`, whole or in two calls, is `n` frames of silence, bit for bit: with responses many
/// partitions long, from a reset renderer and a ringing one, and with the gap ending inside a
/// glide or past it.
#[test]
fn advance_is_the_silent_frames_it_stands_for() {
    let bits = |y: Vec<f64>| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (len, partition) in [(100, 8), (1000, 8), (1000, 64), (1000, 74)] {
        let set = long_set(len, partition);
        for n in [1, 7, 8, 9, 17, 61, 1000, (1 << 20) + 7] {
            // The longest gap once: running it through short partitions takes too long.
            if n > 1 << 20 && partition != 64 {
                continue;
            }
            for reset in [false, true] {
                let mut ran = HrtfBinaural::new(
                    Arc::clone(&set),
                    RATE,
                    direction(60.0, 0.0),
                    Samples::new(100),
                )
                .unwrap();
                render_binaural(&mut ran, &noise(211, 8), 17);
                ran.retarget(direction(-135.0, 0.0));
                // The glide is 40 frames in when the gap starts.
                render_binaural(&mut ran, &noise(40, 9), 17);
                if reset {
                    ran.reset();
                }
                let mut skipped = [None, Some(n / 3)].map(|split| {
                    let mut renderer = HrtfBinaural::new(
                        Arc::clone(&set),
                        RATE,
                        direction(60.0, 0.0),
                        Samples::new(100),
                    )
                    .unwrap();
                    render_binaural(&mut renderer, &noise(211, 8), 17);
                    renderer.retarget(direction(-135.0, 0.0));
                    render_binaural(&mut renderer, &noise(40, 9), 17);
                    if reset {
                        renderer.reset();
                    }
                    if let Some(first) = split {
                        renderer.advance(Samples::new(first));
                        renderer.advance(Samples::new(n - first));
                    } else {
                        renderer.advance(Samples::new(n));
                    }
                    renderer
                });
                render_binaural(&mut ran, &vec![0.0; n], 4096);
                // A move made straight after the gap starts from the weights the gap ends on.
                ran.retarget(direction(20.0, 0.0));
                let x = noise(len + 2 * partition + 150, 10);
                let want = bits(render_binaural(&mut ran, &x, 17));
                for renderer in &mut skipped {
                    renderer.retarget(direction(20.0, 0.0));
                    assert_eq!(
                        bits(render_binaural(renderer, &x, 17)),
                        want,
                        "{len} taps, partition {partition}, gap {n}, reset {reset}"
                    );
                }
            }
        }
    }
}

/// A count no loop over frames or partitions could finish: the test is that the calls return.
#[test]
fn advance_over_any_count_returns() {
    let mut renderer = HrtfBinaural::new(
        long_set(100, 1),
        RATE,
        direction(60.0, 0.0),
        Samples::new(100),
    )
    .unwrap();
    renderer.advance(Samples::new(usize::MAX));
    renderer.retarget(direction(-60.0, 0.0));
    render_binaural(&mut renderer, &noise(33, 8), 17);
    renderer.advance(Samples::new(usize::MAX));
}

/// Once the glide has arrived, the weights are those `jump_to_target` sets, bit for bit: by running
/// to the arrival, and by `advance` across it.
#[test]
fn an_arrived_glide_is_the_jumped_one_bit_for_bit() {
    let steps = 16;
    let set = set(32);
    let x = noise(128, 3);
    let after = |renderer: &mut HrtfBinaural<f64>, silent: usize| {
        if silent > 0 {
            render_binaural(renderer, &vec![0.0; silent], 7);
        }
        let out = render_binaural(renderer, &x, 128);
        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    // Mostly within one pair of the ring, where both its weights move and neither is zero.
    let azimuths = [3.0, 81.0, 7.0, 63.0, 12.0, 88.0, 1.0, 130.0, -50.0, 70.0];
    for pair in azimuths.windows(2) {
        let moving = || {
            let mut r = HrtfBinaural::new(
                Arc::clone(&set),
                RATE,
                direction(pair[0], 0.0),
                Samples::new(steps),
            )
            .unwrap();
            r.retarget(direction(pair[1], 0.0));
            r
        };
        let jumped = || {
            let mut r = moving();
            r.jump_to_target();
            r
        };

        let got = after(&mut moving(), 0);
        let want = after(&mut jumped(), 0);
        for (got, want) in got.chunks(128).zip(want.chunks(128)) {
            assert_eq!(got[steps - 1..], want[steps - 1..], "{pair:?}");
        }
        for skipped in [steps - 1, steps, steps + 5] {
            let want = after(&mut jumped(), skipped);
            assert_eq!(after(&mut moving(), skipped), want, "{pair:?} {skipped}");
            let mut skip = moving();
            skip.advance(Samples::new(skipped));
            assert_eq!(after(&mut skip, 0), want, "{pair:?} {skipped}");
        }
    }
}

/// A renderer at another rate than the set's is refused by name, and one at the set's rate, brought
/// there from the measured one, is built.
#[test]
fn a_renderer_at_another_rate_than_the_sets_is_refused() {
    let other = SampleRate::new(44_100.0).unwrap();
    let new = |set: &Arc<HrtfSet<f64>>, rate| {
        HrtfBinaural::new(Arc::clone(set), rate, direction(0.0, 0.0), Samples::new(8)).map(|_| ())
    };
    let built_at = set(8);
    assert_eq!(built_at.sample_rate(), RATE);
    assert_eq!(
        new(&built_at, other),
        Err(HrtfRateMismatch {
            set: RATE,
            renderer: other
        })
    );
    assert_eq!(new(&built_at, RATE), Ok(()));
}
