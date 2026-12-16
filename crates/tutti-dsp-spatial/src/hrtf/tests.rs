use tutti_buffers::PlanesMut;
use tutti_dsp_fixtures::{assert_close, noise, sine};
use tutti_units::{Azimuth, Elevation, Hz};

use super::*;
use crate::testing::{channel, direct, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const LEN: usize = 100;
const AZIMUTHS: [f64; 4] = [0.0, 90.0, 180.0, -90.0];

fn at(azimuth: f64, elevation: f64) -> Direction {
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
            direction: at(a, 0.0),
            left,
            right,
        })
        .collect();
    Arc::new(HrtfSet::new(&measurements, RATE, RATE, Samples::new(partition)).unwrap())
}

fn render_binaural(renderer: &mut HrtfBinaural<f64>, x: &[f64], cut: usize) -> Vec<f64> {
    render(ChannelCount::MONO, ChannelCount::STEREO, x, cut, |b| {
        renderer.process(b)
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
        let mut renderer = HrtfBinaural::new(&set, at(azimuth, 0.0), Samples::new(50)).unwrap();
        let out = render_binaural(&mut renderer, &x, 100);
        for (ear, ir) in responses(k).iter().enumerate() {
            assert_close(heard(&out, ear), &direct(&x, ir), 1e-10);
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
        let mut renderer = HrtfBinaural::new(&set, at(azimuth, 0.0), Samples::new(50)).unwrap();
        let out = render_binaural(&mut renderer, &x, 64);
        for (ear, ir) in blended(weights).iter().enumerate() {
            assert_close(heard(&out, ear), &direct(&x, ir), 1e-10);
        }
    }
}

/// A source that is raised is heard at its bearing, as the ring of measurements has no height.
#[test]
fn a_ring_of_measurements_hears_a_raised_source_at_its_bearing() {
    let set = set(32);
    let x = noise(400, 3);
    let run = |elevation| {
        let mut renderer = HrtfBinaural::new(&set, at(30.0, elevation), Samples::new(50)).unwrap();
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
    let mut renderer = HrtfBinaural::new(&set, at(0.0, 0.0), Samples::new(steps)).unwrap();
    let mut out = render_binaural(&mut renderer, &x[..300], 64);
    renderer.retarget(at(90.0, 0.0)).unwrap();
    // The rest of the signal, from frame 300: the render of the whole stream is `out` then this.
    out.extend(
        render(
            ChannelCount::MONO,
            ChannelCount::STEREO,
            &x[300..],
            64,
            |b| renderer.process(b),
        )
        .iter(),
    );
    // `out` holds channels back to back per call: take each call's two channels apart.
    let (first, second) = out.split_at(2 * 300);
    let rest = &second[..2 * 600];
    for (ear, (ia, ib)) in responses(0).iter().zip(responses(1).iter()).enumerate() {
        let (ya, yb) = (direct(&x, ia), direct(&x, ib));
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
        let mut renderer = HrtfBinaural::new(&set, at(120.0, 0.0), Samples::new(40)).unwrap();
        render_binaural(&mut renderer, &x, cut)
    };
    let whole = run(700);
    for cut in [1, 9, 64, 65, 300] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A direction in the vertical axis of a ring has no bearing and is refused by name; the renderer keeps
/// its target.
#[test]
fn a_direction_no_base_contains_is_refused_and_the_target_kept() {
    let set = set(32);
    assert!(HrtfBinaural::new(&set, at(0.0, 90.0), Samples::new(8)).is_err());
    let mut renderer = HrtfBinaural::new(&set, at(30.0, 0.0), Samples::new(8)).unwrap();
    let x = noise(300, 6);
    let before = render_binaural(&mut renderer, &x, 300);
    assert_eq!(
        renderer.retarget(at(0.0, 90.0)).unwrap_err().direction,
        at(0.0, 90.0)
    );
    let mut fresh = HrtfBinaural::new(&set, at(30.0, 0.0), Samples::new(8)).unwrap();
    render_binaural(&mut fresh, &x, 300);
    let again = render_binaural(&mut renderer, &x, 300);
    assert_eq!(again, render_binaural(&mut fresh, &x, 300));
    assert_eq!(before.len(), again.len());
}

/// The output rings for the response's length and is silent after it; there is no latency.
#[test]
fn the_tail_is_the_response_and_there_is_no_latency() {
    let set = set(32);
    let mut renderer = HrtfBinaural::new(&set, at(45.0, 0.0), Samples::new(8)).unwrap();
    assert_eq!(renderer.latency(), Latency::ZERO);
    let Tail::Finite(tail) = renderer.tail() else {
        panic!("a finite tail")
    };
    assert_eq!(tail.get(), LEN - 1);
    let mut x = vec![0.0f64; 600];
    x[0] = 1.0;
    let out = render_binaural(&mut renderer, &x, 100);
    // An impulse at frame 0 rings through frame `tail` (the response's last tap) and no further.
    for ear in 0..2 {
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

/// A reset renderer renders as a new one.
#[test]
fn a_reset_renderer_is_a_new_one() {
    let set = set(32);
    let x = noise(500, 7);
    let mut used = HrtfBinaural::new(&set, at(60.0, 0.0), Samples::new(8)).unwrap();
    render_binaural(&mut used, &noise(300, 8), 128);
    used.reset();
    let mut fresh = HrtfBinaural::new(&set, at(60.0, 0.0), Samples::new(8)).unwrap();
    assert_eq!(
        render_binaural(&mut used, &x, 77),
        render_binaural(&mut fresh, &x, 77)
    );
}

/// A block of another width is refused.
#[test]
fn a_wrong_block_is_refused() {
    let set = set(32);
    let mut renderer = HrtfBinaural::new(&set, at(0.0, 0.0), Samples::new(8)).unwrap();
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
    let make = |left: &'static [f32], right: &'static [f32], second: f64| {
        let measurements = [
            HrtfMeasurement {
                direction: at(0.0, 0.0),
                left: &ir,
                right: &ir,
            },
            HrtfMeasurement {
                direction: at(second, 0.0),
                left,
                right,
            },
        ];
        HrtfSet::<f32>::new(&measurements, RATE, RATE, Samples::new(8)).map(|_| ())
    };
    assert_eq!(
        make(&[0.0; 7], &[0.0; 8], 90.0),
        Err(HrtfError::Length {
            measurement: 1,
            expected: 8,
            found: 7
        })
    );
    assert_eq!(
        make(&[f32::NAN; 8], &[0.0; 8], 90.0),
        Err(HrtfError::NotFinite { measurement: 1 })
    );
    assert!(matches!(
        make(&[0.0; 8], &[0.0; 8], 0.0),
        Err(HrtfError::Layout(LayoutError::Coincident { .. }))
    ));
    let none: [HrtfMeasurement<'_, f32>; 0] = [];
    assert_eq!(
        HrtfSet::<f32>::new(&none, RATE, RATE, Samples::new(8)).map(|_| ()),
        Err(HrtfError::Layout(LayoutError::Empty))
    );
    let empty = [HrtfMeasurement {
        direction: at(0.0, 0.0),
        left: &[] as &[f32],
        right: &[],
    }];
    assert_eq!(
        HrtfSet::<f32>::new(&empty, RATE, RATE, Samples::new(8)).map(|_| ()),
        Err(HrtfError::Empty)
    );
    let one = [HrtfMeasurement {
        direction: at(0.0, 0.0),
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
            direction: at(0.0, 0.0),
            left: &irs[0],
            right: &irs[1],
        },
        HrtfMeasurement {
            direction: at(90.0, 0.0),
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
