//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_spatial::{
    AmbisonicEncoder, AmbisonicRotator, AmbisonicZoom, Distance, DistanceDesign, Dominance,
    NearFieldCompensator, NearFieldRadius, Rotation, ShadowCanceller, ShadowGain, ShadowSetting,
    StereoWidening,
};
use tutti_units::{
    ArcDegrees, Azimuth, Db, Direction, Elevation, Metres, SampleRate, Samples, Speed, StereoWidth,
};

const RATE: SampleRate = SampleRate::HZ_48000;
const FLOOR: Db = Db::new(-90.0);
const STEPS: Samples = Samples::new(960);

/// Gives `input` to each of `inputs` channels and writes channel `out` of `outputs`.
fn spread(
    input: &[f32],
    output: &mut [f32],
    (inputs, outputs, out): (usize, usize, usize),
    process: impl FnOnce(&mut Block<'_, f32>),
) {
    let frames = input.len();
    let given = vec![input; inputs].concat();
    let mut heard = vec![0.0f32; outputs * frames];
    let mut block = Block::new(
        Planes::new(&given, ChannelCount::clamped(inputs)).expect("whole frames"),
        PlanesMut::new(&mut heard, ChannelCount::clamped(outputs)).expect("whole frames"),
    )
    .expect("same length");
    process(&mut block);
    output.copy_from_slice(&heard[out * frames..][..frames]);
}

fn direction(azimuth: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::default())
}

fn first_order() -> AmbisonicFormat {
    AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap())
}

#[test]
fn ambisonic_encoder() {
    check_stateful_processor(
        || AmbisonicEncoder::new(first_order(), direction(30.0), STEPS).expect("first order"),
        |encoder, input, output| {
            spread(input, output, (1, 4, 1), |block| {
                encoder.process(block).expect("one to four")
            })
        },
    )
    .changes(|encoder| encoder.retarget(direction(-60.0)))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn ambisonic_rotator() {
    let order = AmbisonicOrder::new(1).unwrap();
    check_stateful_processor(
        || {
            AmbisonicRotator::new(
                Rotation::new(order, direction(30.0), ArcDegrees::new(0.0)),
                STEPS,
            )
        },
        |rotator, input, output| {
            spread(input, output, (4, 4, 1), |block| {
                rotator.process(block).expect("four to four")
            })
        },
    )
    .changes(|rotator| rotator.retarget(direction(-60.0), ArcDegrees::new(20.0)))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn ambisonic_zoom() {
    let dominance = |db| Dominance::new(db).unwrap();
    check_stateful_processor(
        || {
            AmbisonicZoom::new(first_order(), direction(30.0), dominance(3.0), STEPS)
                .expect("first order")
        },
        |zoom, input, output| {
            spread(input, output, (4, 4, 0), |block| {
                zoom.process(block).expect("four to four")
            })
        },
    )
    .changes(|zoom| {
        zoom.retarget(direction(-60.0), dominance(9.0))
            .expect("finite")
    })
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn distance() {
    check_stateful_processor(
        || {
            let design = DistanceDesign::new(Metres::new(10.0).unwrap());
            let mut distance =
                Distance::<f32>::new(ChannelCount::MONO, RATE, &design).expect("short enough");
            distance.retarget(Metres::new(2.0).unwrap());
            distance.jump_to_target();
            distance
        },
        |distance, input, output| {
            spread(input, output, (1, 1, 0), |block| {
                distance.process(block).expect("mono")
            })
        },
    )
    .changes(|distance| distance.retarget(Metres::new(5.0).unwrap()))
    // The line holds the farthest distance, under 1400 frames.
    .longest(Samples::new(1_500))
    .floor(Db::new(-60.0))
    .run()
    .unwrap();
}

/// A source that moves off after a skip reads only silence: the lines moved on over it too.
#[test]
fn distance_reads_nothing_old_after_a_skip() {
    let near = || {
        let design = DistanceDesign::new(Metres::new(10.0).unwrap());
        let mut distance =
            Distance::<f32>::new(ChannelCount::MONO, RATE, &design).expect("short enough");
        distance.retarget(Metres::new(2.0).unwrap());
        distance.jump_to_target();
        distance
    };
    let run = |distance: &mut Distance<f32>, input: &[f32]| {
        let mut output = vec![0.0; input.len()];
        spread(input, &mut output, (1, 1, 0), |block| {
            distance.process(block).expect("mono")
        });
        output
    };
    let (mut skipped, mut ran) = (near(), near());
    run(&mut skipped, &[0.5; 2_000]);
    run(&mut ran, &[0.5; 2_000]);
    let past = skipped.tail(FLOOR).samples().expect("a finite tail").get();
    run(&mut skipped, &vec![0.0; past]);
    run(&mut ran, &vec![0.0; past]);
    skipped.advance(Samples::new(48_000));
    run(&mut ran, &[0.0; 48_000]);
    // The source is put farther off at once, so the lines are read far back.
    for distance in [&mut skipped, &mut ran] {
        distance.retarget(Metres::new(10.0).unwrap());
        distance.jump_to_target();
    }
    assert_eq!(
        run(&mut skipped, &[0.0; 4_000]),
        run(&mut ran, &[0.0; 4_000])
    );
}

#[test]
fn near_field_compensator() {
    let radius = |metres| NearFieldRadius::new(metres).unwrap();
    check_stateful_processor(
        || {
            NearFieldCompensator::<f32>::new(
                AmbisonicOrder::new(1).unwrap(),
                radius(1.0),
                radius(2.0),
                Speed::SOUND_IN_AIR_20C,
                RATE,
            )
        },
        |filter, input, output| {
            spread(input, output, (4, 4, 1), |block| {
                filter.process(block).expect("four to four")
            })
        },
    )
    .floor(Db::new(-60.0))
    .run()
    .unwrap();
}

#[test]
fn shadow_canceller() {
    let setting = ShadowSetting {
        delay: Samples::new(12),
        gain: ShadowGain::new(0.7).unwrap(),
    };
    check_stateful_processor(
        || ShadowCanceller::<f32>::new(setting).expect("a short delay"),
        |canceller, input, output| {
            spread(input, output, (2, 2, 0), |block| {
                canceller.process(block).expect("stereo")
            })
        },
    )
    .longest(Samples::new(12))
    .floor(Db::new(-60.0))
    .run()
    .unwrap();
}

#[test]
fn stereo_widening() {
    check_stateful_processor(
        || StereoWidening::<f32>::new(STEPS),
        |widening, input, output| {
            let other: Vec<f32> = input.iter().map(|x| -0.5 * x).collect();
            let given = [input, &other].concat();
            let mut heard = vec![0.0f32; 2 * input.len()];
            let mut block = Block::new(
                Planes::new(&given, ChannelCount::STEREO).expect("whole frames"),
                PlanesMut::new(&mut heard, ChannelCount::STEREO).expect("whole frames"),
            )
            .expect("same length");
            widening.process(&mut block).expect("stereo");
            output.copy_from_slice(&heard[..input.len()]);
        },
    )
    .changes(|widening| widening.retarget(StereoWidth::new(1.8).unwrap()))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[cfg(feature = "fft")]
#[test]
fn hrtf_binaural() {
    use std::sync::Arc;
    use tutti_dsp_spatial::{HrtfBinaural, HrtfMeasurement, HrtfSet};

    // Ears that decay, at three corners of the horizon and one above.
    let ears: Vec<[Vec<f32>; 2]> = (0..4)
        .map(|at| {
            [at, at + 2].map(|delay| {
                let mut ear = vec![0.0f32; 200];
                for (n, tap) in ear.iter_mut().enumerate().skip(delay * 3) {
                    *tap = 0.5 * 0.96f32.powi(n as i32);
                }
                ear
            })
        })
        .collect();
    let above = Direction::new(Azimuth::new(0.0), Elevation::new(90.0).unwrap());
    let corners = [direction(0.0), direction(120.0), direction(-120.0), above];
    let measurements: Vec<_> = corners
        .iter()
        .zip(&ears)
        .map(|(&direction, [left, right])| HrtfMeasurement {
            direction,
            left: &left[..],
            right: &right[..],
        })
        .collect();
    let set =
        Arc::new(HrtfSet::<f32>::new(&measurements, RATE, RATE, Samples::new(64)).expect("a set"));
    for ear in 0..2 {
        check_stateful_processor(
            || HrtfBinaural::new(set.clone(), RATE, direction(20.0), STEPS).expect("its rate"),
            |renderer, input, output| {
                spread(input, output, (1, 2, ear), |block| {
                    renderer.process(block).expect("one to two")
                })
            },
        )
        .changes(|renderer| renderer.retarget(direction(100.0)))
        .longest(Samples::new(328))
        .floor(Db::new(-60.0))
        .run()
        .unwrap();
    }
}
