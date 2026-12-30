//! The binaural renderer runs, retargets (pointing a voice at the vertices that join) and
//! resets without allocating.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::MatrixConvolver;
use tutti_dsp_spatial::{HrtfBinaural, HrtfMeasurement, HrtfSet};
use tutti_units::{Azimuth, Direction, Elevation, SampleRate, Samples};

const FRAMES: usize = 64;

fn direction(azimuth: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(0.0).unwrap())
}

#[test]
fn a_binaural_render_runs_without_allocating() {
    // More measurements than the renderer has voices, so retargets swap the responses of a voice.
    let irs: Vec<Vec<f32>> = (0..12)
        .map(|k| {
            (0..96)
                .map(|n| ((n * 7 + k * 13) % 17) as f32 / 17.0 - 0.5)
                .collect()
        })
        .collect();
    let measurements: Vec<HrtfMeasurement<'_, f32>> = (0..12)
        .map(|k| HrtfMeasurement {
            direction: direction(f64::from(k) * 30.0),
            left: &irs[k as usize],
            right: &irs[(k as usize + 1) % 12],
        })
        .collect();
    let set = Arc::new(
        HrtfSet::<f32>::new(
            &measurements,
            SampleRate::HZ_48000,
            SampleRate::HZ_48000,
            Samples::new(32),
        )
        .unwrap(),
    );
    let mut renderer = HrtfBinaural::new(
        Arc::clone(&set),
        SampleRate::HZ_48000,
        direction(10.0),
        Samples::new(64),
    )
    .unwrap();
    let mut input = [0.25f32; FRAMES];
    input[2] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..200 {
            renderer.retarget(direction(f64::from(round) * 23.0));
            renderer.retarget(direction(f64::NAN));
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            renderer.process(&mut block).unwrap();
            let _ = (
                renderer.tail(tutti_units::Db::new(-60.0)),
                renderer.latency(),
            );
        }
        // Mid-ring, then reset: both paths of `advance`.
        renderer.advance(Samples::new(1001));
        renderer.jump_to_target();
        renderer.reset();
        renderer.advance(Samples::new(1001));
    });
}

/// A set of several hundred measurements over the sphere finds a source's base (a scan of every base)
/// and points voices at its vertices without allocating, at directions between and on the
/// measurements.
#[test]
fn a_large_set_retargets_and_renders_without_allocating() {
    const COUNT: usize = 400;
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let direction = |k: usize| {
        let z = 1.0 - (2 * k + 1) as f64 / COUNT as f64;
        let azimuth = (k as f64 * golden).to_degrees();
        Direction::new(
            Azimuth::new((azimuth + 180.0).rem_euclid(360.0) - 180.0),
            Elevation::new(z.asin().to_degrees()).unwrap(),
        )
    };
    let irs: Vec<Vec<f32>> = (0..COUNT)
        .map(|k| {
            (0..64)
                .map(|n| ((n * 11 + k * 7) % 19) as f32 / 19.0 - 0.5)
                .collect()
        })
        .collect();
    let measurements: Vec<HrtfMeasurement<'_, f32>> = (0..COUNT)
        .map(|k| HrtfMeasurement {
            direction: direction(k),
            left: &irs[k],
            right: &irs[(k + 1) % COUNT],
        })
        .collect();
    let set = Arc::new(
        HrtfSet::<f32>::new(
            &measurements,
            SampleRate::HZ_48000,
            SampleRate::HZ_48000,
            Samples::new(32),
        )
        .unwrap(),
    );
    assert_eq!(set.len(), COUNT);
    let mut renderer = HrtfBinaural::new(
        Arc::clone(&set),
        SampleRate::HZ_48000,
        direction(3),
        Samples::new(64),
    )
    .unwrap();
    let input = [0.25f32; FRAMES];
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..300 {
            let target = if round % 3 == 0 {
                direction(round % COUNT)
            } else {
                Direction::new(
                    Azimuth::new(f64::from(round as u32) * 37.0 % 360.0 - 180.0),
                    Elevation::new(f64::from(round as u32) * 13.0 % 170.0 - 85.0).unwrap(),
                )
            };
            renderer.retarget(target);
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            renderer.process(&mut block).unwrap();
        }
        renderer.jump_to_target();
        renderer.reset();
    });
}

#[test]
fn the_crosstalk_matrix_runs_without_allocating() {
    use tutti_dsp_spatial::{CrosstalkDesign, CrosstalkFilters};
    let (mut near, mut far) = ([0.0f32; 16], [0.0f32; 16]);
    near[0] = 1.0;
    far[3] = 0.7;
    let left = HrtfMeasurement {
        direction: direction(30.0),
        left: &near[..],
        right: &far[..],
    };
    let right = HrtfMeasurement {
        direction: direction(-30.0),
        left: &far[..],
        right: &near[..],
    };
    let rate = SampleRate::HZ_48000;
    let filters = CrosstalkFilters::design(
        &left,
        &right,
        rate,
        rate,
        &CrosstalkDesign::new(Samples::new(256)),
    )
    .unwrap();
    let response = filters.response::<f32>(Samples::new(64)).unwrap();
    let mut matrix = MatrixConvolver::new(rate, &response).unwrap();
    let mut input = [0.25f32; 2 * FRAMES];
    input[3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for _ in 0..50 {
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            matrix.process(&response, &mut block).unwrap();
        }
    });
}
