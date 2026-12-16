//! The binaural renderer runs, retargets (pointing a voice at the vertices that join) and
//! resets without allocating.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_spatial::{HrtfBinaural, HrtfMeasurement, HrtfSet};
use tutti_units::{Azimuth, Direction, Elevation, SampleRate, Samples};

const FRAMES: usize = 64;

fn at(azimuth: f64) -> Direction {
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
            direction: at(f64::from(k) * 30.0),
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
    let mut renderer = HrtfBinaural::new(&set, at(10.0), Samples::new(64)).unwrap();
    let mut input = [0.25f32; FRAMES];
    input[2] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..200 {
            renderer.retarget(at(f64::from(round) * 23.0)).unwrap();
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            renderer.process(&mut block).unwrap();
            let _ = (renderer.tail(), renderer.latency());
        }
        renderer.jump_to_target();
        renderer.reset();
    });
}
