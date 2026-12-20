//! A distance processes, retargets, reports its tail and resets after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_spatial::{Distance, DistanceDesign};
use tutti_units::{Db, Hz, Metres, SampleRate};

const FRAMES: usize = 64;

#[test]
fn a_distance_runs_without_allocating() {
    let design = DistanceDesign {
        air_cutoff: Some(Hz::new(8_000.0)),
        ..DistanceDesign::new(Metres::new(100.0).unwrap())
    };
    let mut distance =
        Distance::<f32>::new(ChannelCount::STEREO, SampleRate::HZ_48000, &design).unwrap();
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..200 {
            distance.retarget(Metres::new(0.5 + f64::from(round % 50)).unwrap());
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            distance.process(&mut block).unwrap();
            let _ = (distance.tail(Db::new(-120.0)), distance.latency());
        }
        distance.jump_to_target();
        distance.reset();
    });
}
