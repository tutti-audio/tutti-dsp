//! A cloud renders, drops the onsets it has no slot for, and restarts without allocating.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{PlanesBuf, PlanesMut};
use tutti_dsp_synthesis::{GrainSettings, GrainSource, Granular, MaxGrains};
use tutti_units::{Cents, Hz, Normalized, SampleRate, Seconds};

#[test]
fn a_cloud_runs_its_blocks_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let audio = PlanesBuf::from_channels(&[vec![0.5f32; 9_600], vec![0.25f32; 9_600]]).unwrap();
    let mut cloud = Granular::new(
        GrainSource::new(Arc::new(audio), SampleRate::new(44_100.0).unwrap()),
        rate,
        MaxGrains::new(4).unwrap(),
        3,
    );
    // Denser than four slots can hold, jittered, pitched up: every path of a block.
    let settings = GrainSettings {
        pitch: Cents::new(300.0),
        position: Normalized::new(0.4).unwrap(),
        position_jitter: Normalized::new(0.3).unwrap(),
        timing_jitter: Normalized::new(0.4).unwrap(),
        ..GrainSettings::new(Hz::new(2_000.0), Seconds::new(0.01))
    };
    let mut data = [0.0f32; 2 * 128];
    assert_no_alloc(|| {
        for _ in 0..50 {
            cloud.process(
                &settings,
                &mut PlanesMut::new(&mut data, tutti_buffers::ChannelCount::STEREO).unwrap(),
            );
        }
        assert!(cloud.losses().dropped() > 0);
        cloud.restart();
    });
}
