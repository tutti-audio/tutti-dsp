//! The early reflections and the decorrelator process, with a NaN among their input, and reset
//! without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
use tutti_dsp_reverb::{Decorrelator, EarlyReflections, Tap, VelvetDensity, VelvetLength};
use tutti_units::{Gain, SampleRate, SampleSpan};

const FRAMES: usize = 200;

#[test]
fn early_reflections_process_without_allocating() {
    let taps = [3.5, 40.0, 130.25].map(|d| Tap {
        delay: SampleSpan::new(d).unwrap(),
        gain: Gain::new(0.5),
        channel: ChannelIndex::new(0).unwrap(),
    });
    let mut stage = EarlyReflections::<f32>::new(&taps).unwrap();
    let mut input = [0.25f32; FRAMES];
    input[77] = f32::NAN;
    let mut output = [0.0f32; FRAMES];
    assert_no_alloc(|| {
        for _ in 0..50 {
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
            )
            .unwrap();
            stage.process(&mut block).unwrap();
            let _ = (stage.tail(), stage.latency());
        }
        stage.reset();
    });
}

#[test]
fn the_decorrelator_processes_without_allocating() {
    let mut d = Decorrelator::<f32>::new(
        ChannelCount::STEREO,
        VelvetDensity::DEFAULT,
        VelvetLength::DEFAULT,
        SampleRate::HZ_48000,
        4,
    )
    .unwrap();
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 9] = f32::INFINITY;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for _ in 0..50 {
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            d.process(&mut block).unwrap();
            let _ = (d.tail(), d.latency());
        }
        d.reset();
    });
}
