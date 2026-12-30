//! The early reflections, the nested all-pass and the decorrelator process, with a NaN among their input,
//! and reset without allocating.

use assert_no_alloc::assert_no_alloc;
use core::num::NonZeroUsize;
use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};

use tutti_dsp_reverb::{
    AllPass, Decorrelator, EarlyReflections, NestedAllPass, Tap, VelvetDensity, VelvetLength,
};
use tutti_units::{AllPassCoefficient, Gain, SampleRate, SampleSpan};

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
            let _ = (stage.tail(tutti_units::Db::new(-60.0)), stage.latency());
        }
        stage.reset();
    });
}

#[test]
fn the_decorrelator_processes_without_allocating() {
    let mut d = Decorrelator::<f32>::new(
        ChannelCount::STEREO,
        SampleRate::HZ_48000,
        VelvetDensity::DEFAULT,
        VelvetLength::DEFAULT,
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
            let _ = (d.tail(tutti_units::Db::new(-60.0)), d.latency());
        }
        d.reset();
    });
}

#[test]
fn the_nested_all_pass_processes_without_allocating() {
    let level = |delay: usize, gain: f64| AllPass {
        delay: NonZeroUsize::new(delay).unwrap(),
        gain: AllPassCoefficient::new(gain).unwrap(),
    };
    let mut nest = NestedAllPass::<f32>::new(level(113, 0.6), &[level(41, -0.5), level(7, 0.3)]);
    let mut block = [0.25f32; FRAMES];
    block[77] = f32::NAN;
    assert_no_alloc(|| {
        for _ in 0..50 {
            nest.process(&mut block);
            let _ = (nest.tail(tutti_units::Db::new(-60.0)), nest.is_finite());
        }
        nest.reset();
    });
}
