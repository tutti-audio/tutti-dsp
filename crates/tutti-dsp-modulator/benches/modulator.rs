//! The per-sample cost of the modulators: one block of 512 frames of stereo at `f32`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_modulator::{
    AutoPan, AutoPanControls, FrequencyShifter, FrequencyShifterControls, RingModulator,
    RingModulatorControls, Tremolo, TremoloControls,
};
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{Hz, SampleRate, Samples};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn run<T>(mut process: impl FnMut(&mut Block<'_, f32>) -> T, input: &[f32], output: &mut [f32]) {
    let mut block = Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    black_box(process(&mut block));
}

fn modulators(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_512_frames_stereo");
    let input: Vec<f32> = (0..2 * FRAMES).map(|i| (i % 64) as f32 * 0.015).collect();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let mut tremolo = Tremolo::new(
        ChannelCount::STEREO,
        RATE,
        LfoWave::Sine,
        &TremoloControls::DEFAULT,
        Samples::new(240),
    );
    group.bench_function("tremolo", |b| {
        b.iter(|| run(|block| tremolo.process(block), &input, &mut output));
    });
    let mut pan = AutoPan::new(
        RATE,
        LfoWave::Sine,
        &AutoPanControls::DEFAULT,
        Samples::new(240),
    );
    group.bench_function("auto_pan", |b| {
        b.iter(|| run(|block| pan.process(block), &input, &mut output));
    });
    let mut ring = RingModulator::new(ChannelCount::STEREO, RATE, &RingModulatorControls::DEFAULT);
    group.bench_function("ring_modulator", |b| {
        b.iter(|| run(|block| ring.process(block), &input, &mut output));
    });
    let mut shifter = FrequencyShifter::<f32>::new(
        ChannelCount::STEREO,
        RATE,
        &FrequencyShifterControls {
            shift: Hz::new(437.0),
        },
    );
    group.bench_function("frequency_shifter", |b| {
        b.iter(|| run(|block| shifter.process(block), &input, &mut output));
    });
    group.finish();
}

criterion_group!(benches, modulators);
criterion_main!(benches);
