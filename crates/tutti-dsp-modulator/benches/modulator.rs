//! The per-sample cost of the modulators: one block of 512 frames of stereo at `f32`, with offsets
//! of zero and with offsets that move at every frame.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_modulator::{
    AutoPan, AutoPanControls, AutoPanSignals, FrequencyShifter, FrequencyShifterControls,
    FrequencyShifterSignals, RingModulator, RingModulatorControls, RingModulatorSignals, Tremolo,
    TremoloControls, TremoloSignals,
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
    let zeros = vec![0.0f32; FRAMES];
    let moving: Vec<f32> = (0..FRAMES).map(|i| (i % 32) as f32 * 0.01).collect();
    let mut tremolo = Tremolo::new(
        ChannelCount::STEREO,
        RATE,
        LfoWave::Sine,
        &TremoloControls::DEFAULT,
        Samples::new(240),
    );
    for (name, frames) in [("tremolo", &zeros), ("tremolo_moving", &moving)] {
        let rate = Modulation {
            law: Offset::Octaves,
            frames,
        };
        let depth = Modulation {
            law: Offset::Linear,
            frames,
        };
        group.bench_function(name, |b| {
            b.iter(|| {
                run(
                    |block| tremolo.process(TremoloSignals { rate, depth }, block),
                    &input,
                    &mut output,
                )
            });
        });
    }
    let mut pan = AutoPan::new(
        RATE,
        LfoWave::Sine,
        &AutoPanControls::DEFAULT,
        Samples::new(240),
    );
    for (name, frames) in [("auto_pan", &zeros), ("auto_pan_moving", &moving)] {
        let rate = Modulation {
            law: Offset::Octaves,
            frames,
        };
        let depth = Modulation {
            law: Offset::Linear,
            frames,
        };
        group.bench_function(name, |b| {
            b.iter(|| {
                run(
                    |block| pan.process(AutoPanSignals { rate, depth }, block),
                    &input,
                    &mut output,
                )
            });
        });
    }
    let mut ring = RingModulator::new(ChannelCount::STEREO, RATE, &RingModulatorControls::DEFAULT);
    for (name, frames) in [
        ("ring_modulator", &zeros),
        ("ring_modulator_moving", &moving),
    ] {
        let frequency = Modulation {
            law: Offset::Octaves,
            frames,
        };
        group.bench_function(name, |b| {
            b.iter(|| {
                run(
                    |block| ring.process(RingModulatorSignals { frequency }, block),
                    &input,
                    &mut output,
                )
            });
        });
    }
    let mut shifter = FrequencyShifter::<f32>::new(
        ChannelCount::STEREO,
        RATE,
        &FrequencyShifterControls {
            shift: Hz::new(437.0),
        },
    );
    for (name, frames) in [
        ("frequency_shifter", &zeros),
        ("frequency_shifter_moving", &moving),
    ] {
        let shift = Modulation {
            law: Offset::Linear,
            frames,
        };
        group.bench_function(name, |b| {
            b.iter(|| {
                run(
                    |block| shifter.process(FrequencyShifterSignals { shift }, block),
                    &input,
                    &mut output,
                )
            });
        });
    }
    group.finish();
}

criterion_group!(benches, modulators);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
