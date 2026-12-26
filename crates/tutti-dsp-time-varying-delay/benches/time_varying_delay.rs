//! The per-sample cost of the effects: one block of 512 frames at `f32`, for a stereo modulated
//! delay in each read mode, the cubic one also where it is limited, and for a stereo phaser of four
//! and of eight stages.

use core::num::NonZeroUsize;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_time_varying_delay::{
    ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Phaser, PhaserControls,
    PhaserLayout, Sweep, SweepRange,
};
use tutti_units::{Feedback, Phase, SampleRate, Samples, Seconds};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn run<F>(mut process: impl FnMut(&mut Block<'_, f32>) -> F, input: &[f32], output: &mut [f32]) {
    let mut block = Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    black_box(process(&mut block));
}

fn effects(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_512_frames_stereo");
    let input: Vec<f32> = (0..2 * FRAMES).map(|i| (i % 64) as f32 * 0.015).collect();
    let mut output = vec![0.0f32; 2 * FRAMES];
    // At a feedback of 0.95 a cubic read is past the point where what it feeds back is limited.
    let high = Sweep {
        feedback: Feedback::new(0.95).unwrap(),
        ..Sweep::CHORUS
    };
    for (name, mode, sweep) in [
        (
            "modulated_delay_linear",
            InterpolationMode::Linear,
            Sweep::CHORUS,
        ),
        (
            "modulated_delay_cubic",
            InterpolationMode::CubicHermite,
            Sweep::CHORUS,
        ),
        (
            "modulated_delay_cubic_limited",
            InterpolationMode::CubicHermite,
            high,
        ),
    ] {
        let mut delay = ModulatedDelay::<f32>::new(
            &ModulatedDelayLayout::new(
                ChannelCount::STEREO,
                RATE,
                DelayTime::new(Seconds::new(0.05)).unwrap(),
                Samples::new(240),
            )
            .with_spread(Phase::new(0.25).unwrap())
            .with_interpolation(mode),
            &sweep,
        );
        let zeros = vec![0.0f32; FRAMES];
        let none = Modulation {
            law: Offset::Linear,
            frames: &zeros,
        };
        let signals = ModulatedDelaySignals {
            centre: none,
            depth: none,
            rate: none,
            feedback: none,
        };
        group.bench_function(name, |b| {
            b.iter(|| run(|block| delay.process(signals, block), &input, &mut output));
        });
    }
    for stages in [4, 8] {
        let mut phaser = Phaser::<f32>::new(
            &PhaserLayout::new(
                ChannelCount::STEREO,
                RATE,
                NonZeroUsize::new(stages).unwrap(),
                SweepRange::DEFAULT,
                Samples::new(240),
            )
            .unwrap()
            .with_spread(Phase::new(0.25).unwrap()),
            &PhaserControls::DEFAULT,
        );
        group.bench_function(format!("phaser_{stages}_stages"), |b| {
            b.iter(|| run(|block| phaser.process(block), &input, &mut output));
        });
    }
    group.finish();
}

criterion_group!(benches, effects);
criterion_main!(benches);
