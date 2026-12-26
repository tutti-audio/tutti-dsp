//! The per-sample cost of the filters and the delay: one block of 512 frames at `f32`, for each
//! realization of a `CombFilter` or `AllPassFilter` ticked, for a `Comb` and for a `Delay` (mono,
//! and stereo with the cross-feedback) at rest and with a time in flight.

use core::num::NonZeroUsize;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{
    AllPassFilter, AllPassForm, Comb, CombFilter, CombForm, Delay, DelayControls, DelayLayout,
    DelaySignals, DelayTime,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_section::OnePole;
use tutti_units::{AllPassCoefficient, Bipolar, Feedback, SampleRate, Samples, Seconds};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

/// A filter's `tick`.
type Tick<'a> = Box<dyn FnMut(f32) -> f32 + 'a>;

fn filters(c: &mut Criterion) {
    let mut group = c.benchmark_group("filter_tick_512_frames");
    let delay = NonZeroUsize::new(1_116).unwrap();
    let g = Bipolar::new(0.84).unwrap();
    let a = AllPassCoefficient::new(0.5).unwrap();
    let mut feedforward = CombFilter::<f32>::new(CombForm::Feedforward, delay, g);
    let mut feedback = CombFilter::<f32>::new(CombForm::Feedback, delay, g);
    feedback.retarget_damping(OnePole::from_coefficient(0.8));
    let mut lattice = AllPassFilter::<f32>::new(AllPassForm::Lattice, delay, a);
    let mut freeverb = AllPassFilter::<f32>::new(AllPassForm::Freeverb, delay, a);
    let mut ticks: [(&str, Tick<'_>); 4] = [
        ("feedforward_comb", Box::new(|x| feedforward.tick(x))),
        ("damped_feedback_comb", Box::new(|x| feedback.tick(x))),
        ("lattice_all_pass", Box::new(|x| lattice.tick(x))),
        ("freeverb_all_pass", Box::new(|x| freeverb.tick(x))),
    ];
    for (name, tick) in &mut ticks {
        group.bench_function(*name, |b| {
            b.iter(|| {
                (0..FRAMES)
                    .map(|i| tick(black_box((i % 64) as f32 * 0.015)))
                    .sum::<f32>()
            });
        });
    }
    group.finish();
}

fn block_bench(
    c: &mut Criterion,
    group: &str,
    name: &str,
    width: ChannelCount,
    mut run: impl FnMut(&mut Block<'_, f32>),
) {
    let input = vec![0.25f32; width.count() * FRAMES];
    let mut output = vec![0.0f32; width.count() * FRAMES];
    c.benchmark_group(group).bench_function(name, |b| {
        b.iter(|| {
            let mut block = Block::new(
                Planes::new(&input, width).unwrap(),
                PlanesMut::new(&mut output, width).unwrap(),
            )
            .unwrap();
            run(black_box(&mut block));
        });
    });
}

fn blocks(c: &mut Criterion) {
    let zeros = [0.0f32; FRAMES];
    let silent = Modulation {
        law: Offset::Linear,
        frames: &zeros[..],
    };
    let silent = DelaySignals {
        time: silent,
        feedback: silent,
    };
    let mut comb = Comb::<f32>::new(
        ChannelCount::STEREO,
        CombForm::Feedback,
        NonZeroUsize::new(1_116).unwrap(),
        Bipolar::new(0.84).unwrap(),
        Samples::new(16),
    );
    block_bench(
        c,
        "comb_512_frames",
        "stereo_feedback_at_rest",
        ChannelCount::STEREO,
        |block| {
            comb.process(block).unwrap();
        },
    );

    let time = DelayTime::new(Seconds::new(1.0)).unwrap();
    let controls = DelayControls {
        time: Seconds::new(0.25),
        feedback: Feedback::new(0.5).unwrap(),
        cross_feedback: Feedback::new(0.3).unwrap(),
        ..DelayControls::DEFAULT
    };
    for (name, width) in [
        ("mono", ChannelCount::MONO),
        ("stereo_ping_pong", ChannelCount::STEREO),
    ] {
        let layout = DelayLayout::new(width, time).unwrap();
        let mut delay = Delay::<f32>::new(&layout, RATE, Samples::new(240));
        delay.retarget(&controls, None);
        delay.jump_to_target();
        block_bench(
            c,
            "delay_512_frames",
            &format!("{name}_at_rest"),
            width,
            |block| {
                delay.process(silent, block).unwrap();
            },
        );
        let mut moving = Delay::<f32>::new(&layout, RATE, Samples::new(240));
        moving.retarget(&controls, None);
        moving.jump_to_target();
        let mut far = false;
        block_bench(
            c,
            "delay_512_frames",
            &format!("{name}_time_in_flight"),
            width,
            |block| {
                far = !far;
                moving.retarget(
                    &DelayControls {
                        time: Seconds::new(if far { 0.26 } else { 0.25 }),
                        ..controls
                    },
                    None,
                );
                moving.process(silent, block).unwrap();
            },
        );
    }
}

criterion_group!(group, filters, blocks);
criterion_main!(group);
