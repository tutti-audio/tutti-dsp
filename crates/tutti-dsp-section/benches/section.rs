//! The per-sample cost of the sections and the filter: one block of 512 frames at `f32`, one
//! channel, for each section and for a filter at rest and in the middle of a ramp.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_section::{Filter, FirstOrder, SecondOrder, SecondOrderState, Series};
use tutti_units::{Db, Hz, Q, SampleRate, Samples};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn ticks(c: &mut Criterion) {
    let mut group = c.benchmark_group("tick_512_frames");
    let first = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), RATE).unwrap();
    group.bench_function("first_order_f32", |b| {
        let mut state = Default::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|i| first.tick(&mut state, black_box((i % 64) as f32 * 0.015)))
                .sum::<f32>()
        });
    });
    let second =
        SecondOrder::<f32>::peaking(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(6.0), RATE).unwrap();
    group.bench_function("second_order_f32", |b| {
        let mut state = SecondOrderState::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|i| second.tick(&mut state, black_box((i % 64) as f32 * 0.015)))
                .sum::<f32>()
        });
    });
    group.finish();
}

fn filters(c: &mut Criterion) {
    let mut group = c.benchmark_group("runner_512_frames");
    let low = SecondOrder::<f32>::lowpass(Hz::new(300.0), Q::BUTTERWORTH, RATE).unwrap();
    let high = SecondOrder::<f32>::lowpass(Hz::new(6_000.0), Q::BUTTERWORTH, RATE).unwrap();
    let input = [0.25f32; FRAMES];
    let mut output = [0.0f32; FRAMES];
    group.bench_function("second_order_at_rest", |b| {
        let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
        b.iter(|| {
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            filter.process(black_box(&mut block)).unwrap();
        });
    });
    group.bench_function("second_order_ramping", |b| {
        let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
        let mut flip = false;
        b.iter(|| {
            flip = !flip;
            filter.retarget(if flip { high } else { low });
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            filter.process(black_box(&mut block)).unwrap();
        });
    });
    group.bench_function("series_of_four_at_rest", |b| {
        let mut series = Series::<SecondOrder<f32>, 4>::new();
        for _ in 0..4 {
            series.push(low).unwrap();
        }
        let mut filter = Filter::new(ChannelCount::MONO, series, Samples::new(16));
        b.iter(|| {
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            filter.process(black_box(&mut block)).unwrap();
        });
    });
    group.finish();
}

criterion_group!(benches, ticks, filters);
criterion_main!(benches);
