//! The per-sample cost of the sections and the filter: one block of 512 frames at `f32`, one
//! channel, for each section and for a filter at rest and in the middle of a ramp.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_section::{
    Filter, FirstOrder, IntegratorGain, SecondOrder, SecondOrderState, Series, SeriesFilter, Svf,
    SvfCoefficients, SvfState,
};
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
        let mut series = Series::with_capacity(4);
        for _ in 0..4 {
            series.push(low).unwrap();
        }
        let mut filter = SeriesFilter::new(ChannelCount::MONO, &series, Samples::new(16));
        b.iter(|| {
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            filter.process(black_box(&mut block)).unwrap();
        });
    });
    group.finish();
}

/// A cutoff that moves every sample over 512 frames: the redesign from the cutoff, the redesign
/// from a `g` the caller computed, a `Filter` retargeted and run one frame at a time, the biquad
/// redesigned, and the fixed filter as the floor.
fn per_sample_retarget(c: &mut Criterion) {
    let mut group = c.benchmark_group("per_sample_retarget_512_frames");
    let svf = Svf::<f32>::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, RATE).unwrap();
    let cutoff = |i: usize| 200.0 + (i % 64) as f64 * 100.0;
    group.bench_function("svf_designed_from_cutoff", |b| {
        let mut state = SvfState::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|i| {
                    let design =
                        Svf::<f32>::lowpass(Hz::new(cutoff(black_box(i))), Q::BUTTERWORTH, RATE)
                            .unwrap();
                    SvfCoefficients::from(design).tick(&mut state, 0.25)
                })
                .sum::<f32>()
        });
    });
    let gains: Vec<IntegratorGain> = (0..64)
        .map(|i| IntegratorGain::from_cutoff(Hz::new(cutoff(i)), RATE).unwrap())
        .collect();
    group.bench_function("svf_with_integrator_gain_from_table", |b| {
        let mut state = SvfState::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|i| {
                    let design = svf.with_integrator_gain(gains[black_box(i) % 64]);
                    SvfCoefficients::from(design).tick(&mut state, 0.25)
                })
                .sum::<f32>()
        });
    });
    group.bench_function("svf_with_integrator_gain_from_tan", |b| {
        let mut state = SvfState::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|i| {
                    let g =
                        IntegratorGain::from_cutoff(Hz::new(cutoff(black_box(i))), RATE).unwrap();
                    let design = svf.with_integrator_gain(g);
                    SvfCoefficients::from(design).tick(&mut state, 0.25)
                })
                .sum::<f32>()
        });
    });
    group.bench_function("svf_filter_retarget_one_frame_blocks", |b| {
        let mut filter = Filter::new(
            ChannelCount::MONO,
            SvfCoefficients::from(svf),
            Samples::new(1),
        );
        let input = [0.25f32];
        let mut output = [0.0f32];
        b.iter(|| {
            for i in 0..FRAMES {
                let design =
                    Svf::<f32>::lowpass(Hz::new(cutoff(black_box(i))), Q::BUTTERWORTH, RATE)
                        .unwrap();
                filter.retarget(SvfCoefficients::from(design));
                let mut block =
                    Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
                filter.process(&mut block).unwrap();
            }
        });
    });
    group.bench_function("svf_filter_retarget_16_frame_blocks", |b| {
        let mut filter = Filter::new(
            ChannelCount::MONO,
            SvfCoefficients::from(svf),
            Samples::new(16),
        );
        let input = [0.25f32; 16];
        let mut output = [0.0f32; 16];
        b.iter(|| {
            for i in 0..FRAMES / 16 {
                let design =
                    Svf::<f32>::lowpass(Hz::new(cutoff(black_box(i))), Q::BUTTERWORTH, RATE)
                        .unwrap();
                filter.retarget(SvfCoefficients::from(design));
                let mut block =
                    Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
                filter.process(&mut block).unwrap();
            }
        });
    });
    group.bench_function("second_order_designed_from_cutoff", |b| {
        let mut state = SecondOrderState::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|i| {
                    let design = SecondOrder::<f32>::lowpass(
                        Hz::new(cutoff(black_box(i))),
                        Q::BUTTERWORTH,
                        RATE,
                    )
                    .unwrap();
                    design.tick(&mut state, 0.25)
                })
                .sum::<f32>()
        });
    });
    let fixed = SvfCoefficients::from(svf);
    group.bench_function("svf_fixed_coefficients", |b| {
        let mut state = SvfState::default();
        b.iter(|| {
            (0..FRAMES)
                .map(|_| fixed.tick(&mut state, black_box(0.25)))
                .sum::<f32>()
        });
    });
    group.finish();
}

criterion_group!(benches, ticks, filters, per_sample_retarget);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
