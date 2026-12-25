//! The per-sample cost of the processors: one block of 512 frames at `f32`, stereo.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{
    ChannelWeight, ChannelWeights, CompressorCurve, DynamicEq, DynamicEqControls, DynamicEqSignals,
    Dynamics, DynamicsSignals, EnvelopeFilter, EnvelopeFilterControls, EnvelopeFilterSignals,
    FilterResponse, Gate, GateControls, GateSignals, Limiter, LimiterControls, LimiterSignals,
    Lookahead, LoudnessMeter, Multiband, MultibandControls, MultibandSignals, TruePeakMeter,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_recursive_design::{CrossoverDesign, MAX_SPLITS};
use tutti_units::{CompressionRatio, Db, Hz, SampleRate, Samples, Seconds};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn run(mut process: impl FnMut(&mut Block<'_, f32>), input: &[f32], output: &mut [f32]) {
    let mut block = Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    process(&mut block);
    black_box(&mut block);
}

fn processors(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_512_frames_stereo");
    let input: Vec<f32> = (0..2 * FRAMES)
        .map(|i| 0.9 * ((i * 37 % 101) as f32 / 50.0 - 1.0))
        .collect();
    let mut output = vec![0.0f32; 2 * FRAMES];

    let curve = CompressorCurve::new(
        Db::new(-24.0),
        Some(CompressionRatio::new(4.0).unwrap()),
        Db::new(0.0),
    )
    .unwrap();
    let mut compressor =
        Dynamics::<f32, _>::new(ChannelCount::STEREO, RATE, Samples::new(240), curve);
    let zeros = vec![0.0f32; FRAMES];
    let still = Modulation {
        law: Offset::Linear,
        frames: &zeros[..],
    };
    let undriven = DynamicsSignals {
        threshold: still,
        makeup: still,
        attack: still,
        release: still,
    };
    group.bench_function("compressor", |b| {
        b.iter(|| {
            run(
                |block| {
                    let key = block.input();
                    compressor.process(undriven, key, block).unwrap();
                },
                &input,
                &mut output,
            );
        });
    });

    let mut gate = Gate::<f32>::new(ChannelCount::STEREO, RATE, Samples::new(240));
    gate.retarget(&GateControls::default()).unwrap();
    group.bench_function("gate", |b| {
        b.iter(|| {
            run(
                |block| {
                    let key = block.input();
                    let signals = GateSignals {
                        threshold: still,
                        attack: still,
                        release: still,
                        hold: still,
                        range: still,
                    };
                    gate.process(signals, key, block).unwrap();
                },
                &input,
                &mut output,
            );
        });
    });

    let limiting = LimiterSignals {
        threshold: still,
        ceiling: still,
        release: still,
    };
    let lookahead = Lookahead::new(Seconds::new(0.002)).unwrap();
    let mut sample = Limiter::<f32>::new(ChannelCount::STEREO, RATE, lookahead);
    sample.retarget(&LimiterControls::DEFAULT).unwrap();
    group.bench_function("limiter_sample_peak", |b| {
        b.iter(|| {
            run(
                |block| sample.process(limiting, block).unwrap(),
                &input,
                &mut output,
            );
        });
    });
    let mut exact = Limiter::<f32>::true_peak(ChannelCount::STEREO, RATE, lookahead).unwrap();
    exact.retarget(&LimiterControls::DEFAULT).unwrap();
    group.bench_function("limiter_true_peak", |b| {
        b.iter(|| {
            run(
                |block| exact.process(limiting, block).unwrap(),
                &input,
                &mut output,
            );
        });
    });

    let mut eq = DynamicEq::<f32>::new(ChannelCount::STEREO, RATE, Samples::new(16)).unwrap();
    eq.retarget(&DynamicEqControls {
        threshold: Db::new(-30.0),
        ratio: Some(CompressionRatio::new(4.0).unwrap()),
        ..DynamicEqControls::default()
    })
    .unwrap();
    group.bench_function("dynamic_eq", |b| {
        b.iter(|| {
            run(
                |block| {
                    let key = block.input();
                    let signals = DynamicEqSignals {
                        centre: still,
                        q: still,
                        threshold: still,
                        attack: still,
                        release: still,
                        range: still,
                    };
                    eq.process(signals, key, block).unwrap();
                },
                &input,
                &mut output,
            );
        });
    });

    let mut wah = EnvelopeFilter::<f32>::new(
        ChannelCount::STEREO,
        RATE,
        FilterResponse::LowPass,
        Samples::new(16),
    )
    .unwrap();
    wah.retarget(&EnvelopeFilterControls::default()).unwrap();
    group.bench_function("envelope_filter", |b| {
        let signals = EnvelopeFilterSignals {
            base: still,
            depth: still,
            q: still,
            attack: still,
            release: still,
        };
        b.iter(|| {
            run(
                |block| wah.process(signals, block).unwrap(),
                &input,
                &mut output,
            );
        });
    });

    let design = CrossoverDesign::new(&[Hz::new(200.0), Hz::new(2_000.0)], RATE).unwrap();
    let mut multiband = Multiband::<f32>::new(
        ChannelCount::STEREO,
        design,
        Samples::new(240),
        Samples::new(16),
    )
    .unwrap();
    multiband.retarget(&MultibandControls::new(design)).unwrap();
    group.bench_function("multiband_three_bands", |b| {
        b.iter(|| {
            run(
                |block| {
                    let bands = [undriven; CrossoverDesign::MAX_BANDS];
                    let splits = [still; MAX_SPLITS];
                    multiband
                        .process(MultibandSignals { splits, bands }, block)
                        .unwrap()
                },
                &input,
                &mut output,
            )
        });
    });

    let weights = ChannelWeights::new([ChannelWeight::Unity, ChannelWeight::Unity]).unwrap();
    let mut loudness = LoudnessMeter::<f32>::new(RATE, &weights).unwrap();
    group.bench_function("loudness_meter", |b| {
        b.iter(|| {
            loudness
                .process(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                .unwrap()
        });
    });
    let mut true_peak = TruePeakMeter::<f32>::new(ChannelCount::STEREO);
    group.bench_function("true_peak_meter", |b| {
        b.iter(|| {
            true_peak
                .process(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                .unwrap()
        });
    });
    group.finish();
}

criterion_group!(benches, processors);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
