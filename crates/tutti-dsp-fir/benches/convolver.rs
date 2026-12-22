//! The per-sample cost of the convolver: a block of 512 frames through an impulse response of 48000
//! taps (a second at 48 kHz), partitioned at 512 frames, with and without the direct head; and the
//! longest single call of 64 frames through a response of 240000 taps (five seconds), partitioned
//! at 1024: the call that completes a partition carries the transforms and the sum, and is the one
//! a deadline meets.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{Convolver, PartitionedResponse};
use tutti_units::{Real, SampleRate, Samples};

const FRAMES: usize = 512;

fn bench_block(c: &mut Criterion) {
    let impulse_response: Vec<f32> = (0..48_000)
        .map(|n| Real::exp(-f64::from(n) / 8_000.0) as f32 * if n % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut group = c.benchmark_group("block_512_frames_ir_48000");
    for (name, zero_latency) in [("partitioned", false), ("zero_latency", true)] {
        let impulse_response = Planes::mono(&impulse_response);
        let spectra = Arc::new(if zero_latency {
            PartitionedResponse::zero_latency(
                &impulse_response,
                SampleRate::HZ_48000,
                Samples::new(FRAMES),
            )
            .unwrap()
        } else {
            PartitionedResponse::new(
                &impulse_response,
                SampleRate::HZ_48000,
                Samples::new(FRAMES),
            )
            .unwrap()
        });
        let mut convolver =
            Convolver::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &spectra).unwrap();
        let input = vec![0.25f32; FRAMES];
        let mut output = vec![0.0f32; FRAMES];
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut block = Block::new(
                    Planes::mono(black_box(&input)),
                    PlanesMut::mono(&mut output),
                )
                .unwrap();
                convolver.process(&spectra, &mut block).unwrap();
                black_box(output[FRAMES - 1])
            });
        });
    }
    group.finish();
}

/// The longest call of a 64-frame block, as the time of one iteration: a call that completes a
/// partition costs a transform pair and the sum over every partition, several times the others.
fn bench_longest_call(c: &mut Criterion) {
    const BLOCK: usize = 64;
    let impulse_response: Vec<f32> = (0..240_000)
        .map(|n| Real::exp(-f64::from(n) / 40_000.0) as f32 * if n % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let spectra = Arc::new(
        PartitionedResponse::new(
            &Planes::mono(&impulse_response),
            SampleRate::HZ_48000,
            Samples::new(1024),
        )
        .unwrap(),
    );
    let mut convolver =
        Convolver::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &spectra).unwrap();
    let input = vec![0.25f32; BLOCK];
    let mut output = vec![0.0f32; BLOCK];
    let mut group = c.benchmark_group("longest_call_64_frames_ir_240000");
    group.bench_function("partition_1024", |b| {
        b.iter_custom(|iters| {
            let mut worst = Duration::ZERO;
            for _ in 0..iters {
                let mut block = Block::new(
                    Planes::mono(black_box(&input)),
                    PlanesMut::mono(&mut output),
                )
                .unwrap();
                let start = Instant::now();
                convolver.process(&spectra, &mut block).unwrap();
                worst = worst.max(start.elapsed());
                black_box(output[BLOCK - 1]);
            }
            // Criterion divides by `iters`: the figure of one iteration is the longest call.
            worst * u32::try_from(iters).unwrap_or(u32::MAX)
        });
    });
    group.finish();
}

criterion_group!(convolver, bench_block, bench_longest_call);
criterion_main!(convolver);
