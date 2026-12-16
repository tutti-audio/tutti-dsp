//! The per-sample cost of the convolver: a block of 512 frames through an impulse response of 48000
//! taps (a second at 48 kHz), partitioned at 512 frames, with and without the direct head.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{Convolver, IrSpectra};
use tutti_units::Samples;

const FRAMES: usize = 512;

fn bench_block(c: &mut Criterion) {
    let ir: Vec<f32> = (0..48_000)
        .map(|n| libm::exp(-f64::from(n) / 8_000.0) as f32 * if n % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut group = c.benchmark_group("block_512_frames_ir_48000");
    for (name, zero_latency) in [("partitioned", false), ("zero_latency", true)] {
        let ir = Planes::mono(&ir);
        let spectra = Arc::new(if zero_latency {
            IrSpectra::zero_latency(&ir, Samples::new(FRAMES)).unwrap()
        } else {
            IrSpectra::new(&ir, Samples::new(FRAMES)).unwrap()
        });
        let mut convolver = Convolver::<f32>::new(ChannelCount::MONO, &spectra);
        let input = vec![0.25f32; FRAMES];
        let mut output = vec![0.0f32; FRAMES];
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut block = Block::new(
                    Planes::mono(black_box(&input)),
                    PlanesMut::mono(&mut output),
                )
                .unwrap();
                convolver.process(&mut block).unwrap();
                black_box(output[FRAMES - 1])
            });
        });
    }
    group.finish();
}

criterion_group!(convolver, bench_block);
criterion_main!(convolver);
