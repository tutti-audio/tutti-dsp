//! The per-sample cost of the oversampler: a block of 512 frames up and down at each factor, in
//! `f32` and `f64`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{ChannelCount, Float, MaxBlock, Planes, PlanesMut};
use tutti_dsp_fir::{Oversampling, OversamplingFactor};
use tutti_units::{SampleRate, Samples};

const FRAMES: usize = 512;

fn bench_round_trip<F: Float>(c: &mut Criterion, name: &str) {
    let mut group = c.benchmark_group(format!("round_trip_512_frames_{name}"));
    for (factor_name, factor) in [
        ("x2", OversamplingFactor::X2),
        ("x4", OversamplingFactor::X4),
        ("x8", OversamplingFactor::X8),
    ] {
        let plan = Oversampling::new(factor)
            .plan(SampleRate::HZ_48000)
            .unwrap();
        let mut oversampler = plan.oversampler::<F>(
            ChannelCount::MONO,
            MaxBlock::new(Samples::new(FRAMES)).unwrap(),
        );
        let input: Vec<F> = (0..FRAMES)
            .map(|i| F::from_design(f64::from((i % 64) as u32) * 0.015))
            .collect();
        let mut output = vec![F::ZERO; FRAMES];
        group.bench_function(factor_name, |b| {
            b.iter(|| {
                oversampler
                    .upsample(&Planes::mono(black_box(&input)))
                    .unwrap();
                let (up, mut processed) = oversampler.oversampled();
                processed.plane_mut(0).copy_from_slice(up.plane(0));
                oversampler
                    .downsample(&mut PlanesMut::mono(&mut output))
                    .unwrap();
                black_box(output[FRAMES - 1])
            });
        });
    }
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_round_trip::<f32>(c, "f32");
    bench_round_trip::<f64>(c, "f64");
}

criterion_group!(oversampler, benches);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        oversampler();
        Criterion::default().configure_from_args().final_summary();
    });
}
