//! The per-sample cost of the delay line: one block of 512 frames at `f32` and `f64`, for the
//! feedback `tick` at a whole and a fractional delay in each mode, and for a bare `push`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_units::{ReadPosition, Real, Samples};

const FRAMES: usize = 512;

fn position(frames: f64) -> ReadPosition {
    ReadPosition::new((frames * ReadPosition::COUNTS_PER_FRAME).round() as u64)
}

fn bench_tick<F: Real>(c: &mut Criterion, name: &str) {
    let mut group = c.benchmark_group(format!("tick_512_frames_{name}"));
    for (mode_name, mode) in [
        ("nearest", InterpolationMode::Nearest),
        ("linear", InterpolationMode::Linear),
        ("cubic", InterpolationMode::CubicHermite),
    ] {
        for (at_name, delay) in [("whole", 4_800.0), ("fractional", 4_800.3)] {
            let mut line = DelayLine::<F>::new(Samples::new(9_600));
            let delay = position(delay);
            let feedback = F::from_design(0.5);
            group.bench_function(format!("{mode_name}_{at_name}"), |b| {
                b.iter(|| {
                    let mut sum = F::ZERO;
                    for i in 0..FRAMES {
                        let x = F::from_design(f64::from((i % 64) as u32) * 0.015);
                        sum += line.tick(black_box(x), delay, feedback, mode);
                    }
                    sum
                });
            });
        }
    }
    group.finish();
}

fn bench_push(c: &mut Criterion) {
    let mut group = c.benchmark_group("push_512_frames");
    let mut line = DelayLine::<f32>::new(Samples::new(9_600));
    group.bench_function("f32", |b| {
        b.iter(|| {
            for i in 0..FRAMES {
                line.push(black_box((i % 64) as f32 * 0.015));
            }
        });
    });
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_tick::<f32>(c, "f32");
    bench_tick::<f64>(c, "f64");
    bench_push(c);
}

criterion_group!(group, benches);
criterion_main!(group);
