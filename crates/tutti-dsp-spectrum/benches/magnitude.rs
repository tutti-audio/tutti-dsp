//! The magnitude of a 2048-bin frame: `libm::hypot` through `magnitude` against `Complex::norm`
//! (the standard library's `hypot`), at `f32` and `f64`, and the phase against `Complex::arg`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use num_complex::Complex;
use tutti_dsp_spectrum::{magnitude, phase};

const BINS: usize = 2048;

fn frame<F: From<f32>>() -> Vec<Complex<F>> {
    (0..BINS)
        .map(|k| {
            let k = k as f32;
            Complex::new(
                F::from((k * 0.37).sin() * 3.0),
                F::from((k * 0.11).cos() * 2.0),
            )
        })
        .collect()
}

fn magnitudes(c: &mut Criterion) {
    let (f32s, f64s) = (frame::<f32>(), frame::<f64>());
    let mut group = c.benchmark_group("magnitude_2048_bins");
    group.bench_function("f32_libm_hypot", |b| {
        b.iter(|| {
            f32s.iter()
                .map(|&bin| magnitude(black_box(bin)))
                .sum::<f64>()
        });
    });
    group.bench_function("f32_complex_norm", |b| {
        b.iter(|| {
            f32s.iter()
                .map(|&bin| f64::from(black_box(bin).norm()))
                .sum::<f64>()
        });
    });
    group.bench_function("f64_libm_hypot", |b| {
        b.iter(|| {
            f64s.iter()
                .map(|&bin| magnitude(black_box(bin)))
                .sum::<f64>()
        });
    });
    group.bench_function("f64_complex_norm", |b| {
        b.iter(|| f64s.iter().map(|&bin| black_box(bin).norm()).sum::<f64>());
    });
    group.bench_function("f64_libm_atan2", |b| {
        b.iter(|| {
            f64s.iter()
                .map(|&bin| phase(black_box(bin)).get())
                .sum::<f64>()
        });
    });
    group.bench_function("f64_complex_arg", |b| {
        b.iter(|| f64s.iter().map(|&bin| black_box(bin).arg()).sum::<f64>());
    });
    group.finish();
}

criterion_group!(benches, magnitudes);
criterion_main!(benches);
