//! The per-sample cost of the strings and the clarinet: one block of 512 frames at `f32` and `f64`, a
//! Karplus-Strong string and a waveguide string at 220 Hz and 48 kHz, ringing on a noise burst, a
//! bowed string at a steady bow and a clarinet at a steady blow.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_dsp_waveguide::{
    BowedControls, BowedString, Clarinet, ClarinetControls, KarplusStrong, KarplusStrongControls,
    LowestPitch, WaveguideControls, WaveguideString,
};
use tutti_units::{Normalized, Real, SampleRate};

const FRAMES: usize = 512;

fn bench_strings<F: Real>(c: &mut Criterion, name: &str) {
    let rate = SampleRate::HZ_48000;
    let mut group = c.benchmark_group(format!("string_512_frames_{name}"));
    let mut karplus = KarplusStrong::<F>::new(LowestPitch::DEFAULT, rate);
    karplus.retarget(&KarplusStrongControls::DEFAULT);
    group.bench_function("karplus_strong", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for i in 0..FRAMES {
                let x = F::from_design(f64::from((i % 64) as u32) * 0.015 - 0.5);
                sum += karplus.tick(black_box(x));
            }
            sum
        });
    });
    let mut waveguide = WaveguideString::<F>::new(LowestPitch::DEFAULT, rate);
    waveguide.retarget(&WaveguideControls::DEFAULT);
    group.bench_function("waveguide_string", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for i in 0..FRAMES {
                let x = F::from_design(f64::from((i % 64) as u32) * 0.015 - 0.5);
                sum += waveguide.tick(black_box(x));
            }
            sum
        });
    });
    let mut bowed = BowedString::<F>::new(LowestPitch::DEFAULT, rate);
    bowed.retarget(&BowedControls::DEFAULT);
    let force = Normalized::new(0.9).unwrap();
    group.bench_function("bowed_string", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for _ in 0..FRAMES {
                sum += bowed.tick(black_box(F::from_design(0.2)), force);
            }
            sum
        });
    });
    let mut clarinet = Clarinet::<F>::new(LowestPitch::DEFAULT, rate);
    clarinet.retarget(&ClarinetControls::DEFAULT);
    group.bench_function("clarinet", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for _ in 0..FRAMES {
                sum += clarinet.tick(black_box(F::from_design(0.7)));
            }
            sum
        });
    });
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_strings::<f32>(c, "f32");
    bench_strings::<f64>(c, "f64");
}

criterion_group!(group, benches);
criterion_main!(group);
