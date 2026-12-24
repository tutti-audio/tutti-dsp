//! The per-sample cost of the strings and the clarinet: one block of 512 frames at `f32` and `f64`, a
//! Karplus-Strong string and a waveguide string at 220 Hz and 48 kHz, ringing on a noise burst, a
//! bowed string at a steady bow and a brass at a steady blow (each at the sample rate and oversampled
//! 2, 4 and 8 times), a clarinet at a steady blow, and a struck note of three strings ringing and
//! struck once a block.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::Float;
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_waveguide::{
    BowedControls, BowedString, Brass, BrassControls, Clarinet, ClarinetControls, HammerControls,
    HighestPitch, KarplusStrong, KarplusStrongControls, LowestPitch, StrikeSpeed, StringCount,
    StruckString, WaveguideControls, WaveguideString,
};
use tutti_units::{Hz, Normalized, SampleRate};

const FRAMES: usize = 512;

fn bench_strings<F: Float>(c: &mut Criterion, name: &str) {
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
    let highest = HighestPitch::new(Hz::new(6_000.0)).unwrap();
    let force = Normalized::new(0.9).unwrap();
    for (label, factor) in [
        ("bowed_string", None),
        ("bowed_string_2x", Some(OversamplingFactor::X2)),
        ("bowed_string_4x", Some(OversamplingFactor::X4)),
        ("bowed_string_8x", Some(OversamplingFactor::X8)),
    ] {
        let mut bowed =
            BowedString::<F>::with_oversampling(LowestPitch::DEFAULT, highest, rate, factor);
        bowed.retarget(&BowedControls::DEFAULT);
        group.bench_function(label, |b| {
            b.iter(|| {
                let mut sum = F::ZERO;
                for _ in 0..FRAMES {
                    sum += bowed.tick(black_box(F::from_design(0.2)), force);
                }
                sum
            });
        });
    }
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
    for (label, factor) in [
        ("brass", None),
        ("brass_2x", Some(OversamplingFactor::X2)),
        ("brass_4x", Some(OversamplingFactor::X4)),
        ("brass_8x", Some(OversamplingFactor::X8)),
    ] {
        let mut brass = Brass::<F>::with_oversampling(LowestPitch::DEFAULT, highest, rate, factor);
        brass.retarget(&BrassControls::DEFAULT);
        group.bench_function(label, |b| {
            b.iter(|| {
                let mut sum = F::ZERO;
                for _ in 0..FRAMES {
                    sum += brass.tick(black_box(F::from_design(0.5)));
                }
                sum
            });
        });
    }
    let top = HighestPitch::new(Hz::new(500.0)).unwrap();
    let mut struck = StruckString::<F>::new(LowestPitch::DEFAULT, top, StringCount::Three, rate);
    let mut block = [F::ZERO; FRAMES];
    struck.strike(&HammerControls::DEFAULT, StrikeSpeed::NEUTRAL);
    struck.process(&mut block);
    group.bench_function("struck_string_ringing", |b| {
        b.iter(|| {
            struck.process(black_box(&mut block));
            block[FRAMES - 1]
        });
    });
    group.bench_function("struck_string_struck", |b| {
        b.iter(|| {
            struck.strike(&HammerControls::DEFAULT, black_box(StrikeSpeed::NEUTRAL));
            struck.process(black_box(&mut block));
            block[FRAMES - 1]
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
