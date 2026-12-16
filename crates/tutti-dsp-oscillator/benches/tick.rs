//! The oscillator's per-sample cost: one block of `tick` for each waveform, at `f32` and `f64`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_dsp_oscillator::{Lfo, LfoWave, Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Hz, SampleRate, Samples};

const FRAMES: usize = 512;

fn ticks(c: &mut Criterion) {
    let rate = SampleRate::HZ_48000;
    let mut group = c.benchmark_group("tick_512_frames");
    for (name, wave) in [
        ("sine", OscillatorWave::Sine),
        ("saw", OscillatorWave::Saw),
        ("square", OscillatorWave::Square),
        ("triangle", OscillatorWave::Triangle),
    ] {
        let step32 = OscillatorStep::<f32>::new(Hz::new(1_234.5), rate);
        let step64 = OscillatorStep::<f64>::new(Hz::new(1_234.5), rate);
        group.bench_function(format!("{name}_f32"), |b| {
            let mut osc = Oscillator::new(wave);
            b.iter(|| {
                (0..FRAMES)
                    .map(|_| osc.tick(black_box(step32)))
                    .sum::<f32>()
            });
        });
        group.bench_function(format!("{name}_f64"), |b| {
            let mut osc = Oscillator::new(wave);
            b.iter(|| {
                (0..FRAMES)
                    .map(|_| osc.tick(black_box(step64)))
                    .sum::<f64>()
            });
        });
    }
    group.finish();
    let mut group = c.benchmark_group("lfo");
    for (name, wave) in [("sine", LfoWave::Sine), ("triangle", LfoWave::Triangle)] {
        group.bench_function(format!("advance_and_value_{name}"), |b| {
            let mut lfo = Lfo::new(wave, Hz::new(5.0), rate);
            b.iter(|| {
                lfo.advance(Samples::new(16));
                lfo.value().get()
            });
        });
    }
    group.finish();
}

criterion_group!(benches, ticks);
criterion_main!(benches);
