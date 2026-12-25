//! The oscillator's per-sample cost: one block of `tick` for each waveform, at `f32` and `f64`, and
//! of the pulse and the synced oscillator.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_dsp_oscillator::{
    Lfo, LfoWave, Oscillator, OscillatorStep, OscillatorWave, PulseOscillator, SyncedOscillator,
};
use tutti_units::{Hz, Normalized, SampleRate, Samples};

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
            let mut oscillator = Oscillator::new(wave);
            b.iter(|| {
                (0..FRAMES)
                    .map(|_| oscillator.tick(black_box(step32)))
                    .sum::<f32>()
            });
        });
        group.bench_function(format!("{name}_f64"), |b| {
            let mut oscillator = Oscillator::new(wave);
            b.iter(|| {
                (0..FRAMES)
                    .map(|_| oscillator.tick(black_box(step64)))
                    .sum::<f64>()
            });
        });
    }
    let width = Normalized::new(0.3).unwrap();
    let step32 = OscillatorStep::<f32>::new(Hz::new(1_234.5), rate);
    group.bench_function("pulse_f32", |b| {
        let mut oscillator = PulseOscillator::new();
        b.iter(|| {
            (0..FRAMES)
                .map(|_| oscillator.tick(black_box(step32), width))
                .sum::<f32>()
        });
    });
    let master = OscillatorStep::<f32>::new(Hz::new(310.0), rate);
    group.bench_function("synced_saw_f32", |b| {
        let mut oscillator = SyncedOscillator::new(OscillatorWave::Saw);
        b.iter(|| {
            (0..FRAMES)
                .map(|_| oscillator.tick(black_box(master), black_box(step32)))
                .sum::<f32>()
        });
    });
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

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
