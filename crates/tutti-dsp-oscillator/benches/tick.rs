//! The oscillator's per-sample cost: one block of `tick` for each waveform, at `f32` and `f64`, and
//! of the pulse and the synced oscillator; and a block of a unison into a stereo pair, against the
//! same copies as separate oscillators.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_dsp_oscillator::{
    Lfo, LfoWave, Oscillator, OscillatorStep, OscillatorWave, PulseOscillator, SyncedOscillator,
    UnisonCopies, UnisonOscillator, UnisonTarget, UnisonWave,
};
use tutti_units::{Gain, Hz, Normalized, SampleRate, Samples};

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

/// The steps and gains of eight copies around 1234.5 Hz.
fn unison_target() -> UnisonTarget {
    let mut target = UnisonTarget::default();
    for i in 0..8 {
        let frequency = Hz::new(1_234.5 * (1.0 + 0.003 * i as f64));
        target.steps[i] = OscillatorStep::new(frequency, SampleRate::HZ_48000);
        (target.left[i], target.right[i]) = (Gain::new(0.3), Gain::new(0.2));
    }
    target
}

fn unison(c: &mut Criterion) {
    let mut group = c.benchmark_group("unison_512_frames");
    let target = unison_target();
    let mut left = [0.0f32; FRAMES];
    let mut right = [0.0f32; FRAMES];
    for (name, wave) in [
        ("sine", UnisonWave::Sine),
        ("saw", UnisonWave::Saw),
        ("pulse", UnisonWave::Pulse),
        ("triangle", UnisonWave::Triangle),
    ] {
        for copies in [1u8, 7] {
            group.bench_function(format!("{name}_{copies}_stereo"), |b| {
                let mut oscillator = UnisonOscillator::new(UnisonCopies::new(copies).unwrap());
                oscillator.set(black_box(&target));
                b.iter(|| {
                    oscillator.mix_into(wave, &mut left, &mut right);
                    black_box((&mut left, &mut right));
                });
            });
        }
    }
    group.bench_function("saw_1_mono", |b| {
        let mut oscillator = UnisonOscillator::new(UnisonCopies::new(1).unwrap());
        oscillator.set(black_box(&target));
        b.iter(|| {
            oscillator.mix_mono_into(UnisonWave::Saw, &mut left);
            black_box(&mut left);
        });
    });
    // As a voice drives it: a new ramp every 16 frames.
    group.bench_function("saw_7_stereo_ramped_16", |b| {
        let mut oscillator = UnisonOscillator::new(UnisonCopies::new(7).unwrap());
        b.iter(|| {
            for (l, r) in left.chunks_mut(16).zip(right.chunks_mut(16)) {
                oscillator.ramp_to(black_box(&target), Samples::new(16));
                oscillator.mix_into(UnisonWave::Saw, l, r);
            }
            black_box((&mut left, &mut right));
        });
    });
    // The same seven saws as separate oscillators.
    group.bench_function("seven_oscillators_saw_stereo", |b| {
        let mut oscillators = [Oscillator::new(OscillatorWave::Saw); 7];
        b.iter(|| {
            let steps = black_box(&target.steps);
            for (l, r) in left.iter_mut().zip(&mut right) {
                for (i, oscillator) in oscillators.iter_mut().enumerate() {
                    let y = oscillator.tick(steps[i]);
                    *l += y * target.left[i].get() as f32;
                    *r += y * target.right[i].get() as f32;
                }
            }
            black_box((&mut left, &mut right));
        });
    });
    group.finish();
}

criterion_group!(benches, ticks, unison);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
