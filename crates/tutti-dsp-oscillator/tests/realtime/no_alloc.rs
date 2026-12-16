//! An oscillator of every wave ticks without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_oscillator::{Lfo, LfoWave, Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Hz, SampleRate, Samples};

#[test]
fn an_oscillator_ticks_without_allocating() {
    let mut oscillators = [
        Oscillator::new(OscillatorWave::Sine),
        Oscillator::new(OscillatorWave::Saw),
        Oscillator::new(OscillatorWave::Square),
        Oscillator::new(OscillatorWave::Triangle),
    ];
    let step = OscillatorStep::<f32>::new(Hz::new(1_234.5), SampleRate::HZ_48000);
    let mut peak = 0.0f32;
    assert_no_alloc(|| {
        for osc in &mut oscillators {
            for _ in 0..4_800 {
                peak = peak.max(osc.tick(step).abs());
            }
        }
    });
    assert!(peak > 0.9 && peak < 1.1, "{peak}");
}

#[test]
fn an_lfo_advances_and_reads_without_allocating() {
    let mut lfo = Lfo::new(LfoWave::Triangle, Hz::new(5.0), SampleRate::HZ_48000);
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for _ in 0..10_000 {
            lfo.advance(Samples::new(16));
            peak = peak.max(lfo.value().get().abs());
        }
    });
    assert!(peak > 0.9, "{peak}");
}
