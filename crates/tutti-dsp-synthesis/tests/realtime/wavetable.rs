//! A wavetable oscillator steps, is retuned and restarted without allocating (the table is built
//! before, which allocates).

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{
    TableSize, Wavetable, WavetableOscillator, WavetablePhase, WavetableStep,
};
use tutti_units::{Hz, Normalized, PhaseIncrement, SampleRate};

#[test]
fn an_oscillator_runs_its_blocks_without_allocating() {
    // Two waveforms of nine levels: what plays does not matter here, only that it allocates nothing.
    let levels: Vec<f32> = (0..2 * 9 * 1_024)
        .map(|i| (i % 1_024) as f32 / 1_024.0)
        .collect();
    let size = TableSize::new(1_024).unwrap();
    let table = Arc::new(Wavetable::from_levels(size, levels).unwrap());
    let mut oscillator = WavetableOscillator::new(table.clone());
    let mut block = [0.0f32; 128];
    let rate = SampleRate::HZ_48000;
    assert_no_alloc(|| {
        for k in 0..100 {
            let step = WavetableStep::new(
                &table,
                Hz::new(20.0 * 1.07_f64.powi(k)),
                rate,
                Normalized::new(f64::from(k) / 100.0).unwrap(),
            );
            oscillator.process(step, &mut block);
        }
        let step = WavetableStep::new(&table, Hz::new(f64::NAN), rate, Normalized::MAX);
        oscillator.process(step, &mut block);
        oscillator.restart();
        // A phase of its own, over a table it does not own.
        let mut phase = WavetablePhase::new();
        for k in 0..100 {
            let step = WavetableStep::signed(&table, Hz::new(-200.0), rate, Normalized::MIN);
            let offset = PhaseIncrement::new(f64::from(k) / 100.0);
            block[0] = phase.tick_modulated(&table, step, offset);
        }
    });
}
