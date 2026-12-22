//! A wavetable oscillator steps, is retuned and restarted without allocating (the table is built
//! before, which allocates).

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{Wavetable, WavetableOscillator, WavetableStep};
use tutti_units::{Hz, Normalized, SampleRate};

#[test]
fn an_oscillator_runs_its_blocks_without_allocating() {
    let saw: Vec<f32> = (0..1_024).map(|i| 2.0 * i as f32 / 1_024.0 - 1.0).collect();
    let ramp: Vec<f32> = (0..1_024).map(|i| i as f32 / 1_024.0).collect();
    let table = Arc::new(Wavetable::new(&[&saw, &ramp]).unwrap());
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
    });
}
