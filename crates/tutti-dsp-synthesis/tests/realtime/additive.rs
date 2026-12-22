//! A bank of partials renders, retargets, drops a partial past the Nyquist and restarts without
//! allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{AdditiveBank, AdditiveControls, Partial, Partials};
use tutti_units::{Amplitude, FrequencyRatio, Hz, SampleRate, Samples};

#[test]
fn a_bank_runs_its_blocks_without_allocating() {
    let partials: Vec<Partial> = (1..=64)
        .map(|h| {
            Partial::new(
                FrequencyRatio::new(f64::from(h)).unwrap(),
                Amplitude::new(1.0 / f64::from(h)).unwrap(),
            )
        })
        .collect();
    let mut bank = AdditiveBank::<f32>::new(
        Partials::try_from(&partials[..]).unwrap(),
        SampleRate::HZ_48000,
        Samples::new(480),
    );
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for k in 0..50 {
            bank.retarget(&AdditiveControls {
                frequency: Hz::new(100.0 + 90.0 * f64::from(k)),
                level: Amplitude::new(1.0 / (1.0 + f64::from(k % 3))).unwrap(),
            });
            bank.process(&mut block);
        }
        bank.restart();
        bank.retarget(&AdditiveControls {
            frequency: Hz::new(f64::NAN),
            ..AdditiveControls::DEFAULT
        });
        bank.process(&mut block);
    });
}
