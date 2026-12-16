//! A pole steps per sample without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{SampleRate, Seconds};

#[test]
fn smoothing_steps_without_allocating() {
    let pole = OnePole::<f32>::from_time_constant(Seconds::new(0.01), SampleRate::HZ_48000);
    let mut smoothed = OnePoleState::ZERO;
    assert_no_alloc(|| {
        for i in 0..10_000 {
            let target = if (i / 500) % 2 == 0 { 1.0 } else { 0.0 };
            pole.step(&mut smoothed, target);
        }
    });
    assert!(smoothed.get() > 0.0);
}
