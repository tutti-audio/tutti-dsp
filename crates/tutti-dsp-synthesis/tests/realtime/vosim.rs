//! A Vosim oscillator ticks, retargets and restarts without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{PulseCount, Vosim, VosimControls};
use tutti_units::{Hz, Normalized, SampleRate};

#[test]
fn an_oscillator_runs_without_allocating() {
    let controls = |formant| VosimControls {
        formant: Hz::new(formant),
        pulses: PulseCount::new(5).unwrap(),
        decay: Normalized::new(0.8).unwrap(),
    };
    let mut vosim = Vosim::new(SampleRate::HZ_48000, &controls(800.0));
    assert_no_alloc(|| {
        let mut sum = 0.0f32;
        for n in 0..20_000u32 {
            if n % 500 == 0 {
                vosim.retarget(&controls(600.0 + f64::from(n) / 20.0));
            }
            sum += vosim.tick::<f32>(Hz::new(90.0 + f64::from(n) / 400.0));
        }
        vosim.tick::<f32>(Hz::new(f64::NAN));
        vosim.restart();
        assert!(sum.is_finite());
    });
}
