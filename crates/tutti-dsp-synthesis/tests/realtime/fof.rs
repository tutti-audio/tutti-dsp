//! A Fof oscillator ticks, retargets and restarts without allocating, with its grain slots full.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{Fof, FofControls, MaxGrains};
use tutti_units::{Hz, SampleRate, Seconds};

#[test]
fn an_oscillator_runs_without_allocating() {
    let controls = |formant| FofControls {
        formant: Hz::new(formant),
        bandwidth: Hz::new(100.0),
        rise: Seconds::new(0.002),
        duration: Seconds::new(0.05),
    };
    let mut fof = Fof::new(
        SampleRate::HZ_48000,
        MaxGrains::new(4).unwrap(),
        &controls(800.0),
    );
    assert_no_alloc(|| {
        let mut sum = 0.0f32;
        for n in 0..20_000u32 {
            if n % 500 == 0 {
                fof.retarget(&controls(600.0 + f64::from(n) / 20.0));
            }
            // A fundamental high enough to fill the four slots and drop grains.
            sum += fof.tick::<f32>(Hz::new(300.0 + f64::from(n) / 400.0));
        }
        assert!(fof.losses().dropped() > 0);
        fof.tick::<f32>(Hz::new(f64::NAN));
        fof.restart();
        assert!(sum.is_finite());
    });
}
