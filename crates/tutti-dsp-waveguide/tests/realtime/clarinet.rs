//! A clarinet processes, retunes and resets after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_waveguide::{
    Clarinet, ClarinetControls, LowestPitch, ReedClosure, ReedSlope, ReedTable, ReflectionPole,
};
use tutti_units::{Hz, SampleRate};

#[test]
fn a_clarinet_is_blown_retuned_and_reset_without_allocating() {
    let mut clarinet = Clarinet::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for round in 0..200 {
            clarinet.retarget(&ClarinetControls {
                frequency: Hz::new(if round % 2 == 0 { 110.0 } else { 5_000.0 }),
                reed: ReedTable::new(
                    ReedClosure::new(0.3 + 0.003 * f64::from(round)).unwrap(),
                    ReedSlope::new(1.0 + 0.01 * f64::from(round)).unwrap(),
                ),
                reflection: ReflectionPole::new(-0.5 - 0.002 * f64::from(round)).unwrap(),
            });
            block.fill(0.8);
            if round == 100 {
                block[3] = f32::NAN;
            }
            clarinet.process(&mut block);
            let _ = (clarinet.tuning(), clarinet.trip_gain());
            let _ = clarinet.tick(0.7);
        }
        clarinet.reset();
    });
    assert!(clarinet.is_finite());
}
