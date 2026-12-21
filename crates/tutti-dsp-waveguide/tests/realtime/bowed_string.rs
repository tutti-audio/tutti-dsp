//! A bowed string processes, retunes, moves its bow and is reset after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_waveguide::{BowedControls, BowedString, CaptureVelocity, LowestPitch};
use tutti_units::{Hz, Normalized, SampleRate, Samples, Seconds};

#[test]
fn a_string_is_bowed_retuned_and_reset_without_allocating() {
    let mut string = BowedString::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for round in 0..200 {
            let controls = BowedControls {
                frequency: Hz::new(if round % 2 == 0 { 110.0 } else { 5_000.0 }),
                decay: Some(Seconds::new(1.0)),
                bow: Normalized::new(0.1 + 0.004 * f64::from(round)).unwrap(),
                pickup: Normalized::new(0.9 - 0.004 * f64::from(round)).unwrap(),
                capture: CaptureVelocity::new(0.5).unwrap(),
            };
            if round % 2 == 0 {
                string.retarget(&controls);
            } else {
                string.retarget_in(&controls, Samples::new(100));
            }
            block.fill(0.2);
            if round == 100 {
                block[3] = f32::NAN;
            }
            let force = Normalized::new(f64::from(round % 10) / 10.0).unwrap();
            string.process(&mut block, force);
            let _ = (
                string.tail(tutti_dsp_lti::TAIL_FLOOR),
                string.tuning(),
                string.taps(),
            );
            let _ = string.tick(0.1, force);
        }
        string.reset();
    });
    assert!(string.is_finite());
}
