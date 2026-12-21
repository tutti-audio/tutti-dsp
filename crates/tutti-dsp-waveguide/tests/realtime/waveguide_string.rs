//! A waveguide string processes, retunes, moves its positions, is re-plucked while ringing and
//! resets after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_waveguide::{LowestPitch, WaveguideControls, WaveguideString};
use tutti_units::{Hz, Normalized, SampleRate, Samples, Seconds};

#[test]
fn a_string_is_processed_retuned_and_replucked_without_allocating() {
    let mut string = WaveguideString::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for round in 0..200 {
            let controls = WaveguideControls {
                frequency: Hz::new(if round % 2 == 0 { 110.0 } else { 5_000.0 }),
                decay: Some(Seconds::new(1.0)),
                excitation: Normalized::new(0.1 + 0.004 * f64::from(round)).unwrap(),
                pickup: Normalized::new(0.9 - 0.004 * f64::from(round)).unwrap(),
            };
            let _ = string.tail_at(&controls, tutti_dsp_lti::TAIL_FLOOR);
            if round % 2 == 0 {
                string.retarget(&controls);
            } else {
                string.retarget_in(&controls, Samples::new(100));
            }
            for (i, x) in block.iter_mut().enumerate() {
                *x = if i < 64 {
                    ((i * 37) % 17) as f32 / 17.0 - 0.5
                } else {
                    0.0
                };
            }
            if round == 100 {
                block[3] = f32::NAN;
            }
            string.process(&mut block);
            let _ = (
                string.tail(tutti_dsp_lti::TAIL_FLOOR),
                string.tuning(),
                string.loop_gain(),
                string.taps(),
            );
            let _ = string.tick(0.5);
        }
        string.reset();
    });
    assert!(string.is_finite());
}
