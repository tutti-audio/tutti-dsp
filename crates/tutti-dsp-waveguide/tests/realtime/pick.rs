//! A pick comb processes and is retargeted, and resets after a NaN, without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_waveguide::{LowestPitch, PickComb};
use tutti_units::{Hz, Normalized, SampleRate};

#[test]
fn a_comb_is_processed_retargeted_and_reset_without_allocating() {
    let mut comb = PickComb::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let mut block = [0.25f32; 256];
    assert_no_alloc(|| {
        for round in 0..100 {
            let position = Normalized::new(f64::from(round % 10) / 10.0).unwrap();
            comb.retarget(position, Hz::new(110.0 + f64::from(round)));
            if round == 50 {
                block[3] = f32::NAN;
            }
            comb.process(&mut block);
            let _ = (comb.delay(), comb.tick(0.5));
            block.fill(0.25);
        }
        comb.reset();
    });
    assert!(comb.is_finite());
}
