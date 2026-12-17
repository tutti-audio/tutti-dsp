//! The mask of one frame allocates nothing, under either rule.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_spectral_mask::{Margin, MaskRule, Power, mask_frame};
use tutti_spectrum::{Spectrum, SpectrumMut};

#[test]
fn the_masks_of_a_frame_run_without_allocating() {
    let harmonic: Vec<f32> = (0..513).map(|k| 1.0 / (1.0 + k as f32)).collect();
    let percussive: Vec<f32> = (0..513).map(|k| (k % 7) as f32).collect();
    let (mut mh, mut mp) = (vec![0.0f32; 513], vec![0.0f32; 513]);
    let rules = [
        MaskRule::Soft(Power::WIENER),
        MaskRule::Soft(Power::new(3.0).unwrap()),
        MaskRule::Binary(Margin::new(2.0).unwrap()),
    ];
    let mut total = 0.0f32;
    assert_no_alloc(|| {
        for rule in rules {
            mask_frame(
                Spectrum::new(&harmonic),
                Spectrum::new(&percussive),
                rule,
                SpectrumMut::new(&mut mh),
                SpectrumMut::new(&mut mp),
            )
            .unwrap();
            total += mh.iter().chain(&mp).sum::<f32>();
        }
    });
    assert!(total.is_finite() && total > 0.0);
}
