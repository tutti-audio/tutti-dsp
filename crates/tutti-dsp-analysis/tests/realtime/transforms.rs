//! The cepstrum, once built, allocates nothing.

#[cfg(feature = "fft")]
#[test]
fn the_cepstrum_runs_without_allocating() {
    use assert_no_alloc::assert_no_alloc;
    use tutti_dsp_analysis::Cepstrum;
    use tutti_spectrum::{Coefficient, SpectrumMut};

    let mut cepstrum = Cepstrum::<f32>::new(512).unwrap();
    let signal: Vec<f32> = (0..300).map(|i| 0.9f32.powi(i % 40)).collect();
    let mut out = vec![0.0f32; 512];
    let mut delay = 0;
    assert_no_alloc(|| {
        for _ in 0..10 {
            cepstrum
                .real(&signal, SpectrumMut::<f32, Coefficient>::new(&mut out))
                .unwrap();
            delay += cepstrum
                .complex(&signal, SpectrumMut::<f32, Coefficient>::new(&mut out))
                .unwrap();
        }
    });
    assert!(out.iter().all(|c| c.is_finite()) && out.iter().any(|&c| c != 0.0));
    assert_eq!(delay, 0);
}
