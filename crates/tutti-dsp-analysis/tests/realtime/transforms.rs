//! The cepstrum, the linear-prediction fit and its envelope, and the constant-Q transform allocate
//! nothing once built.

use assert_no_alloc::assert_no_alloc;

#[cfg(feature = "fft")]
#[test]
fn the_cepstrum_runs_without_allocating() {
    use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
    use tutti_spectrum::{Coefficient, SpectrumMut};

    let mut cepstrum = Cepstrum::<f32>::new(CepstrumSize::new(512).unwrap());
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

#[test]
fn the_linear_prediction_runs_without_allocating() {
    use tutti_dsp_analysis::{Lpc, LpcOrder};
    use tutti_spectrum::{Bin, SpectrumMut};

    let frame: Vec<f32> = (0..400).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
    let mut envelope = vec![0.0f32; 257];
    let mut total = 0.0f32;
    assert_no_alloc(|| {
        for order in [2, 16, LpcOrder::MAX.get()] {
            let fit = Lpc::from_frame(&frame, LpcOrder::new(order).unwrap()).unwrap();
            fit.envelope(SpectrumMut::<f32, Bin>::new(&mut envelope))
                .unwrap();
            total += fit.error() + envelope[3];
        }
    });
    assert!(total.is_finite() && total > 0.0);
}

#[test]
fn the_constant_q_transform_runs_without_allocating() {
    use std::num::NonZeroUsize;
    use tutti_dsp_analysis::{Cqt, CqtConfig};
    use tutti_dsp_window::CosineWindow;
    use tutti_spectrum::{Band, Bin, ColumnCount, Complex, Spectrum, SpectrumMut};
    use tutti_units::PositiveHz;

    let config = CqtConfig::new(
        ColumnCount::<Band>::new(36),
        NonZeroUsize::new(12).unwrap(),
        PositiveHz::new(200.0).unwrap(),
        ColumnCount::<Bin>::new(2049),
        PositiveHz::new(16_000.0 / 4096.0).unwrap(),
    );
    let cqt = Cqt::new(config, &CosineWindow::HANN).unwrap();
    let spectrum: Vec<Complex<f32>> = (0..2049)
        .map(|k| Complex::new(1.0 / (1.0 + k as f32), 0.5 / (1.0 + k as f32)))
        .collect();
    let mut out = vec![Complex::new(0.0f32, 0.0); 36];
    assert_no_alloc(|| {
        for _ in 0..10 {
            cqt.process(Spectrum::new(&spectrum), SpectrumMut::new(&mut out))
                .unwrap();
        }
    });
    assert!(out.iter().all(|c| c.re.is_finite()) && out.iter().any(|c| c.re != 0.0));
}
