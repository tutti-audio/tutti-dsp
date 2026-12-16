//! The features of one frame allocate nothing: they read the frame and return a number.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_analysis::{
    high_frequency_content, local_maxima, median, parabolic_peak, rms, spectral_bandwidth,
    spectral_centroid, spectral_crest, spectral_distance, spectral_flatness, spectral_flux,
    spectral_rolloff, spectral_slope,
};
use tutti_spectrum::{Complex, Spectrum};
use tutti_units::{Hz, Normalized};

#[test]
fn the_features_of_a_frame_run_without_allocating() {
    let magnitudes: Vec<f32> = (0..513).map(|k| 1.0 / (1.0 + k as f32)).collect();
    let previous = vec![0.0f32; 513];
    let bins: Vec<Complex<f32>> = magnitudes.iter().map(|&m| Complex::new(m, m)).collect();
    let mut curve = [3.0f32, 1.0, 2.0, 5.0, 4.0];
    let width = Hz::new(46.875);
    let mut total = 0.0f64;
    assert_no_alloc(|| {
        for _ in 0..10 {
            let frame = Spectrum::new(&magnitudes);
            total += spectral_centroid(frame, width).get();
            total += spectral_bandwidth(frame, width).get();
            total +=
                spectral_flatness(frame) + spectral_crest(frame) + spectral_slope(frame, width);
            total += spectral_rolloff(frame, width, Normalized::new(0.85).unwrap()).get();
            total += spectral_flux(Spectrum::new(&previous), Spectrum::new(&bins)).unwrap();
            total += spectral_distance(Spectrum::new(&previous), Spectrum::new(&bins)).unwrap();
            total += high_frequency_content(Spectrum::new(&bins));
            total += rms(&magnitudes).get();
            total += parabolic_peak(0.5f64, 1.0, 0.75).offset;
            total += median(&mut curve).unwrap();
            total += local_maxima(&curve, 0..curve.len()).count() as f64;
        }
    });
    assert!(total.is_finite() && total > 0.0);
}

/// The mel filterbank, the DCT-II and the MFCC of a frame, and the correlator, allocate nothing
/// once built.
#[test]
fn the_mel_features_and_the_correlation_run_without_allocating() {
    use core::num::NonZeroUsize;
    use tutti_dsp_analysis::{Dct2, MelConfig, MelFilterbank, Mfcc};
    use tutti_spectrum::{Band, Bin, Coefficient, ColumnCount, SpectrumMut};

    let bank = MelFilterbank::try_from(MelConfig::new(
        ColumnCount::<Band>::new(26),
        ColumnCount::<Bin>::new(513),
        Hz::new(15.625),
    ))
    .unwrap();
    let mut mfcc = Mfcc::new(bank.clone(), NonZeroUsize::new(13).unwrap()).unwrap();
    let dct = Dct2::new(
        NonZeroUsize::new(26).unwrap(),
        NonZeroUsize::new(13).unwrap(),
    )
    .unwrap();
    let magnitudes: Vec<f32> = (0..513).map(|k| 1.0 / (1.0 + k as f32)).collect();
    let (mut energies, mut coefficients, mut cepstrum) = ([0.0f32; 26], [0.0f32; 13], [0.0f32; 13]);
    assert_no_alloc(|| {
        for _ in 0..10 {
            bank.process(Spectrum::new(&magnitudes), SpectrumMut::new(&mut energies))
                .unwrap();
            mfcc.process(
                Spectrum::new(&magnitudes),
                SpectrumMut::<f32, Coefficient>::new(&mut coefficients),
            )
            .unwrap();
            dct.process(
                Spectrum::<f32, Band>::new(&energies),
                SpectrumMut::new(&mut cepstrum),
            )
            .unwrap();
        }
    });
    assert!(coefficients.iter().all(|c| c.is_finite()) && cepstrum.iter().all(|c| c.is_finite()));
}

#[cfg(feature = "fft")]
#[test]
fn the_correlation_runs_without_allocating() {
    use core::num::NonZeroUsize;
    use tutti_dsp_analysis::Correlator;

    let mut correlator = Correlator::<f32>::new(NonZeroUsize::new(512).unwrap()).unwrap();
    let a: Vec<f32> = (0..300).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
    let mut out = vec![0.0f32; 512];
    assert_no_alloc(|| {
        for _ in 0..10 {
            correlator.correlate(&a, &a, &mut out).unwrap();
            correlator
                .correlate_weighted(&a, &a, |_| {}, &mut out)
                .unwrap();
        }
    });
    assert!(out[0] > 0.0);
}
