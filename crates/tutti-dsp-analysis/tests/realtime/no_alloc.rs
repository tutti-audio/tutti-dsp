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
