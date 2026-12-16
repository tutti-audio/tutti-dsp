//! The helpers the tests of this crate share that are about statistics.

/// The mean and the variance (about the mean) of `x`.
pub(crate) fn moments(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var)
}

/// How many standard deviations a statistic of `n` values may stray before a test calls it a
/// difference: `1.5 sqrt(2 ln n)`, the width at which a Gaussian tail over `n` draws is under one in
/// a million, widened by half.
pub(crate) fn sigmas(n: usize) -> f64 {
    1.5 * libm::sqrt(2.0 * libm::log(n as f64))
}

/// Asserts that the first two moments of `x` are `mean` and `var`, to the tolerance of a sample of
/// `x.len()` values: the sample mean has standard deviation `sqrt(var / n)` and the sample variance
/// `var sqrt((kurtosis - 1) / n)`, each allowed [`sigmas`] of it.
///
/// # Panics
///
/// When a moment is outside its tolerance.
#[track_caller]
pub(crate) fn assert_moments(x: &[f64], mean: f64, var: f64, kurtosis: f64) {
    let n = x.len() as f64;
    let k = sigmas(x.len());
    let (m, v) = moments(x);
    let mean_bound = k * libm::sqrt(var / n);
    let var_bound = k * var * libm::sqrt((kurtosis - 1.0) / n);
    assert!(
        (m - mean).abs() <= mean_bound,
        "mean {m} vs {mean} +- {mean_bound}"
    );
    assert!(
        (v - var).abs() <= var_bound,
        "variance {v} vs {var} +- {var_bound}"
    );
}

/// The length of one segment of [`welch`], a power of two.
pub(crate) const SEGMENT: usize = 1024;

/// A Welch estimate of the power spectral density of `x` on the bins `0..=SEGMENT / 2`: Hann
/// segments of [`SEGMENT`] at half overlap, each periodogram `|X_k|^2 / sum(w^2)`, averaged. A white
/// `x` of variance `v` reads `v` in every interior bin.
pub(crate) fn welch(x: &[f64]) -> Vec<f64> {
    let fft = realfft::RealFftPlanner::<f64>::new().plan_fft_forward(SEGMENT);
    let mut bins = fft.make_output_vec();
    let window: Vec<f64> = (0..SEGMENT)
        .map(|n| 0.5 - 0.5 * libm::cos(core::f64::consts::TAU * n as f64 / SEGMENT as f64))
        .collect();
    let energy: f64 = window.iter().map(|w| w * w).sum();
    let mut psd = vec![0.0; bins.len()];
    let mut count = 0.0;
    for segment in x.windows(SEGMENT).step_by(SEGMENT / 2) {
        let mut windowed: Vec<f64> = segment.iter().zip(&window).map(|(v, w)| v * w).collect();
        fft.process(&mut windowed, &mut bins).unwrap();
        for (p, b) in psd.iter_mut().zip(&bins) {
            *p += (b.re * b.re + b.im * b.im) / energy;
        }
        count += 1.0;
    }
    psd.iter().map(|p| p / count).collect()
}

/// The mean of `psd` over each of `bands` equal runs of its bins `0..bins - 1`.
pub(crate) fn band_means(psd: &[f64], bands: usize) -> Vec<f64> {
    let per = (psd.len() - 1) / bands;
    (0..bands)
        .map(|b| psd[b * per..(b + 1) * per].iter().sum::<f64>() / per as f64)
        .collect()
}

/// `|NTF|^2` of the monic filter `1 + sum taps[k - 1] z^-k` at `hz`, at `rate` frames a second,
/// read from the response's DTFT.
pub(crate) fn ntf_power(taps: &[f64], hz: f64, rate: f64) -> f64 {
    let mut h = vec![1.0];
    h.extend_from_slice(taps);
    let m = tutti_dsp_fixtures::dtft_magnitude(&h, core::f64::consts::TAU * hz / rate);
    m * m
}
