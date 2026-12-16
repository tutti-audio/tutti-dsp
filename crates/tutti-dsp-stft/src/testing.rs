//! Helpers the tests of the crate's types share.

use realfft::RealFftPlanner;
use tutti_dsp_window::{CosineWindow, Window};

/// The sample rate the tests run at, in hertz.
pub(crate) const RATE: f64 = 48_000.0;

/// Splits `signal` into `block` frames and measures the frequency of its steady part by the phase
/// difference of two transforms `lag` frames apart (Smith, "Phase Vocoder": the instantaneous
/// frequency is the bin's expected advance plus the wrapped deviation of the measured one).
pub(crate) fn measured_frequency(signal: &[f64], length: usize, lag: usize) -> f64 {
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(length);
    let window = CosineWindow::HANN.coefficients(length);
    let bins = |at: usize| {
        let mut frame: Vec<f64> = signal[at..at + length]
            .iter()
            .zip(&window)
            .map(|(x, w)| x * w)
            .collect();
        let mut out = fft.make_output_vec();
        fft.process(&mut frame, &mut out).unwrap();
        out
    };
    let (a, b) = (bins(0), bins(lag));
    let k = (0..a.len())
        .max_by(|&i, &j| a[i].norm().total_cmp(&a[j].norm()))
        .unwrap();
    let expected = std::f64::consts::TAU * k as f64 * lag as f64 / length as f64;
    let measured = (b[k] * a[k].conj()).arg();
    let deviation = measured - expected;
    let wrapped = deviation - std::f64::consts::TAU * (deviation / std::f64::consts::TAU).round();
    (expected + wrapped) / (std::f64::consts::TAU * lag as f64) * RATE
}
