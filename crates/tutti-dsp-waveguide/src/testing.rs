//! The helpers the tests of this crate share.

use core::f64::consts::TAU;
use tutti_dsp_fixtures::dtft_magnitude;

/// The angular frequency in `[lo, hi]` where the Hann-windowed DTFT of `x` is largest, found by
/// golden-section search on the peak (unimodal over a band a few bins wide).
pub(crate) fn peak(x: &[f64], lo: f64, hi: f64) -> f64 {
    let len = x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect();
    let mag = |w: f64| dtft_magnitude(&windowed, w);
    let phi = (5.0f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (lo, hi);
    for _ in 0..80 {
        let (c, d) = (b - phi * (b - a), a + phi * (b - a));
        if mag(c) > mag(d) {
            b = d;
        } else {
            a = c;
        }
    }
    (a + b) / 2.0
}

/// The interval from `want` to `got` in cents.
pub(crate) fn cents(got: f64, want: f64) -> f64 {
    1200.0 * (got / want).log2()
}

/// The frames an impulse response of a loop of `period` frames and gain `rho` a trip takes to
/// fall under `1e-14` of its start.
pub(crate) fn ring_frames(rho: f64, period: f64) -> usize {
    (period * (1e-14f64.ln() / rho.ln())).ceil() as usize + 4 * period as usize
}
