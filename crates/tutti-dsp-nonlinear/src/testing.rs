//! Helpers the unit tests share.

mod radau;

use tutti_buffers::{Block, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::Real;

pub(crate) use radau::radau5_step;

/// `frames` of seeded noise in `-level..level`, in the float `F`.
pub(crate) fn noise<F: Real>(seed: u64, frames: usize, level: f64) -> Vec<F> {
    tutti_dsp_fixtures::noise(frames, seed)
        .into_iter()
        .map(|v| F::from_design(v * level))
        .collect()
}

/// The amplitude `2 / N |sum y[n] e^(-j w n)|` of the sinusoid at `hz` in `y`, for a window of
/// whole periods of it (exact there, and for any other frequency of the window's bins).
pub(crate) fn amplitude_at<F: Real>(y: &[F], hz: f64, rate: f64) -> f64 {
    let w = core::f64::consts::TAU * hz / rate;
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &v) in y.iter().enumerate() {
        let v: f64 = v.into();
        re += v * libm::cos(w * n as f64);
        im -= v * libm::sin(w * n as f64);
    }
    2.0 * libm::sqrt(re * re + im * im) / y.len() as f64
}

/// The complex amplitude of the `hz` component of `y` as `(re, im)` of `2 / N sum y[n] e^(-j w
/// n)` (a unit sine at phase 0 reads `(0, -1)`), exact for a whole number of periods.
pub(crate) fn lock_in<F: Real>(y: &[F], hz: f64, rate: f64) -> (f64, f64) {
    let w = core::f64::consts::TAU * hz / rate;
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &v) in y.iter().enumerate() {
        let v: f64 = v.into();
        re += v * libm::cos(w * n as f64);
        im -= v * libm::sin(w * n as f64);
    }
    let k = 2.0 / y.len() as f64;
    (re * k, im * k)
}

/// `channels` (each a plane of one length) through `process` as one block, and what it wrote.
pub(crate) fn run<F: Float, R>(
    channels: &[Vec<F>],
    process: impl FnOnce(&mut Block<'_, F>) -> R,
) -> (Vec<Vec<F>>, R) {
    let frames = channels[0].len();
    let width = ChannelCount::clamped(channels.len());
    let flat: Vec<F> = channels.iter().flatten().copied().collect();
    let mut out = vec![F::ZERO; flat.len()];
    let result = {
        let mut block = Block::new(
            Planes::new(&flat, width).unwrap(),
            PlanesMut::new(&mut out, width).unwrap(),
        )
        .unwrap();
        process(&mut block)
    };
    (out.chunks(frames).map(<[F]>::to_vec).collect(), result)
}
