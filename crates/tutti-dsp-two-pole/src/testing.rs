//! The helpers the tests of this crate share.

use num_complex::Complex64;
use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{impulse, render};
use tutti_dsp_section::{Filter, Section};
use tutti_units::{Real, SampleRate, Samples};

pub(crate) const RATE: SampleRate = SampleRate::HZ_48000;

/// The analog frequency `s = j tan(pi f / fs) / tan(pi fc / fs)` of the bilinear transform with its
/// corner prewarped at the cutoff.
pub(crate) fn analog_s(cutoff: f64, f: f64) -> Complex64 {
    let warp = |hz: f64| <f64 as Real>::tan(core::f64::consts::PI * hz / RATE.get());
    Complex64::new(0.0, warp(f) / warp(cutoff))
}

/// The modulus of `z`.
pub(crate) fn magnitude(z: Complex64) -> f64 {
    <f64 as Real>::sqrt(z.norm_sqr())
}

/// The impulse response of a section, `frames` long, through a [`Filter`] with a ramp of one frame
/// already at its target.
pub(crate) fn impulse_response<S: Section<Sample = f64>>(section: S, frames: usize) -> Vec<f64> {
    let mut filter = Filter::new(ChannelCount::MONO, section, Samples::new(1));
    filter.jump_to_target();
    render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &impulse::<f64>(frames),
        4_096,
        |_, b| filter.process(b).unwrap(),
    )
}

/// The frequency of `y` from its upward zero crossings, each placed by linear interpolation, in hertz.
pub(crate) fn crossing_frequency(y: &[f64]) -> f64 {
    let times: Vec<f64> = (0..y.len() - 1)
        .filter(|&n| y[n] <= 0.0 && y[n + 1] > 0.0)
        .map(|n| n as f64 + (-y[n]) / (y[n + 1] - y[n]))
        .collect();
    (times.len() - 1) as f64 / (times[times.len() - 1] - times[0]) * RATE.get()
}
