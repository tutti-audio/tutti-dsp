//! The helpers the tests of this crate share.

use num_complex::Complex64;
use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{impulse, render};
use tutti_dsp_section::{Filter, Section};
use tutti_units::{Drive, Hz, Real, Resonance, SampleRate, Samples};

use crate::{LadderControls, LadderSaturation, LadderType};

pub(crate) const RATE: SampleRate = SampleRate::HZ_48000;

/// Controls at `cutoff` and `resonance`, unity drive.
pub(crate) fn controls(
    ladder_type: LadderType,
    cutoff: f64,
    resonance: f64,
    saturation: LadderSaturation,
) -> LadderControls {
    LadderControls {
        ladder_type,
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(resonance).unwrap(),
        drive: Drive::UNITY,
        saturation,
    }
}

/// The analog ladder `1 / ((1 + s)^4 + k)` and its taps at
/// `s = j tan(pi f / fs) / tan(pi fc / fs)`: the bilinear transform with its corner prewarped at
/// the cutoff (Zavalishin, section 3.8 and chapter 5), times `drive`. With `L = 1 / (1 + s)` and
/// `u = (1 + s)^4 / ((1 + s)^4 + k)` the taps are `L^2 u`, `L^4 u`, `(1 - L)^2 u` and
/// `(1 - L)^4 u`.
pub(crate) fn analog(
    ladder_type: LadderType,
    cutoff: f64,
    resonance: f64,
    drive: f64,
    f: f64,
    rate: SampleRate,
) -> Complex64 {
    let warp = |hz: f64| <f64 as Real>::tan(core::f64::consts::PI * hz / rate.get());
    let s = Complex64::new(0.0, warp(f) / warp(cutoff));
    let p = Complex64::new(1.0, 0.0) + s;
    let p2 = p * p;
    let den = p2 * p2 + 4.0 * resonance;
    let h = match ladder_type {
        LadderType::LP12 => p2 / den,
        LadderType::LP24 => Complex64::new(1.0, 0.0) / den,
        LadderType::HP12 => (s * s) * p2 / den,
        LadderType::HP24 => (s * s) * (s * s) / den,
    };
    h * drive
}

/// The complex amplitude of the `hz` component of `y` over whole periods (a unit sine at phase 0
/// reads `(0, -1)`): the fixtures' lock-in as a `Complex64`, which the tests divide and subtract.
pub(crate) fn lock_in(y: &[f64], hz: f64, rate: SampleRate) -> Complex64 {
    let (re, im) = tutti_dsp_fixtures::lock_in(y, Hz::new(hz), rate);
    Complex64::new(re, im)
}

/// The modulus of `z`.
pub(crate) fn magnitude(z: Complex64) -> f64 {
    <f64 as Real>::sqrt(z.norm_sqr())
}

/// The analog frequency `s = j tan(pi f / fs) / tan(pi fc / fs)` of the bilinear transform with its
/// corner prewarped at the cutoff.
pub(crate) fn analog_s(cutoff: f64, f: f64) -> Complex64 {
    let warp = |hz: f64| <f64 as Real>::tan(core::f64::consts::PI * hz / RATE.get());
    Complex64::new(0.0, warp(f) / warp(cutoff))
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

/// The frequency of `y` from its upward zero crossings, each placed by linear interpolation, in
/// hertz.
pub(crate) fn crossing_frequency(y: &[f64]) -> f64 {
    let times: Vec<f64> = (0..y.len() - 1)
        .filter(|&n| y[n] <= 0.0 && y[n + 1] > 0.0)
        .map(|n| n as f64 + (-y[n]) / (y[n + 1] - y[n]))
        .collect();
    (times.len() - 1) as f64 / (times[times.len() - 1] - times[0]) * RATE.get()
}
