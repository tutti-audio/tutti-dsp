//! What the tests of this crate share: the response of a cascade read as a number, and the
//! frequencies the checks visit.

use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::Lti;
use tutti_units::{Hz, SampleRate};

use crate::Sos;

/// The sample rates the checks visit.
pub(crate) const RATES: [SampleRate; 5] = [
    SampleRate::HZ_22050,
    SampleRate::HZ_44100,
    SampleRate::HZ_48000,
    SampleRate::HZ_96000,
    SampleRate::HZ_192000,
];

/// `H(e^jw)` of `sos` at `f` Hz, from its state-variable form.
pub(crate) fn response(sos: &Sos, f: f64) -> Complex64 {
    let mut gain = [Complex64::new(0.0, 0.0)];
    sos.frequency_response(ChannelIndex::new(0).unwrap(), &[Hz::new(f)], &mut gain)
        .unwrap();
    gain[0]
}

/// `|H|` of `sos` at `f` Hz, in decibels.
pub(crate) fn db(sos: &Sos, f: f64) -> f64 {
    20.0 * libm::log10(response(sos, f).norm_sqr().sqrt())
}

/// `|H|` of `sos` at `f` Hz.
pub(crate) fn magnitude(sos: &Sos, f: f64) -> f64 {
    response(sos, f).norm_sqr().sqrt()
}

/// `H(e^jw)` of the sections of `sos` in direct form, in `f64`.
pub(crate) fn direct_response(sos: &Sos, f: f64) -> Complex64 {
    sos.sections().fold(Complex64::new(1.0, 0.0), |h, section| {
        h * section.response(Hz::new(f), sos.rate())
    })
}

/// `n` frequencies from `low` to `high` Hz, equally spaced on a logarithmic axis.
pub(crate) fn log_grid(low: f64, high: f64, n: usize) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| low * libm::pow(high / low, i as f64 / (n - 1) as f64))
}

/// The physical frequency, in Hz, of the prototype frequency `omega` (the edge is 1) of a design
/// whose edge is `fc`: the lowpass `tan(w / 2) = g omega`, the highpass `tan(w / 2) = g / omega`.
pub(crate) fn mapped(response: crate::Response, omega: f64, fc: f64, rate: SampleRate) -> f64 {
    let pi = core::f64::consts::PI;
    let g = libm::tan(pi * fc / rate.get());
    let t = match response {
        crate::Response::HighPass => g / omega,
        _ => g * omega,
    };
    libm::atan(t) * rate.get() / pi
}

/// The gain, in decibels, at the end of the passband of a design: DC for a lowpass, Nyquist for a
/// highpass (the prototype's `omega = 0`).
pub(crate) fn pass_end_db(sos: &Sos, response: crate::Response) -> f64 {
    match response {
        crate::Response::HighPass => db(sos, sos.rate().get() / 2.0),
        _ => db(sos, 0.0),
    }
}
