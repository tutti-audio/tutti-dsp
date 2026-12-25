//! What the tests of this crate share: the response of a cascade read as a number, and the
//! frequencies the checks visit.

use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::Lti;
use tutti_units::{Db, Hz, SampleRate, Tail};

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
pub(crate) fn gain_db(sos: &Sos, f: f64) -> f64 {
    20.0 * (response(sos, f).norm_sqr().sqrt()).log10()
}

/// `|H|` of `sos` at `f` Hz.
pub(crate) fn magnitude(sos: &Sos, f: f64) -> f64 {
    response(sos, f).norm_sqr().sqrt()
}

/// `H(e^jw)` of the sections of `sos` in direct form, in `f64`.
pub(crate) fn direct_response(sos: &Sos, f: f64) -> Complex64 {
    sos.sections().fold(Complex64::new(1.0, 0.0), |h, section| {
        h * section.response(Hz::new(f), sos.sample_rate())
    })
}

/// `n` frequencies from `low` to `high` Hz, equally spaced on a logarithmic axis.
pub(crate) fn log_grid(low: f64, high: f64, n: usize) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| low * (high / low).powf(i as f64 / (n - 1) as f64))
}

/// The physical frequency, in Hz, of the prototype frequency `omega` (the edge is 1) of a design
/// whose edge is `fc`: the lowpass `tan(w / 2) = g omega`, the highpass `tan(w / 2) = g / omega`.
pub(crate) fn mapped(response: crate::FilterType, omega: f64, fc: f64, rate: SampleRate) -> f64 {
    let pi = core::f64::consts::PI;
    let g = (pi * fc / rate.get()).tan();
    let t = match response {
        crate::FilterType::HighPass => g / omega,
        _ => g * omega,
    };
    t.atan() * rate.get() / pi
}

/// The gain, in decibels, at the end of the passband of a design: DC for a lowpass, Nyquist for a
/// highpass (the prototype's `omega = 0`).
pub(crate) fn pass_end_db(sos: &Sos, response: crate::FilterType) -> f64 {
    match response {
        crate::FilterType::HighPass => gain_db(sos, sos.sample_rate().get() / 2.0),
        _ => gain_db(sos, 0.0),
    }
}

/// `x` through the sections of `sos` in transposed direct form II, in `f64`: a realization the
/// tail's own bound never uses.
pub(crate) fn run_sos(sos: &Sos, x: &[f64]) -> Vec<f64> {
    let mut states = vec![[0.0f64; 2]; sos.len()];
    x.iter()
        .map(|&input| {
            let mut y = input;
            for (section, s) in sos.sections().zip(&mut states) {
                let out = section.b0 * y + s[0];
                s[0] = section.b1 * y - section.a1 * out + s[1];
                s[1] = section.b2 * y - section.a2 * out;
                y = out;
            }
            y
        })
        .collect()
}

/// An impulse response through the sections of `sos`.
pub(crate) fn impulse(sos: &Sos, frames: usize) -> Vec<f64> {
    let mut x = vec![0.0; frames];
    x[0] = 1.0;
    run_sos(sos, &x)
}

/// The least `n` for which the response `h` past frame `n` sums to at most `floor` (an amplitude).
pub(crate) fn measured(h: &[f64], floor: f64) -> usize {
    let mut sum = 0.0;
    for (k, v) in h.iter().enumerate().rev() {
        sum += v.abs();
        if sum > floor {
            return k;
        }
    }
    0
}

/// The tail `sos` states at `floor`, checked against the worst input of peak 1 (the response
/// reversed in sign, then silence) and against the measured ring-out of the sum of the response: the
/// figure covers the first and is at most `within` times the second and 8 frames. Returns the stated
/// and measured frames.
pub(crate) fn check(name: &str, sos: &Sos, floor: Db, within: f64) -> (usize, usize) {
    let stated = match sos.tail(floor) {
        Tail::Finite(stated) => stated.get(),
        Tail::None => 0,
        other => panic!("{name}: {other:?} at {floor:?}"),
    };
    let length = stated.max(64);
    let h = impulse(sos, stated + length + 1);
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        &format!("{name} at {floor:?}"),
        &[&h],
        stated,
        floor,
        length,
        |x| vec![run_sos(sos, x)],
    );
    let truth = measured(&h, floor.to_amplitude().get());
    assert!(
        stated as f64 <= within * truth as f64 + 8.0,
        "{name} at {floor:?}: stated {stated}, measured {truth}"
    );
    (stated, truth)
}
