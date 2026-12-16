//! The helpers the tests of the synthesizers share that name nothing of a synthesizer; the signals
//! and checks that are not specific to this crate are `tutti-dsp-fixtures`'.

use tutti_dsp_fixtures::dtft;
use tutti_units::{Hz, SampleRate};

/// The line of `x` at `frequency`: the lock-in `(re, im) = 2/N sum x[n] e^{-j w n}`, so a sine
/// `A sin(w n)` over whole periods reads `(0, -A)` and a cosine `A cos(w n)` reads `(A, 0)`. A
/// window of whole periods of every line reads each without leakage.
pub(crate) fn lock_in(x: &[f64], frequency: Hz, rate: SampleRate) -> (f64, f64) {
    let w = frequency.to_radians_per_frame(rate).get();
    let (re, im) = dtft(x, w);
    let scale = 2.0 / x.len() as f64;
    (re * scale, im * scale)
}
