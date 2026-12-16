//! The phase splitter: a pair of allpass chains whose outputs are in quadrature.

use tutti_dsp_interpolation::Lerp;
use tutti_dsp_section::{SecondOrder, Series};
use tutti_units::{Hz, Radians, Real, SampleRate};

/// The coefficients `a_k` of the in-phase chain: its sections are `a_k^2` in `z^-2`.
const FIRST: [f64; 4] = [
    0.692_387_8,
    0.936_065_432_295_9,
    0.988_229_522_686_0,
    0.998_748_845_273_7,
];

/// The coefficients `a_k` of the quadrature chain.
const SECOND: [f64; 4] = [
    0.402_192_116_242_6,
    0.856_171_088_242_0,
    0.972_290_954_565_1,
    0.995_288_479_127_8,
];

/// The most the phase difference of the two chains is from 90 degrees anywhere in
/// [`quadrature_band`]: 0.7032 degrees, rounded up to 0.01228 radians.
pub const QUADRATURE_ERROR: Radians = Radians::new(0.012_28);

/// The band the chains hold [`QUADRATURE_ERROR`] over, at `rate`: 0.002 to 0.998 of the Nyquist
/// frequency.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::quadrature_band;
/// use tutti_units::{Hz, SampleRate};
///
/// assert_eq!(quadrature_band(SampleRate::HZ_48000), (Hz::new(48.0), Hz::new(23_952.0)));
/// ```
#[must_use]
pub fn quadrature_band(rate: SampleRate) -> (Hz, Hz) {
    (rate.nyquist_scaled(0.002), rate.nyquist_scaled(0.998))
}

/// A phase splitter (Zavalishin, *The Art of VA Filter Design*, "Phase splitter"; Smith, *Introduction
/// to Digital Filters*, "Allpass filters"): two chains of first-order allpass sections in `z^-2`,
/// `H(z) = (z^-2 - a^2) / (1 - a^2 z^-2)`, whose outputs have unit gain at every frequency and whose
/// phases differ by 90 degrees to within [`QUADRATURE_ERROR`] over [`quadrature_band`]: the pair is
/// the analytic signal `I - jQ` of the input, to that error. The design is Olli Niemitalo's
/// "Hilbert transform" (Polyphase IIR half-band design, 2003).
///
/// The in-phase chain runs on the input delayed by one frame, which is its first section (`y[n] =
/// x[n - 1]`); the quadrature chain leads it by 90 degrees. Each is a [`Series`] a
/// [`Filter`](tutti_dsp_section::Filter) runs over the same input. The network is a phase network, not
/// a delay, so it has no latency; it rings for its slowest pole's decay.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::PhaseSplitter;
///
/// let splitter = PhaseSplitter::<f32>::new();
/// // A frame of delay and four allpass sections, and four allpass sections.
/// assert_eq!((splitter.in_phase.len(), splitter.quadrature.len()), (5, 4));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSplitter<F: Real + Lerp> {
    /// The chain whose output lags the other's by 90 degrees: a frame of delay and four allpass
    /// sections.
    pub in_phase: Series<SecondOrder<F>, 5>,
    /// The chain whose output leads the other's by 90 degrees: four allpass sections.
    pub quadrature: Series<SecondOrder<F>, 4>,
}

impl<F: Real + Lerp> PhaseSplitter<F> {
    /// The two chains.
    #[must_use]
    pub fn new() -> Self {
        let mut in_phase = Series::new();
        let mut quadrature = Series::new();
        let delay = SecondOrder {
            b0: F::ZERO,
            b1: F::ONE,
            b2: F::ZERO,
            a1: F::ZERO,
            a2: F::ZERO,
        };
        // Both series have room for what is pushed: a push is never refused.
        let _ = in_phase.push(delay);
        for (&first, &second) in FIRST.iter().zip(&SECOND) {
            let _ = in_phase.push(allpass_in_z2(first));
            let _ = quadrature.push(allpass_in_z2(second));
        }
        Self {
            in_phase,
            quadrature,
        }
    }
}

impl<F: Real + Lerp> Default for PhaseSplitter<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// `(z^-2 - a^2) / (1 - a^2 z^-2)`.
fn allpass_in_z2<F: Real>(a: f64) -> SecondOrder<F> {
    let a2 = F::from_design(a * a);
    SecondOrder {
        b0: -a2,
        b1: F::ZERO,
        b2: F::ONE,
        a1: F::ZERO,
        a2: -a2,
    }
}

#[cfg(test)]
mod tests;
