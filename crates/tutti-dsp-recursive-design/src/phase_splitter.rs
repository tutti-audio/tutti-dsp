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

/// The lowest edge of the quadrature band, as a fraction of Nyquist: 0.002.
const BAND_FLOOR: f64 = 0.002;

/// The highest edge of the quadrature band, as a fraction of Nyquist: 0.998.
const BAND_CEILING: f64 = 0.998;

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
    let nyquist = rate.get() / 2.0;
    (
        Hz::new(nyquist * BAND_FLOOR),
        Hz::new(nyquist * BAND_CEILING),
    )
}

/// The in-phase chain of a [`PhaseSplitter`]: one frame of delay followed by four all-pass
/// sections in `z^-2`. Run it with a [`Filter`](tutti_dsp_section::Filter).
pub type InPhase<F> = Series<SecondOrder<F>, 5>;

/// The quadrature chain of a [`PhaseSplitter`]: four all-pass sections in `z^-2`. Run it with a
/// [`Filter`](tutti_dsp_section::Filter).
pub type Quadrature<F> = Series<SecondOrder<F>, 4>;

/// A pair of all-pass filter chains whose outputs differ in phase by 90 degrees.
///
/// Both chains have unit gain at every frequency; over [`quadrature_band`] their phase difference
/// is within [`QUADRATURE_ERROR`] of a quarter turn. Together they produce the analytic signal of
/// the input (a signal and its Hilbert transform), which is what a frequency shifter or a
/// single-sideband modulator needs. Each chain is first-order all-pass sections in `z^-2`,
/// `H(z) = (z^-2 - a^2) / (1 - a^2 z^-2)`. The design is a polyphase IIR Hilbert
/// transformer, the structure of Olli Niemitalo's 2003 note "90 degree phase difference IIR allpass
/// pair"; the coefficients are a fixed table, and the tests pin the unit gain and the phase
/// difference above. The concept is after Zavalishin, *The Art of VA Filter Design*,
/// section 10.11, "Phase splitter", which builds a different one.
///
/// # Sign
///
/// The [`quadrature`](Self::quadrature) chain leads the [`in_phase`](Self::in_phase) chain by 90
/// degrees: for an input `sin(wt)` the pair `(I, Q)` is `(sin(wt - p), cos(wt - p))` for the phase
/// `p` the in-phase chain adds. The pair is the analytic signal `I - jQ` of the input, so
/// `I cos(Wt) + Q sin(Wt)` is the input shifted up by `W` and `I cos(Wt) - Q sin(Wt)` shifted down
/// (the real part of `(I - jQ) e^(+jWt)` and of `(I - jQ) e^(-jWt)`), each to the quadrature error.
///
/// The in-phase chain runs on the input delayed by one frame, which is its first section. Each
/// chain is a section a [`Filter`](tutti_dsp_section::Filter) runs over the same input. The network
/// is a phase network, not a delay, so it has no latency; it rings for its slowest pole's decay.
///
/// # Examples
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_recursive_design::PhaseSplitter;
/// use tutti_dsp_section::Filter;
/// use tutti_units::Samples;
///
/// let splitter = PhaseSplitter::<f32>::new();
/// let in_phase = Filter::new(ChannelCount::MONO, splitter.in_phase(), Samples::new(1));
/// let quadrature = Filter::new(ChannelCount::MONO, splitter.quadrature(), Samples::new(1));
/// assert_eq!(in_phase.width(), quadrature.width());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSplitter<F: Real + Lerp> {
    /// A frame of delay and four allpass sections.
    in_phase: InPhase<F>,
    /// Four allpass sections.
    quadrature: Quadrature<F>,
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

    /// The chain whose output lags the quadrature chain's by 90 degrees: the `I` of `I - jQ`. A
    /// [`Filter`](tutti_dsp_section::Filter) runs it, and a consumer that steps both chains a frame
    /// at a time ticks it with [`Section::tick`](tutti_dsp_section::Section::tick). The chain is
    /// plain data: a consumer owns both beside its per-channel states.
    #[must_use]
    pub fn in_phase(&self) -> InPhase<F> {
        self.in_phase
    }

    /// The chain whose output leads the in-phase chain's by 90 degrees: the `Q` of `I - jQ`.
    #[must_use]
    pub fn quadrature(&self) -> Quadrature<F> {
        self.quadrature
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
