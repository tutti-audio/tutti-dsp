use tutti_dsp_section::{SecondOrder, Series};
use tutti_units::{Db, Hz, Radians, Real, SampleRate, Samples, Tail};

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
pub struct PhaseSplitter<F: Real> {
    /// A frame of delay and four allpass sections.
    in_phase: InPhase<F>,
    /// Four allpass sections.
    quadrature: Quadrature<F>,
}

impl<F: Real> PhaseSplitter<F> {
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

    /// How long the output of either chain rings after its input stops, until it is within `floor`
    /// of the input's peak ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), -60 dB, is the usual
    /// figure). The figure never falls short of the true ring-out and is within 1.5 times the
    /// ring-out of the worst input a peak allows, over the whole table, at -60 and -120 dB.
    ///
    /// A chain is `G(z^-2)` for the cascade `G(w)` of first-order all-passes `(w - c) / (1 - c w)`,
    /// `c = a^2`, so it has an impulse response `h[2m + d] = g[m]` (`d` is 1 for the in-phase chain
    /// and 0 for the other) with `g[m] = sum r_k c_k^m` for `m >= 1`. The residues are
    /// `r_k = (1 / c_k - c_k) prod_{j != k} (1 - c_j c_k) / (c_k - c_j)`. An input of peak 1 leaves
    /// at most `sum |h|` past the input's end, and the figure is the first frame past which that
    /// sum, bounded by `sum_k |r_k| c_k^m / (1 - c_k)` over the sections, is under `floor / 4` for
    /// each of the four sections.
    ///
    /// A NaN `floor` gives [`Tail::Unbounded`].
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let amplitude = floor.to_amplitude().get();
        if amplitude.is_nan() {
            return Tail::Unbounded;
        }
        let share = amplitude / 4.0;
        let in_phase = chain_tail(&FIRST, 1, share);
        let quadrature = chain_tail(&SECOND, 0, share);
        match (in_phase, quadrature) {
            (Some(i), Some(q)) => Tail::Finite(Samples::new(i.max(q))),
            _ => Tail::Unbounded,
        }
    }
}

impl<F: Real> Default for PhaseSplitter<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// The frames past the input's end after which a chain of the coefficients `a`, run on the input
/// delayed by `delay` frames, is under `share` of the input's peak in each of its modes, or `None`
/// when no count of frames is.
fn chain_tail(a: &[f64; 4], delay: usize, share: f64) -> Option<usize> {
    // Each frame count is of `z^-2` steps, in `w`.
    let mut steps = 1.0f64;
    for (k, &ak) in a.iter().enumerate() {
        let c = ak * ak;
        let mut residue = 1.0 / c - c;
        for (j, &aj) in a.iter().enumerate() {
            if j != k {
                let cj = aj * aj;
                residue *= (1.0 - cj * c) / (c - cj);
            }
        }
        // The mode's sum from step `m` on is under `share`: `|r| c^m / (1 - c) <= share`.
        let bound = share * (1.0 - c) / residue.abs();
        steps = steps.max(<f64 as Real>::ln(bound) / <f64 as Real>::ln(c));
    }
    // A step is two frames; the sum from step `m` on starts at frame `2m + delay`.
    let frames = <f64 as Real>::ceil(2.0 * steps) + 2.0 + delay as f64;
    // `as` saturates, and the count is not negative.
    (frames < usize::MAX as f64).then_some(frames as usize)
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
