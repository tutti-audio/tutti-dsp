use tutti_dsp_section::{Cascade, SecondOrder};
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

/// The most the phase difference of the two chains of a [`PhaseSplitter`] is away from 90 degrees,
/// anywhere in [`quadrature_band`].
///
/// It is 0.7032 degrees, rounded up to 0.01228 radians.
pub const QUADRATURE_ERROR: Radians = Radians::new(0.012_28);

/// Returns the frequencies over which the chains hold [`QUADRATURE_ERROR`], at `rate`: from 0.002
/// to 0.998 of the Nyquist frequency.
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

/// The first chain of a [`PhaseSplitter`]: one frame of delay and four all-pass sections.
///
/// Run it with a [`Filter`](tutti_dsp_section::Filter).
pub type InPhase = Cascade<SecondOrder, 5>;

/// The second chain of a [`PhaseSplitter`]: four all-pass sections.
///
/// Run it with a [`Filter`](tutti_dsp_section::Filter).
pub type Quadrature = Cascade<SecondOrder, 4>;

/// Makes two copies of a signal that are 90 degrees apart, as a frequency shifter needs.
///
/// Both chains keep the level of every frequency, and only move its timing. Over
/// [`quadrature_band`] the difference between them is within [`QUADRATURE_ERROR`] of a quarter
/// turn. Together they give the *analytic signal*: a signal and its Hilbert transform.
///
/// # Examples
///
/// Run both chains over the same input:
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_recursive_design::PhaseSplitter;
/// use tutti_dsp_section::Filter;
/// use tutti_units::Samples;
///
/// let splitter = PhaseSplitter::new();
/// let in_phase = Filter::new(ChannelCount::MONO, splitter.in_phase(), Samples::new(1));
/// let quadrature = Filter::new(ChannelCount::MONO, splitter.quadrature(), Samples::new(1));
/// assert_eq!(in_phase.width(), quadrature.width());
/// ```
///
/// # Which way it shifts
///
/// The [`quadrature`](Self::quadrature) chain leads the [`in_phase`](Self::in_phase) one by 90
/// degrees. For an input `sin(wt)` the pair `(I, Q)` is `(sin(wt − p), cos(wt − p))`, where `p` is
/// the phase the first chain adds.
///
/// So `I cos(Wt) + Q sin(Wt)` is the input moved up by `W`, and `I cos(Wt) − Q sin(Wt)` moved down,
/// each within the quadrature error.
///
/// It adds no latency, but it does ring for a while after its input stops; see
/// [`tail`](Self::tail).
///
/// # Design
///
/// Each chain is all-pass sections `H(z) = (z⁻² − a²) / (1 − a² z⁻²)`, after Olli Niemitalo, "90
/// degree phase difference IIR allpass pair", 2003, with its fixed coefficients. The idea is in
/// Zavalishin, *The Art of VA Filter Design*, section 10.11, "Phase splitter".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSplitter {
    /// A frame of delay and four allpass sections.
    in_phase: InPhase,
    /// Four allpass sections.
    quadrature: Quadrature,
}

impl PhaseSplitter {
    /// Creates the pair of chains.
    ///
    /// See [`PhaseSplitter`] for an example.
    #[must_use]
    pub fn new() -> Self {
        let delay = SecondOrder {
            b0: 0.0,
            b1: 1.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
        Self {
            in_phase: Cascade::new(core::array::from_fn(|k| match k.checked_sub(1) {
                None => delay,
                Some(k) => allpass_in_z2(FIRST[k]),
            })),
            quadrature: Cascade::new(core::array::from_fn(|k| allpass_in_z2(SECOND[k]))),
        }
    }

    /// Returns the chain that lags by 90 degrees: the `I` of `I − jQ`.
    ///
    /// A [`Filter`](tutti_dsp_section::Filter) runs it. To step both chains a frame at a time, use
    /// [`Section::tick`](tutti_dsp_section::Section::tick).
    #[must_use]
    pub fn in_phase(&self) -> InPhase {
        self.in_phase
    }

    /// Returns the chain that leads by 90 degrees: the `Q` of `I − jQ`.
    #[must_use]
    pub fn quadrature(&self) -> Quadrature {
        self.quadrature
    }

    /// Returns how long the chains still sound after the input stops, down to `floor` of the
    /// input's peak.
    ///
    /// The figure is never short, and within 1.5 times the real ring-out of the worst input, at -60
    /// and -120 dB. -60 dB ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR)) is the usual floor. A NaN
    /// gives [`Tail::Unbounded`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::PhaseSplitter;
    /// use tutti_units::{Db, Tail};
    ///
    /// let splitter = PhaseSplitter::new();
    /// assert_eq!(splitter.tail(Db::new(f64::NAN)), Tail::Unbounded);
    /// let Tail::Finite(short) = splitter.tail(Db::new(-60.0)) else { panic!() };
    /// let Tail::Finite(long) = splitter.tail(Db::new(-120.0)) else { panic!() };
    /// assert!(long > short);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // A chain is `G(z^-2)` for the cascade `G(w)` of first-order all-passes `(w - c) / (1 - c w)`,
        // `c = a^2`, so it has an impulse response `h[2m + d] = g[m]` (`d` is 1 for the in-phase
        // chain and 0 for the other) with `g[m] = sum r_k c_k^m` for `m >= 1`. The residues are
        // `r_k = (1 / c_k - c_k) prod_{j != k} (1 - c_j c_k) / (c_k - c_j)`. An input of peak 1
        // leaves at most `sum |h|` past the input's end, and the figure is the first frame past
        // which that sum, bounded by `sum_k |r_k| c_k^m / (1 - c_k)` over the sections, is under
        // `floor / 4` for each of the four sections.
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

impl Default for PhaseSplitter {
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
fn allpass_in_z2(a: f64) -> SecondOrder {
    let a2 = a * a;
    SecondOrder {
        b0: -a2,
        b1: 0.0,
        b2: 1.0,
        a1: 0.0,
        a2: -a2,
    }
}

#[cfg(test)]
mod tests;
