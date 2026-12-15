//! [`Lti`], a linear time-invariant system, and [`TAIL_FLOOR`], the level a tail is measured to.

use tutti_buffers::{ChannelCount, ChannelIndex};
use tutti_units::{Db, Hz, Latency, Tail};

use num_complex::Complex64;

/// The level a tail is measured to when nothing says otherwise: -60 dB, the definition of a
/// reverberation time (RT60).
pub const TAIL_FLOOR: Db = Db::new(-60.0);

/// A linear time-invariant (LTI) system: one whose output for a sum of inputs is the sum of the
/// outputs, and whose response does not depend on when the input arrives. Order 0 is a gain
/// matrix.
///
/// The queries are the system's invariants, answered from its structure and never from its
/// realization. A response `H(z)` exists if and only if the system is linear and commutes with
/// the unit delay. A nonlinear member (a ladder filter's `tanh`, a compressor) has none; one with
/// a small-signal model implements `Lti` for that model, and the analysis applies to it.
///
/// The queries describe a system at fixed controls, not while its controls move, and two limits
/// follow. A frozen response overstates decay near Nyquist under a delay modulated with linear
/// interpolation: a fractional delay of one half cancels a tone there and the modulation visits
/// every fraction. And a frozen [`spectral_radius`](Self::spectral_radius) below 1 does not
/// imply that the system is stable while its controls move.
///
/// [`spectral_radius`](Self::spectral_radius), [`l1_norm`](Self::l1_norm) and
/// [`hinf_norm`](Self::hinf_norm) are sufficient bounds: they never fall under the true figure,
/// so no measurement of the system exceeds them. The l1 and H-infinity norms are those of
/// Doyle, Francis and Tannenbaum, *Feedback Control Theory* (1992).
///
/// # Examples
///
/// A gain of one half:
///
/// ```
/// use tutti_buffers::ChannelIndex;
/// use tutti_dsp_core::{Complex64, Lti};
/// use tutti_units::{Db, Hz, Latency, Tail};
///
/// struct Half;
///
/// impl Lti for Half {
///     fn latency(&self) -> Latency { Latency::ZERO }
///     fn tail(&self, _floor: Db) -> Tail { Tail::None }
///     fn frequency_response(&self, output: ChannelIndex, freqs: &[Hz], gain: &mut [Complex64]) {
///         assert_eq!(output.get(), 0, "one output");
///         gain.fill(Complex64::new(0.5, 0.0));
///     }
///     fn spectral_radius(&self) -> f64 { 0.0 }
///     fn l1_norm(&self) -> f64 { 0.5 }
/// }
///
/// assert!(Half.is_stable());
/// assert_eq!(Half.hinf_norm(), 0.5);
/// ```
pub trait Lti {
    /// The number of input signals. The default is one.
    fn inputs(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    /// The number of output signals. The default is one.
    fn outputs(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    /// The processing part of the onset of the impulse response: a lookahead, or a convolver's
    /// partition.
    ///
    /// Musical delay (a pre-delay, a delay time, a tap spacing) is not latency and is never
    /// counted here.
    fn latency(&self) -> Latency;

    /// How long the response rings past its onset, until it is `floor` below what it carried.
    /// Musical delay counts toward it, as a reverb's pre-delay does. [`Tail::Unbounded`] when it
    /// never gets there. [`TAIL_FLOOR`] is the usual `floor`.
    fn tail(&self, floor: Db) -> Tail;

    /// Writes `H(e^jw)` from the system's input to output `output`, at each frequency of `freqs`
    /// into `gain` (the same length). Control side: it may allocate.
    ///
    /// # Panics
    ///
    /// If `output` is not below [`outputs`](Self::outputs).
    fn frequency_response(&self, output: ChannelIndex, freqs: &[Hz], gain: &mut [Complex64]);

    /// An upper bound on the spectral radius of the state map: the slowest decay per frame. The
    /// system is stable when it is below 1.
    fn spectral_radius(&self) -> f64;

    /// An upper bound on `||h||_1`, the l1 norm of the impulse response: the gain from a bounded
    /// input to a bounded output (BIBO), so that `|x| <= 1` gives `|y| <= l1_norm`, the guarantee
    /// against overs. Infinity when no bound is known.
    fn l1_norm(&self) -> f64;

    /// An upper bound on `||H||_inf`, the peak of `|H(e^jw)|`: what a response display scales
    /// to. A system with nothing tighter returns [`l1_norm`](Self::l1_norm), which is never below
    /// it.
    fn hinf_norm(&self) -> f64 {
        self.l1_norm()
    }

    /// Whether no state can grow. By default the spectral radius is under 1; a system whose
    /// structure gives a sharper test overrides it (a reverb network accepts a frozen loop,
    /// which has radius 1, and refuses hostile figures the radius does not look at).
    fn is_stable(&self) -> bool {
        self.spectral_radius() < 1.0
    }
}

#[cfg(test)]
mod tests;
