//! [`Lti`], a linear time-invariant system, and [`TAIL_FLOOR`], the level a tail is measured to.
//! The frequency response is a query after Julius O. Smith, *Introduction to Digital Filters*, and
//! the norms are after Doyle, Francis and Tannenbaum, *Feedback Control Theory*; the latency and the
//! tail are what a processor reports of itself and are not properties of `H(z)`.

use num_complex::Complex64;
use tutti_buffers::{ChannelCount, ChannelIndex};
use tutti_units::{Db, Hz, Latency, Tail};

/// A response was asked of an output the system does not have.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, ChannelIndex};
/// use tutti_dsp_lti::OutputOutOfRange;
///
/// let error = OutputOutOfRange {
///     output: ChannelIndex::new(2).unwrap(),
///     outputs: ChannelCount::STEREO,
/// };
/// assert_eq!(error.to_string(), "output 2 does not exist: the system has 2 outputs");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("output {} does not exist: the system has {} outputs", output.get(), outputs.count())]
pub struct OutputOutOfRange {
    /// The output asked for.
    pub output: ChannelIndex,
    /// The number of outputs the system has.
    pub outputs: ChannelCount,
}

/// A call to [`Lti::frequency_response`] that cannot be answered.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::ResponseError;
///
/// let error = ResponseError::Length { freqs: 3, gain: 2 };
/// assert_eq!(error.to_string(), "3 frequencies asked for, 2 places to write the gains");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ResponseError {
    /// The output asked for is not one the system has.
    #[error(transparent)]
    Output(#[from] OutputOutOfRange),
    /// `freqs` and `gain` have different lengths.
    #[error("{freqs} frequencies asked for, {gain} places to write the gains")]
    Length {
        /// The number of frequencies.
        freqs: usize,
        /// The length of the slice the gains are written to.
        gain: usize,
    },
}

/// The usual `floor` of [`Lti::tail`]: -60 dB, the level that defines the reverberation time
/// (RT60), the time a sound takes to fall by 60 dB.
pub const TAIL_FLOOR: Db = Db::new(-60.0);

/// A linear time-invariant (LTI) system: one whose output for a sum of inputs is the sum of the
/// outputs, and whose response does not depend on when the input arrives. A system with no memory
/// is a gain matrix.
///
/// The queries are the system's invariants, answered from its structure and never from its
/// realization. A response `H(z)` exists if and only if the system is linear and commutes with the
/// unit delay. A nonlinear member (a ladder filter's `tanh`, a compressor) has none; one with a
/// small-signal model implements `Lti` for that model, and the analysis applies to it.
///
/// The queries describe a system at fixed controls, not while its controls move, and two limits
/// follow. A frozen response overstates decay near Nyquist under a delay modulated with linear
/// interpolation: a fractional delay of one half cancels a tone there and the modulation visits
/// every fraction. And a frozen [`spectral_radius`](Self::spectral_radius) below 1 does not imply
/// that the system is stable while its controls move.
///
/// [`spectral_radius`](Self::spectral_radius), [`l1_norm`](Self::l1_norm) and
/// [`hinf_norm`](Self::hinf_norm) are sufficient bounds: they never fall under the true figure, so
/// no measurement of the system exceeds them. The l1 and H-infinity norms are the usual ones
/// (after Doyle, Francis and Tannenbaum, *Feedback Control Theory*, 1992).
///
/// # Examples
///
/// A gain of one half:
///
/// ```
/// use num_complex::Complex64;
/// use tutti_buffers::ChannelIndex;
/// use tutti_dsp_lti::{Lti, ResponseError};
/// use tutti_units::{Db, Hz, Latency, Tail};
///
/// struct Half;
///
/// impl Lti for Half {
///     fn latency(&self) -> Latency { Latency::ZERO }
///     fn tail(&self, _floor: Db) -> Tail { Tail::None }
///     fn frequency_response(
///         &self,
///         output: ChannelIndex,
///         freqs: &[Hz],
///         gain: &mut [Complex64],
///     ) -> Result<(), ResponseError> {
///         self.check_response(output, freqs, gain)?;
///         gain.fill(Complex64::new(0.5, 0.0));
///         Ok(())
///     }
///     fn spectral_radius(&self) -> Option<f64> { Some(0.0) }
///     fn l1_norm(&self) -> Option<f64> { Some(0.5) }
/// }
///
/// let mut gain = [Complex64::new(0.0, 0.0); 2];
/// let freqs = [Hz::new(100.0), Hz::new(1_000.0)];
/// let first = ChannelIndex::new(0).unwrap();
/// Half.frequency_response(first, &freqs, &mut gain)?;
/// assert_eq!(gain, [Complex64::new(0.5, 0.0); 2]);
/// // There is no second output, and three frequencies do not fit two places.
/// assert!(Half.frequency_response(ChannelIndex::new(1).unwrap(), &freqs, &mut gain).is_err());
/// assert!(Half.frequency_response(first, &[Hz::new(1.0); 3], &mut gain).is_err());
/// assert!(Half.is_stable());
/// assert_eq!(Half.hinf_norm(), Some(0.5));
/// # Ok::<(), ResponseError>(())
/// ```
///
/// # Real-time
///
/// [`frequency_response`](Self::frequency_response) may allocate, and its work grows with the
/// number of frequencies asked for: call it on the control side. The other methods do not allocate
/// and run no loop of unbounded length unless an implementation says so.
pub trait Lti {
    /// Returns the number of input signals. The default is one.
    fn inputs(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    /// Returns the number of output signals. The default is one.
    fn outputs(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    /// Returns the delay the processing itself adds, in frames: how late the first response to an
    /// input arrives.
    ///
    /// A look-ahead or the block of a convolver counts. Musical delay (a pre-delay, a delay time, a
    /// tap spacing) is part of the sound and is never counted here.
    fn latency(&self) -> Latency;

    /// Returns how long the response keeps ringing after its onset, until its level has fallen by
    /// `floor` from the level it carried, or [`Tail::Unbounded`] if it never does.
    ///
    /// Musical delay counts toward it, as a reverb's pre-delay does. [`TAIL_FLOOR`] is the usual
    /// `floor`.
    fn tail(&self, floor: Db) -> Tail;

    /// Writes the frequency response `H(e^jω)` from the system's input to output `output`, at each
    /// frequency of `freqs`, into `gain`, where `ω = 2π f / rate` for the sample rate the system
    /// was built for. A system with more than one input says in its own docs which input it
    /// answers.
    ///
    /// `gain` and `freqs` have the same length. An implementation starts with
    /// [`check_response`](Self::check_response), so that a call it cannot answer writes nothing.
    ///
    /// # Errors
    ///
    /// [`ResponseError::Output`] if `output` is not below [`outputs`](Self::outputs), and
    /// [`ResponseError::Length`] if `gain` and `freqs` differ in length. Nothing is written then.
    ///
    /// # Real-time
    ///
    /// May allocate; call it away from the audio thread.
    fn frequency_response(
        &self,
        output: ChannelIndex,
        freqs: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError>;

    /// Checks that `output` names an output of this system.
    ///
    /// # Errors
    ///
    /// [`OutputOutOfRange`] if `output` is not below [`outputs`](Self::outputs).
    fn check_output(&self, output: ChannelIndex) -> Result<(), OutputOutOfRange> {
        let outputs = self.outputs();
        match outputs.index(output.get()) {
            Some(_) => Ok(()),
            None => Err(OutputOutOfRange { output, outputs }),
        }
    }

    /// Checks the arguments of [`frequency_response`](Self::frequency_response): that `output`
    /// names an output of this system and that `gain` has a place for each of `freqs`.
    ///
    /// # Errors
    ///
    /// [`ResponseError::Output`] if `output` is not below [`outputs`](Self::outputs), and
    /// [`ResponseError::Length`] if `gain` and `freqs` differ in length.
    fn check_response(
        &self,
        output: ChannelIndex,
        freqs: &[Hz],
        gain: &[Complex64],
    ) -> Result<(), ResponseError> {
        self.check_output(output)?;
        if freqs.len() != gain.len() {
            return Err(ResponseError::Length {
                freqs: freqs.len(),
                gain: gain.len(),
            });
        }
        Ok(())
    }

    /// Returns an upper bound on the largest magnitude of the system's poles, the spectral radius
    /// of its state-transition matrix. A value below 1 means every mode decays; the closer to 1,
    /// the slower the slowest one. `None` when no bound is known.
    fn spectral_radius(&self) -> Option<f64>;

    /// Returns an upper bound on `||h||_1`, the l1 norm of the impulse response: the gain from a
    /// bounded input to a bounded output (BIBO), so that `|x| <= 1` gives `|y| <= l1_norm`, the
    /// guarantee against overs. `None` when no bound is known.
    fn l1_norm(&self) -> Option<f64>;

    /// Returns an upper bound on `||H||_inf`, the peak of `|H(e^jω)|`: what a response display
    /// scales to. A system with nothing tighter returns [`l1_norm`](Self::l1_norm), which is never
    /// below it. `None` when no bound is known.
    fn hinf_norm(&self) -> Option<f64> {
        self.l1_norm()
    }

    /// Returns whether no state of the system can grow.
    ///
    /// The default is `spectral_radius() < 1.0`. A system with a sharper test overrides it: a
    /// reverb network accepts a loop of gain 1, whose radius is 1, and refuses figures that the
    /// radius does not look at.
    fn is_stable(&self) -> bool {
        self.spectral_radius().is_some_and(|radius| radius < 1.0)
    }
}

#[cfg(test)]
mod tests;
