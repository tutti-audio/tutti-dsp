use num_complex::Complex64;
use tutti_buffers::{ChannelCount, ChannelIndex};
use tutti_units::{Db, Hz, Latency, Tail};

/// The error for a question about an output that the filter does not have.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("output {} does not exist: the system has {} outputs", output.get(), outputs.count())]
pub struct OutputOutOfRange {
    /// The output asked for, counted from 0.
    pub output: ChannelIndex,
    /// The number of outputs there are.
    pub outputs: ChannelCount,
}

/// Why [`Lti::frequency_response`] could not answer.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::ResponseError;
///
/// let error = ResponseError::Length { frequencies: 3, gain: 2 };
/// assert_eq!(error.to_string(), "3 frequencies asked for, 2 places to write the gains");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ResponseError {
    /// There is no such output.
    #[error(transparent)]
    Output(#[from] OutputOutOfRange),
    /// The list of frequencies and the space for the answers differ in length.
    #[error("{frequencies} frequencies asked for, {gain} places to write the gains")]
    Length {
        /// The number of frequencies.
        frequencies: usize,
        /// The number of places for answers.
        gain: usize,
    },
}

/// The usual `floor` for [`Lti::tail`]: -60 dB.
///
/// A *decibel* (dB) measures a ratio of levels; -60 dB is a thousandth. It is the level that
/// defines the reverberation time (RT60) of a room.
pub const TAIL_FLOOR: Db = Db::new(-60.0);

/// A filter that can say what it does: its curve, its delay, how long it rings.
///
/// The trait is for *linear time-invariant* filters. *Linear* means two sounds added and then
/// filtered give the same as filtered and then added. *Time-invariant* means it acts the same at
/// any moment.
///
/// A plain volume is one, and so is an equalizer. A compressor is not. Answers come from how the
/// filter is built, not from running sound through it.
///
/// # Examples
///
/// The average of each sample and the one before is a gentle low-pass. It darkens a sound.
///
/// ```
/// use num_complex::Complex64;
/// use tutti_buffers::ChannelIndex;
/// use tutti_dsp_lti::{Lti, ResponseError, TAIL_FLOOR};
/// use tutti_units::{Db, Hz, Latency, Samples, Tail};
///
/// struct Average {
///     sample_rate: f64,
/// }
///
/// impl Lti for Average {
///     fn latency(&self) -> Latency {
///         Latency::ZERO
///     }
///     fn tail(&self, _floor: Db) -> Tail {
///         Tail::Finite(Samples::new(1)) // it remembers one sample
///     }
///     fn frequency_response(
///         &self,
///         output: ChannelIndex,
///         frequencies: &[Hz],
///         gain: &mut [Complex64],
///     ) -> Result<(), ResponseError> {
///         self.check_response(output, frequencies, gain)?;
///         for (f, h) in frequencies.iter().zip(gain) {
///             let w = std::f64::consts::TAU * f.get() / self.sample_rate;
///             // (1 + e^(-jw)) / 2
///             *h = Complex64::new(0.5 + 0.5 * w.cos(), -0.5 * w.sin());
///         }
///         Ok(())
///     }
///     fn spectral_radius(&self) -> Option<f64> {
///         Some(0.0) // no feedback
///     }
///     fn l1_norm(&self) -> Option<f64> {
///         Some(1.0) // never louder than its input
///     }
/// }
///
/// let filter = Average { sample_rate: 48_000.0 };
/// let output = ChannelIndex::new(0).unwrap();
/// let mut gain = [Complex64::new(0.0, 0.0); 3];
/// let frequencies = [Hz::new(0.0), Hz::new(12_000.0), Hz::new(24_000.0)];
/// filter.frequency_response(output, &frequencies, &mut gain)?;
/// // Bass passes, 12 kHz is 3 dB down, and the highest frequency is gone.
/// assert!((gain[0].norm_sqr() - 1.0).abs() < 1e-12);
/// assert!((gain[1].norm_sqr() - 0.5).abs() < 1e-12);
/// assert!(gain[2].norm_sqr() < 1e-12);
///
/// assert!(filter.is_stable());
/// assert_eq!(filter.hinf_norm(), Some(1.0));
/// assert_eq!(filter.tail(TAIL_FLOOR), Tail::Finite(Samples::new(1)));
/// // It has one output, and the answers need as many places as there are frequencies.
/// assert!(filter.check_output(ChannelIndex::new(1).unwrap()).is_err());
/// assert!(filter.frequency_response(output, &[Hz::new(1.0)], &mut gain).is_err());
/// # Ok::<(), ResponseError>(())
/// ```
///
/// # While controls move
///
/// The answers describe the filter with its controls standing still. Two things can differ while
/// they move.
///
/// A moving delay that interpolates in a straight line loses more treble than the still curve
/// shows. Halfway between two samples it removes the highest tone.
///
/// And a [`spectral_radius`](Self::spectral_radius) below 1 at every setting does not show that the
/// filter stays stable while moving between them.
///
/// # Bounds
///
/// [`spectral_radius`](Self::spectral_radius), [`l1_norm`](Self::l1_norm) and
/// [`hinf_norm`](Self::hinf_norm) may be too high but never too low. So no measurement exceeds
/// them.
///
/// # Real-time use
///
/// [`frequency_response`](Self::frequency_response) may allocate, and takes longer for more
/// frequencies. Call it away from the audio thread. The other methods do not allocate, unless an
/// implementation says so.
pub trait Lti {
    /// Returns the number of input signals. The default is one.
    fn inputs(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    /// Returns the number of output signals. The default is one.
    fn outputs(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    /// Returns how many samples late the first response to an input comes out.
    ///
    /// It counts delay the processing needs, such as looking ahead. A delay you can hear on
    /// purpose, such as an echo time, is not counted.
    fn latency(&self) -> Latency;

    /// Returns how long the filter rings after it starts to respond, until it has fallen by
    /// `floor`.
    ///
    /// It is [`Tail::Unbounded`] if it never stops. Intended delays, such as a reverb's pre-delay,
    /// count. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// See [`Lti`](Lti#examples) for an example.
    fn tail(&self, floor: Db) -> Tail;

    /// Writes what the filter does at each of `frequencies` into `gain`.
    ///
    /// Each answer is a complex number `H(e^jω)` with `ω = 2π f / rate`, at the sample rate the
    /// filter was made for. Its size is the change of level, and its angle the shift of phase.
    ///
    /// A filter with several inputs says in its own documentation which input it answers for. An
    /// implementation calls [`check_response`](Self::check_response) first, so that a refused call
    /// writes nothing.
    ///
    /// May allocate, so call it away from the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseError::Output`] if `output` is not below [`outputs`](Self::outputs), and
    /// [`ResponseError::Length`] if the two slices differ in length.
    ///
    /// # Examples
    ///
    /// See [`Lti`](Lti#examples).
    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError>;

    /// Checks that the filter has the output `output`. Use it when implementing the trait.
    ///
    /// # Errors
    ///
    /// Returns [`OutputOutOfRange`] if `output` is not below [`outputs`](Self::outputs).
    ///
    /// # Examples
    ///
    /// See [`Lti`](Lti#examples).
    fn check_output(&self, output: ChannelIndex) -> Result<(), OutputOutOfRange> {
        let outputs = self.outputs();
        match outputs.index(output.get()) {
            Some(_) => Ok(()),
            None => Err(OutputOutOfRange { output, outputs }),
        }
    }

    /// Checks the arguments of [`frequency_response`](Self::frequency_response). Use it when
    /// implementing.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseError::Output`] if `output` is not below [`outputs`](Self::outputs), and
    /// [`ResponseError::Length`] if the two slices differ in length.
    ///
    /// # Examples
    ///
    /// See [`Lti`](Lti#examples).
    fn check_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &[Complex64],
    ) -> Result<(), ResponseError> {
        self.check_output(output)?;
        if frequencies.len() != gain.len() {
            return Err(ResponseError::Length {
                frequencies: frequencies.len(),
                gain: gain.len(),
            });
        }
        Ok(())
    }

    /// Returns a bound on how much of a ring survives from one sample to the next.
    ///
    /// Below 1 every ring dies away, more slowly the closer to 1. This is the *spectral radius*,
    /// the size of the largest pole (feedback factor). `None` means no bound is known.
    fn spectral_radius(&self) -> Option<f64>;

    /// Returns a bound on the loudest output for an input that stays within 1.
    ///
    /// With `|x| <= 1`, every output sample is within this. Use it to rule out clipping. It is the
    /// *l1 norm* of the response to a click. `None` means no bound is known.
    fn l1_norm(&self) -> Option<f64>;

    /// Returns a bound on the largest boost at any frequency: the peak of the response curve.
    ///
    /// Use it to scale a display of the curve. The default is [`l1_norm`](Self::l1_norm), which is
    /// never below it. `None` means no bound is known.
    ///
    /// This is the *H-infinity norm*, `max |H(e^jω)|`.
    fn hinf_norm(&self) -> Option<f64> {
        self.l1_norm()
    }

    /// Returns `true` if no ring in the filter can grow.
    ///
    /// The default is `spectral_radius() < 1.0`, and `false` when that is `None`. A filter with a
    /// sharper test overrides it.
    fn is_stable(&self) -> bool {
        self.spectral_radius().is_some_and(|radius| radius < 1.0)
    }
}

#[cfg(test)]
mod tests;
