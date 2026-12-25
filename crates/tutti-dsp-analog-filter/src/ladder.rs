use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_section::{DesignError, Filter, Section};
use tutti_units::{Db, Latency, Real, SampleRate, Samples, Tail};

use crate::{LadderCoefficients, LadderControls};

/// A Moog-style ladder filter that processes whole blocks of audio, with a cutoff and resonance
/// that can change smoothly between blocks.
///
/// It applies the ladder to a block, channel by channel. It is a [`Filter`] of
/// [`LadderCoefficients`] that designs from [`LadderControls`] at the rate it was built for: one
/// set of coefficients, four stored integrator values per channel, and the ramp that carries the
/// coefficients from one design to the next. The filter owns the ramp, so the caller must not
/// smooth the same coefficients a second time; step `k` of `n` is read in closed form from the two
/// ends, so the output is the same bits however the stream is cut into blocks.
///
/// With the saturating models the output stays bounded however fast the cutoff or resonance moves.
/// With the linear model it stays bounded as long as the resonance is below 1; at a resonance of 1
/// the filter oscillates on its own, as the analog ladder does.
///
/// A channel whose state is not finite after a block (a NaN or an infinity in its input reached
/// the recursion) is reset after that block: the block that wrote it is passed on, and the next one
/// starts from the zero state. A polyphonic synthesizer that runs a ladder per voice calls
/// [`LadderCoefficients::tick`] and does the same with
/// [`Section::is_finite`].
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process),
/// [`retarget`](Self::retarget), [`reset`](Self::reset) and [`tail`](Self::tail) allocate nothing.
/// Like every filter here, a ladder's ring ends at exactly 0, its state set there once under
/// [`negligible()`](tutti_dsp_section::negligible); the caller's flush-to-zero (the
/// `flush_denormals` crate's `with_no_denormals`) keeps the way there fast.
///
/// # Examples
///
/// A 24 dB low-pass over a stereo block:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
/// use tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};
///
/// let controls = LadderControls {
///     ladder_type: LadderType::LP24,
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::new(0.5).unwrap(),
///     drive: Drive::UNITY,
///     saturation: LadderSaturation::PerStage,
/// };
/// let mut ladder =
///     Ladder::<f32>::new(ChannelCount::STEREO, SampleRate::HZ_48000, &controls, Samples::new(64))
///         .unwrap();
///
/// let input = [0.1f32; 2 * 512];
/// let mut output = [0.0f32; 2 * 512];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// ladder.process(&mut block).unwrap();
/// // A constant input converges to the DC gain of the loop, 1 / (1 + k), through the saturators.
/// assert!((output[511] - 0.1 / 3.0).abs() < 1e-3);
/// ```
#[derive(Clone, Debug)]
pub struct Ladder<F: Real> {
    rate: SampleRate,
    filter: Filter<LadderCoefficients<F>>,
}

impl<F: Real> Ladder<F> {
    /// Creates a ladder for `width` channels at `controls` and `rate`, with a zero state. A later
    /// [`retarget`](Self::retarget) takes `steps` frames to reach its design.
    ///
    /// # Real-time
    ///
    /// Allocates the states. Call it during setup, not from a real-time audio callback.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist frequency.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        controls: &LadderControls,
        steps: Samples,
    ) -> Result<Self, DesignError> {
        Ok(Self {
            rate,
            filter: Filter::new(width, LadderCoefficients::new(controls, rate)?, steps),
        })
    }

    /// As [`new`](Self::new) with the controls moved into their ranges as
    /// [`LadderCoefficients::new_clamped`] says, so none are refused.
    ///
    /// # Real-time
    ///
    /// Allocates the states. Call it during setup, not from a real-time audio callback.
    #[must_use]
    pub fn new_clamped(
        width: ChannelCount,
        rate: SampleRate,
        controls: &LadderControls,
        steps: Samples,
    ) -> Self {
        Self {
            rate,
            filter: Filter::new(
                width,
                LadderCoefficients::new_clamped(controls, rate),
                steps,
            ),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// Moves the filter smoothly to the design of `controls`: the coefficients change in a straight
    /// line over the ladder's `steps` frames, and the filter's state is kept. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`new`](Self::new); the ladder is left as it was.
    pub fn retarget(&mut self, controls: &LadderControls) -> Result<(), DesignError> {
        self.filter
            .retarget(LadderCoefficients::new(controls, self.rate)?);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with the controls moved into their ranges as
    /// [`LadderCoefficients::new_clamped`] says, so none are refused. Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &LadderControls) {
        self.filter
            .retarget(LadderCoefficients::new_clamped(controls, self.rate));
    }

    /// Moves the coefficients to the target design at once, skipping the ramp. Call it after
    /// building a ladder whose first design should apply from the first frame.
    pub fn jump_to_target(&mut self) {
        self.filter.jump_to_target();
    }

    /// Returns every channel to the zero state, as if the input had always been silent. The
    /// coefficients keep their target.
    pub fn reset(&mut self) {
        self.filter.reset();
    }

    /// The processing latency: none, a ladder answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.filter.latency()
    }

    /// How long the ladder rings after its input stops, until its output stays `floor` below
    /// the input's peak for every input, for the design it is aimed at ([`Filter::tail`]):
    /// [`Tail::Unknown`] while the ramp to a new design is in flight. The figure is proven for
    /// [`Linear`](crate::LadderSaturation::Linear) at any level and for the saturating models at a signal small
    /// against their knees, where each `tanh` is the identity; a loud signal is not covered.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.filter.tail(floor)
    }

    /// Returns the tail that [`tail`](Self::tail) would report at `floor` if the ladder were
    /// retargeted to `controls`, without changing the ladder, so a caller can learn the ring-out before it
    /// applies a control change.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`new`](Self::new).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
    /// use tutti_units::{Db, Drive, Hz, Resonance, SampleRate, Samples, Tail};
    ///
    /// let controls = |cutoff: f64| LadderControls {
    ///     ladder_type: LadderType::LP24,
    ///     cutoff: Hz::new(cutoff),
    ///     resonance: Resonance::new(0.5).unwrap(),
    ///     drive: Drive::UNITY,
    ///     saturation: LadderSaturation::Linear,
    /// };
    /// let rate = SampleRate::HZ_48000;
    /// let mut ladder =
    ///     Ladder::<f64>::new(ChannelCount::MONO, rate, &controls(5_000.0), Samples::new(16))
    ///         .unwrap();
    /// let floor = Db::new(-60.0);
    /// let asked = ladder.tail_at(&controls(100.0), floor).unwrap();
    /// assert!(matches!(asked, Tail::Finite(_)));
    /// ladder.retarget(&controls(100.0)).unwrap();
    /// // The ramp to the new design is in flight, and a tail across a ramp is not known.
    /// assert_eq!(ladder.tail(floor), Tail::Unknown);
    /// ```
    pub fn tail_at(&self, controls: &LadderControls, floor: Db) -> Result<Tail, DesignError> {
        Ok(LadderCoefficients::<F>::new(controls, self.rate)?.tail(floor))
    }
}

impl<F: Real> Ladder<F> {
    /// As [`tail_at`](Self::tail_at) with the controls moved into their ranges as
    /// [`LadderCoefficients::new_clamped`] says, so none are refused.
    #[must_use]
    pub fn tail_at_clamped(&self, controls: &LadderControls, floor: Db) -> Tail {
        LadderCoefficients::<F>::new_clamped(controls, self.rate).tail(floor)
    }
}

impl<F: Float> Ladder<F> {
    /// Filters one block: channel `c` of the input goes through the ladder into channel `c` of the
    /// output. While a retarget is in progress the coefficients advance one step per frame, so the
    /// output does not depend on how the stream is cut into blocks. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the ladder's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.filter.process(block)
    }
}

#[cfg(test)]
mod tests;
