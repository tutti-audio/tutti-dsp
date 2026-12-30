use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_section::{DesignError, Filter, Section};
use tutti_units::{Db, Latency, Real, SampleRate, Samples, Tail};

use crate::{LadderCoefficients, LadderControls};

/// A Moog-style ladder filter for blocks of audio, whose controls glide when you change them.
///
/// Give it [`LadderControls`]. It works on any number of channels.
///
/// For one ladder per synthesizer voice, use [`LadderCoefficients`] directly.
///
/// # Examples
///
/// A constant input shows that resonance takes away bass:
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
///     saturation: LadderSaturation::Linear,
/// };
/// let mut ladder =
///     Ladder::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &controls, Samples::new(64))?;
///
/// let input = [0.3f32; 512];
/// let mut output = [0.0f32; 512];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
/// ladder.process(&mut block)?;
/// // At resonance 0.5 a constant comes out at a third of its level.
/// assert!((output[511] - 0.1).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Changing the controls while playing
///
/// [`retarget`](Self::retarget) moves the coefficients to the new design over `steps` samples, the
/// number given to [`new`](Self::new). Do not smooth the controls a second time yourself.
///
/// The output does not depend on how the audio is cut into blocks.
///
/// # Stability
///
/// With saturation the output stays bounded however fast the controls move. With
/// [`LadderSaturation::Linear`](crate::LadderSaturation::Linear) it stays bounded while the
/// resonance is below 1.
///
/// At a resonance of 1 the ladder rings on its own at the cutoff, as the analog circuit does.
///
/// # Bad input
///
/// A NaN or an infinity in the input gets into the state. Such a channel is reset after the block,
/// and the next block starts from silence.
#[derive(Clone, Debug)]
pub struct Ladder<F: Real> {
    rate: SampleRate,
    filter: Filter<LadderCoefficients<F>>,
}

impl<F: Real> Ladder<F> {
    /// Creates a ladder for `width` channels, starting from silence.
    ///
    /// A later [`retarget`](Self::retarget) takes `steps` samples to arrive.
    ///
    /// This allocates, so call it during setup and not in an audio callback.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless the cutoff is above 0 Hz and below half the sample
    /// rate.
    ///
    /// See [`Ladder`] for an example.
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

    /// As [`new`](Self::new), but never fails: controls out of range are moved into range.
    ///
    /// This allocates, so call it during setup and not in an audio callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
    /// use tutti_units::{Db, Drive, Hz, Resonance, SampleRate, Samples};
    ///
    /// let controls = LadderControls {
    ///     ladder_type: LadderType::LP24,
    ///     cutoff: Hz::new(1e9),
    ///     resonance: Resonance::MIN,
    ///     drive: Drive::UNITY,
    ///     saturation: LadderSaturation::Linear,
    /// };
    /// let rate = SampleRate::HZ_48000;
    /// assert!(Ladder::<f32>::new(ChannelCount::MONO, rate, &controls, Samples::new(64)).is_err());
    /// let mut ladder = Ladder::<f32>::new_clamped(ChannelCount::MONO, rate, &controls, Samples::new(64));
    /// ladder.retarget_clamped(&controls);
    /// let _tail = ladder.tail_at_clamped(&controls, Db::new(-60.0));
    /// ```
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// Glides to new controls, keeping the state.
    ///
    /// The coefficients move in a straight line over `steps` samples. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] as [`new`](Self::new) does. The ladder is left as it was.
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
    pub fn retarget(&mut self, controls: &LadderControls) -> Result<(), DesignError> {
        self.filter
            .retarget(LadderCoefficients::new(controls, self.rate)?);
        Ok(())
    }

    /// As [`retarget`](Self::retarget), but never fails: controls out of range are moved into
    /// range.
    ///
    /// See [`new_clamped`](Self::new_clamped) for an example.
    pub fn retarget_clamped(&mut self, controls: &LadderControls) {
        self.filter
            .retarget(LadderCoefficients::new_clamped(controls, self.rate));
    }

    /// Skips any glide and takes the target controls at once.
    ///
    /// A new ladder already starts at its initial controls.
    pub fn jump_to_target(&mut self) {
        self.filter.jump_to_target();
    }

    /// Returns every channel to silence. The controls are kept, and a glide ends at them.
    pub fn reset(&mut self) {
        self.filter.reset();
    }

    /// Returns the delay the ladder adds: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.filter.latency()
    }

    /// Returns how long the ladder keeps sounding after its input stops, as [`Filter::tail`].
    ///
    /// It is [`Tail::Unknown`] while a glide is under way.
    ///
    /// The result is proven for [`Linear`](crate::LadderSaturation::Linear). For the saturating
    /// models it covers a quiet signal; see [`LadderCoefficients`].
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.filter.tail(floor)
    }

    /// Returns the tail the ladder would have with `controls`, without changing it.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] as [`new`](Self::new) does.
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
    ///     Ladder::<f64>::new(ChannelCount::MONO, rate, &controls(5_000.0), Samples::new(16))?;
    /// let floor = Db::new(-60.0);
    /// let asked = ladder.tail_at(&controls(100.0), floor)?;
    /// assert!(matches!(asked, Tail::Finite(_)));
    /// ladder.retarget(&controls(100.0))?;
    /// // Gliding: not known yet.
    /// assert_eq!(ladder.tail(floor), Tail::Unknown);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn tail_at(&self, controls: &LadderControls, floor: Db) -> Result<Tail, DesignError> {
        Ok(LadderCoefficients::<F>::new(controls, self.rate)?.tail(floor))
    }
}

impl<F: Real> Ladder<F> {
    /// As [`tail_at`](Self::tail_at), but never fails: controls out of range are moved into range.
    ///
    /// See [`new_clamped`](Self::new_clamped) for an example.
    #[must_use]
    pub fn tail_at_clamped(&self, controls: &LadderControls, floor: Db) -> Tail {
        LadderCoefficients::<F>::new_clamped(controls, self.rate).tail(floor)
    }
}

impl<F: Float> Ladder<F> {
    /// Filters one block: each input channel into the same output channel. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the ladder's width. Nothing is
    /// processed then.
    ///
    /// See [`Ladder`] for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.filter.process(block)
    }
}

impl<F: Real> StatefulProcessor for Ladder<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.filter.is_ramping()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        self.filter.is_at_rest()
    }

    fn advance(&mut self, frames: Samples) {
        self.filter.advance(frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
