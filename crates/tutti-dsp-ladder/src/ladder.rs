//! [`Ladder`], the ladder applied to a block, channel by channel.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Lerp;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{DesignError, Filter, Section};
use tutti_units::{Latency, SampleRate, Samples, Tail};

use crate::{LadderCoefficients, LadderControls};

/// A ladder filter over every channel of a block: one set of coefficients, one set of four
/// integrator words per channel, and the ramp that carries the coefficients from one design to the
/// next.
///
/// It is a [`Filter`] of [`LadderCoefficients`] that designs from [`LadderControls`] at the rate it
/// was built for. The filter owns the ramp (Julius O. Smith, *Introduction to Digital Filters*,
/// "Linear Time-Varying Filters"), so a node never smooths a value the filter smooths; step `k` of
/// `n` is read in closed form from the two ends, so the output is the same bits however the stream
/// is cut into blocks. A ladder is stable under a cutoff or a resonance that moves every frame as
/// far as the saturated models are bounded and the linear one is bounded below a resonance of 1
/// (the tests move the cutoff at audio rate); a resonance of 1 in the linear model is the analog
/// ladder's own oscillation.
///
/// A channel whose state is not finite after a block (a NaN or an infinity in its input reached
/// the recursion) is reset after that block: the block that wrote it is passed on, and the next one
/// starts from silence. A voice engine that runs a ladder per voice calls
/// [`LadderCoefficients::tick`] and does the same with [`Section::is_finite`].
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process), [`retarget`](Self::retarget),
/// [`reset`](Self::reset) and [`tail`](Self::tail) allocate nothing.
///
/// # Examples
///
/// A 24 dB low-pass over a stereo block:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_ladder::{Ladder, LadderControls, LadderSaturation, LadderType};
/// use tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};
///
/// let controls = LadderControls {
///     ty: LadderType::LP24,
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
/// // A constant input settles at the DC gain of the loop, 1 / (1 + k), through the saturators.
/// assert!((output[511] - 0.1 / 3.0).abs() < 1e-3);
/// ```
#[derive(Clone, Debug)]
pub struct Ladder<F: Float + Lerp> {
    rate: SampleRate,
    filter: Filter<LadderCoefficients<F>>,
}

impl<F: Float + Lerp> Ladder<F> {
    /// A silent ladder of `width` channels at `controls` and `rate`. A new design reached by
    /// [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates: build it on the
    /// control side.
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

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// Aims the coefficients at `controls`: they move in a line from where they are over the
    /// ladder's `steps`. The state is kept. No allocation.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`new`](Self::new); the ladder is left as it was.
    pub fn retarget(&mut self, controls: &LadderControls) -> Result<(), DesignError> {
        self.filter
            .retarget(LadderCoefficients::new(controls, self.rate)?);
        Ok(())
    }

    /// Rests the coefficients on their target now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.filter.jump_to_target();
    }

    /// Silences the recursion of every channel. The coefficients keep their target.
    pub fn reset(&mut self) {
        self.filter.reset();
    }

    /// The processing latency: none, a ladder answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.filter.latency()
    }

    /// How long the ladder rings after its input stops, until it is [`TAIL_FLOOR`] down, for the
    /// design it is aimed at.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.filter.tail()
    }

    /// The tail of the ladder as `controls` design it, without aiming at them: for a node that
    /// reports the tail before a control change arrives.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`new`](Self::new).
    pub fn tail_at(&self, controls: &LadderControls) -> Result<Tail, DesignError> {
        Ok(LadderCoefficients::<F>::new(controls, self.rate)?.tail(TAIL_FLOOR))
    }

    /// Runs channel `c` of the block's input through the ladder into channel `c` of its output,
    /// frame `i` at the coefficients of step `taken + 1 + i` of the ramp. No allocation.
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
