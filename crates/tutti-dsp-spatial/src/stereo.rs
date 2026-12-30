use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Latency, Samples, StereoWidth, Tail};

/// Converts a stereo pair between left/right and mid/side.
///
/// The *mid* is what the two channels share and the *side* is how they differ: `M = (L + R) / 2`
/// and `S = (L - R) / 2`. Going back, `L = M + S` and `R = M - S`. Process the mid and side
/// separately to treat the centre of a mix apart from its edges.
///
/// # Examples
///
/// Encode two frames, then decode them back:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::MidSide;
/// use tutti_units::{Latency, Tail};
///
/// // Neither direction delays the sound or rings on.
/// assert_eq!(MidSide::Encode.latency(), Latency::ZERO);
/// assert_eq!(MidSide::Encode.tail(), Tail::None);
///
/// let stereo = [0.75f32, 0.5, 0.25, 0.5]; // left = [0.75, 0.5], right = [0.25, 0.5]
/// let mut mid_side = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&stereo, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut mid_side, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// MidSide::Encode.process(&mut block).unwrap();
/// assert_eq!(mid_side, [0.5, 0.5, 0.25, 0.0]); // mid = [0.5, 0.5], side = [0.25, 0.0]
///
/// let mut back = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&mid_side, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut back, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// MidSide::Decode.process(&mut block).unwrap();
/// assert_eq!(back, stereo);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MidSide {
    /// Left/right in, mid/side out: channel 0 is `(L + R) / 2`, channel 1 is `(L - R) / 2`.
    Encode,
    /// Mid/side in, left/right out: channel 0 is `M + S`, channel 1 is `M - S`.
    Decode,
}

impl MidSide {
    /// Returns the processing delay, which is none.
    ///
    /// See [`MidSide`] for an example.
    #[must_use]
    pub const fn latency(self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: not at all.
    ///
    /// See [`MidSide`] for an example.
    #[must_use]
    pub const fn tail(self) -> Tail {
        Tail::None
    }

    /// Converts the two input channels of `block` into its two output channels.
    ///
    /// Encoding and then decoding returns each channel exactly where the sum, the difference and
    /// their halves are exact. Otherwise it is within one rounding of the larger of `|L|` and
    /// `|R|`, times the float's epsilon.
    ///
    /// This does not allocate. See [`MidSide`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output of the block is not two channels. Nothing
    /// is processed then.
    pub fn process<F: Float>(self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::STEREO, ChannelCount::STEREO)?;
        let (input, mut output) = block.split();
        let (a, b) = (input.plane(0), input.plane(1));
        let half = F::lit(0.5);
        let (mut first, mut second) = output.split_channels_mut(1);
        let (o0, o1) = (first.plane_mut(0), second.plane_mut(0));
        for (((&a, &b), o0), o1) in a.iter().zip(b).zip(o0).zip(o1) {
            match self {
                Self::Encode => {
                    *o0 = (a + b) * half;
                    *o1 = (a - b) * half;
                }
                Self::Decode => {
                    *o0 = a + b;
                    *o1 = a - b;
                }
            }
        }
        Ok(())
    }
}

/// Makes a stereo image narrower or wider.
///
/// It keeps the *mid* (what left and right share) and scales the *side* (how they differ) by a
/// [`StereoWidth`] `w`: `L' = M + w S` and `R' = M - w S`. A width of 0 is mono, 1 leaves the pair
/// as it is, and more than 1 widens it without making the middle louder.
///
/// A new width is reached over a number of frames, so that a turn of the knob does not click.
///
/// # Examples
///
/// Fold a hard-left frame to mono:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::StereoWidening;
/// use tutti_units::{Samples, StereoWidth};
///
/// // A new width is reached in 64 frames.
/// let mut widening = StereoWidening::<f32>::new(Samples::new(64));
/// widening.retarget(StereoWidth::MONO);
/// widening.jump_to_target(); // or at once, as here
///
/// let input = [1.0f32, 0.0]; // one frame: left 1, right 0
/// let mut output = [0.0f32; 2];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// widening.process(&mut block).unwrap();
/// assert_eq!(output, [0.5, 0.5]); // both sides are the mid
/// ```
///
/// # At the natural width
///
/// A frame read at a width of exactly 1 is the input, bit for bit. It is copied, not rebuilt from a
/// mid and a side, whose sum and difference would round.
#[derive(Clone, Debug)]
pub struct StereoWidening<F> {
    width: Ramp<F>,
}

impl<F: Float> StereoWidening<F> {
    /// Creates a widening at width 1, which reaches a new width in `steps` frames.
    ///
    /// See [`StereoWidening`] for an example.
    #[must_use]
    pub fn new(steps: Samples) -> Self {
        Self {
            width: Ramp::new(F::from_unit(StereoWidth::NEUTRAL)).with_steps(steps),
        }
    }

    /// Sets the width to move to, over the widening's `steps` frames.
    ///
    /// Setting the target that is already set leaves the glide as it is. This does not allocate.
    /// See [`StereoWidening`] for an example.
    pub fn retarget(&mut self, width: StereoWidth) {
        self.width.retarget(F::from_unit(width));
    }

    /// Moves the glide on by `frames` frames without processing audio.
    ///
    /// The width ends where processing that many silent frames would put it, in constant time. Call
    /// it with the frames you skipped during silence.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spatial::StereoWidening;
    /// use tutti_units::{Samples, StereoWidth};
    ///
    /// let mut widening = StereoWidening::<f32>::new(Samples::new(64));
    /// widening.retarget(StereoWidth::new(2.0).unwrap());
    /// widening.advance(Samples::new(64)); // the glide is over
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.width.advance(frames);
    }

    /// Moves to the target width at once.
    pub fn jump_to_target(&mut self) {
        self.width.jump_to_target();
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: not at all.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub const fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Widens or narrows the stereo input of `block` into its stereo output.
    ///
    /// The first frame after a [`retarget`](Self::retarget) is already one step along the glide.
    /// This does not allocate. See [`StereoWidening`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output of the block is not two channels. Nothing
    /// is processed then, and the glide does not move.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::STEREO, ChannelCount::STEREO)?;
        let width = self.width.block(block.frames());
        let (input, mut output) = block.split();
        let (l, r) = (input.plane(0), input.plane(1));
        let half = F::lit(0.5);
        let (mut first, mut second) = output.split_channels_mut(1);
        let (o_l, o_r) = (first.plane_mut(0), second.plane_mut(0));
        for (i, (((&l, &r), o_l), o_r)) in l.iter().zip(r).zip(o_l).zip(o_r).enumerate() {
            let w = width.value_at(i);
            if w == F::ONE {
                (*o_l, *o_r) = (l, r);
                continue;
            }
            let (mid, side) = ((l + r) * half, (l - r) * half);
            *o_l = mid + w * side;
            *o_r = mid - w * side;
        }
        Ok(())
    }
}

impl<F: Float + Send> StatefulProcessor for StereoWidening<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.width.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        true
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::jump_to_target(self);
    }
}

#[cfg(test)]
mod tests;
