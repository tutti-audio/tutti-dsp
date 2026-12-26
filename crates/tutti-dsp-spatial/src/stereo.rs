use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_units::{Latency, Samples, StereoWidth, Tail};

/// Converts a stereo pair between left/right and mid/side coding.
///
/// The mid is the half sum and the side the half difference, `M = (L + R) / 2` and
/// `S = (L - R) / 2`, so `L = M + S` and `R = M - S`: mono is the mid alone, and the pair's width
/// is the side. Both directions are memoryless, so a block renders the same wherever the stream is
/// cut.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::MidSide;
///
/// let input = [0.75f32, 0.5, 0.25, 0.5]; // planar: left = [0.75, 0.5], right = [0.25, 0.5]
/// let mut mid_side = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut mid_side, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// MidSide::Encode.process(&mut block).unwrap();
/// assert_eq!(mid_side, [0.5, 0.5, 0.25, 0.0]);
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
    /// The processing latency: none.
    #[must_use]
    pub const fn latency(self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: not at all.
    #[must_use]
    pub const fn tail(self) -> Tail {
        Tail::None
    }

    /// Converts the two channels of the block's input into the two of its output. Allocates
    /// nothing.
    ///
    /// Decoding what encoding wrote returns each channel exactly where the sum, the difference and
    /// their halves are exact (the halving is always exact), and otherwise within one rounding of
    /// the larger of `|L|` and `|R|` times the width's epsilon.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not two channels. Nothing is processed
    /// then.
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

/// The width of a stereo image: the side of a left/right pair scaled by a [`StereoWidth`] with the
/// mid kept, `L' = M + w S` and `R' = M - w S`.
///
/// A width of 0 is the mono sum (the mid on both sides), 1 is the pair as it is, and a larger one
/// widens the image without making the mid louder. The width moves on a ramp the widening owns
/// ([`retarget`](Self::retarget)): each frame reads the ramp at its own step, so any cut of the
/// stream into blocks renders the same bits.
///
/// A frame read at a width of exactly 1 is the input bit for bit: it is passed on and not rebuilt
/// from a mid and a side, whose sum and difference round. So a widening at the natural width, or
/// one whose ramp has arrived there, changes nothing.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::StereoWidening;
/// use tutti_units::{Samples, StereoWidth};
///
/// let mut widening = StereoWidening::<f32>::new(Samples::new(64));
/// widening.retarget(StereoWidth::MONO);
/// widening.jump_to_target();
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
#[derive(Clone, Debug)]
pub struct StereoWidening<F> {
    width: Ramp<F>,
}

impl<F: Float> StereoWidening<F> {
    /// A widening at the natural width (the pair as it is), whose width reaches a new one in
    /// `steps` frames.
    #[must_use]
    pub fn new(steps: Samples) -> Self {
        Self {
            width: Ramp::new(F::from_unit(StereoWidth::NEUTRAL)).with_steps(steps),
        }
    }

    /// Sets the target to `width`, reached from the current width over the widening's `steps`. A
    /// target equal to the one already set leaves the ramp as it is. Allocates nothing.
    pub fn retarget(&mut self, width: StereoWidth) {
        self.width.retarget(F::from_unit(width));
    }

    /// Moves the width's ramp on as `frames` frames of silence would, bit for bit, without running
    /// them, in constant time. Nothing but the ramp is left from frame to frame, so a caller that
    /// skips silence calls it with the frames it skipped.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spatial::StereoWidening;
    /// use tutti_units::{Samples, StereoWidth};
    ///
    /// let mut widening = StereoWidening::<f32>::new(Samples::new(64));
    /// widening.retarget(StereoWidth::new(2.0).unwrap());
    /// widening.advance(Samples::new(64));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.width.advance(frames);
    }

    /// Moves the width to its target at once, skipping the ramp.
    pub fn jump_to_target(&mut self) {
        self.width.jump_to_target();
    }

    /// The processing latency: none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: not at all.
    #[must_use]
    pub const fn tail(&self) -> Tail {
        Tail::None
    }

    /// Runs the two channels of the block's input into the two of its output at the width in force:
    /// frame `i` of the block is at the ramp's step `taken + 1 + i`, so the first frame after a
    /// retarget is one step along it. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not two channels. Nothing is processed
    /// then, and the ramp does not move.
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

#[cfg(test)]
mod tests;
