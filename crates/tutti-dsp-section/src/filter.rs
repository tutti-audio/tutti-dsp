//! [`Filter`], a section applied to a block, channel by channel.

use alloc::boxed::Box;
use alloc::vec;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_units::{Latency, Samples, Tail};

use crate::{Section, tail_at};

/// Applies a [`Section`] to every channel of a block, with smooth changes of its coefficients.
///
/// One set of coefficients, one state per channel, and the [`Ramp`] that carries the coefficients
/// from one design to the next. The filter owns the ramp, so the caller must not smooth the same
/// coefficients a second time. [`retarget`] aims the coefficients at a new design; they reach it
/// in the `steps` the filter was built with and move the same way however the stream is cut into
/// blocks, because step `k` of `n` is read in closed form from the two ends.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
/// A channel whose state is not finite after a block (a NaN or an infinity in its input reached
/// the recursion) is reset after that block: the block that wrote it is passed on, so every frame
/// from the first bad one to the end of that block can be not finite, and the next block starts
/// from the zero state.
///
/// [`retarget`]: Self::retarget
///
/// # Examples
///
/// A first-order lowpass over one channel:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_section::{FirstOrder, Filter};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), rate).unwrap();
/// let mut filter = Filter::new(ChannelCount::MONO, lowpass, Samples::new(16));
///
/// let input = [1.0f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// filter.process(&mut block).unwrap();
/// // A step through a lowpass converges to its DC gain, 1.
/// assert!((output[63] - 1.0).abs() < 1e-3);
/// ```
///
/// # Numerical behaviour
///
/// A coefficient set that moves every few frames is not stable because each frozen set is: a
/// direct-form section ([`FirstOrder`](crate::FirstOrder), [`SecondOrder`](crate::SecondOrder))
/// can diverge under a fast retarget, so a modulated or high-`Q` filter runs
/// [`SvfCoefficients`](crate::SvfCoefficients).
///
/// An `f32` section ends in a subnormal limit cycle rather than at zero, and subnormal
/// arithmetic is slow on many CPUs. The filter relies on the caller's flush-to-zero (the
/// `flush_denormals` crate's `with_no_denormals`, in a real-time audio callback) to keep it fast.
/// A low cutoff at a high rate wants `f64` or an SVF, as the crate documentation says.
#[derive(Clone, Debug)]
pub struct Filter<S: Section> {
    width: ChannelCount,
    coefficients: Ramp<S>,
    states: Box<[S::State]>,
}

impl<S: Section> Filter<S> {
    /// Creates a filter for `width` channels with the coefficients of `initial` and a zero state:
    /// the filter has seen only zeros. A later [`retarget`](Self::retarget) takes `steps` frames
    /// to reach its design.
    ///
    /// # Real-time
    ///
    /// Allocates the states. Call it during setup, not from a real-time audio callback.
    #[must_use]
    pub fn new(width: ChannelCount, initial: S, steps: Samples) -> Self {
        Self {
            width,
            coefficients: Ramp::new(initial).steps(steps),
            states: vec![S::State::default(); width.count()].into_boxed_slice(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Moves the filter smoothly to the design `to`: the coefficients change in a straight line
    /// over the filter's `steps` frames, and the state is kept. A `to` that is already the target
    /// leaves the ramp as it is, so a design sent again every block does not stretch it, and a
    /// `to` whose coefficients are not finite is ignored. Allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(100.0), rate).unwrap();
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
    /// filter.retarget(high);
    /// assert_eq!(filter.target(), high);
    /// // A coefficient that is not a number leaves the target as it was.
    /// filter.retarget(FirstOrder { b0: f64::NAN, ..high });
    /// assert_eq!(filter.target(), high);
    /// ```
    pub fn retarget(&mut self, to: S) {
        self.coefficients.retarget(to);
    }

    /// Moves the coefficients to the target design at once, skipping the ramp. Call it after
    /// building a filter whose first design should apply from the first frame.
    pub fn jump_to_target(&mut self) {
        self.coefficients.jump_to_target();
    }

    /// Returns every channel to the zero state, as if the input had always been silent. The
    /// coefficients keep their target.
    pub fn reset(&mut self) {
        self.states.fill(S::State::default());
    }

    /// The design the coefficients are moving to.
    #[must_use]
    pub fn target(&self) -> S {
        self.coefficients.target()
    }

    /// The processing latency: none, a section answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the filter rings after its input stops, until it is
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) down, for the design it is aimed at.
    #[must_use]
    pub fn tail(&self) -> Tail {
        tail_at(&self.target())
    }

    /// Returns the tail [`tail`](Self::tail) would report if the filter were retargeted to
    /// `design`, without changing the filter: [`tail_at`] of it. It reads only its argument, never
    /// the filter's state or ramp, so a caller can learn the longest ring-out a range of designs
    /// can have before it switches the filter to any of them. Allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(50.0), rate).unwrap();
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, high, Samples::new(16));
    /// let asked = filter.tail_at(&low);
    /// filter.retarget(low);
    /// assert_eq!(filter.tail(), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, design: &S) -> Tail {
        tail_at(design)
    }
}

impl<S: Section> Filter<S>
where
    S::Sample: Float,
{
    /// Filters one block: channel `c` of the input goes through the section into channel `c` of the
    /// output. While a retarget is in progress the coefficients advance one step per frame, so the
    /// output does not depend on how the stream is cut into blocks. Allocates nothing.
    ///
    /// See the example on [`Filter`].
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the filter's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, S::Sample>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let ramp = self.coefficients.block(frames);
        let blended = ramp.blended().get();
        let target = ramp.target();
        for (c, state) in self.states.iter_mut().enumerate() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let (x_blended, x_rest) = x.split_at(blended);
            let (y_blended, y_rest) = y.split_at_mut(blended);
            for (i, (y, &x)) in y_blended.iter_mut().zip(x_blended).enumerate() {
                *y = ramp.at(i).tick(state, x);
            }
            for (y, &x) in y_rest.iter_mut().zip(x_rest) {
                *y = target.tick(state, x);
            }
            if !S::is_finite(state) {
                *state = S::State::default();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
