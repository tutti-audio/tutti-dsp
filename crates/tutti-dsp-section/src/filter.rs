//! [`Filter`], a section applied to a block, channel by channel.

use alloc::boxed::Box;
use alloc::vec;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_units::{Latency, Samples, Tail};

use crate::{Section, tail_at};

/// A [`Section`] applied to every channel of a block: one set of coefficients, one state per
/// channel, and the [`Ramp`] that carries the coefficients from one design to the next.
///
/// The filter owns the ramp (Julius O. Smith, *Introduction to Digital Filters*, "Linear
/// Time-Varying Filters"), so a node never smooths a value the filter smooths. [`retarget`]
/// aims the coefficients at a new design; they reach it in the `steps` the filter was built with
/// and move the same way however the stream is cut into blocks, because step `k` of `n` is read
/// in closed form from the two ends.
///
/// A coefficient set that moves every few frames is not stable because each frozen set is: a
/// direct-form section ([`FirstOrder`](crate::FirstOrder), [`SecondOrder`](crate::SecondOrder))
/// can diverge under a fast retarget, so a modulated or high-`Q` filter runs
/// [`SvfCoefficients`](crate::SvfCoefficients).
///
/// An `f32` section settles in a subnormal limit cycle rather than at zero; the caller's
/// flush-to-zero (`flush_denormals::with_no_denormals`) keeps it fast. A low cutoff at a high
/// rate wants `f64` or an SVF, as the crate documentation says.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
/// A channel whose state is not finite after a block (a NaN or an infinity in its input reached
/// the recursion) is reset after that block: the block that wrote it is passed on, and the next
/// one starts from silence.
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
/// // A step through a lowpass settles at its DC gain, 1.
/// assert!((output[63] - 1.0).abs() < 1e-3);
/// ```
#[derive(Clone, Debug)]
pub struct Filter<S: Section> {
    width: ChannelCount,
    coefficients: Ramp<S>,
    states: Box<[S::State]>,
}

impl<S: Section> Filter<S>
where
    S::Sample: Float,
{
    /// A silent filter of `width` channels at the design `initial`. A new design reached by
    /// [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates: build it on the
    /// control side.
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

    /// Aims the coefficients at `to`: they move in a line from where they are over the filter's
    /// `steps`. The state is kept. A `to` that is already the target leaves the ramp as it is, so
    /// a design sent again every block does not stretch it. No allocation.
    pub fn retarget(&mut self, to: S) {
        if to != self.coefficients.target() {
            self.coefficients.retarget(to);
        }
    }

    /// Rests the coefficients on their target now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.coefficients.jump_to_target();
    }

    /// Silences the recursion of every channel. The coefficients keep their target.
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

    /// How long the filter would ring at the `design` it has not been aimed at: [`tail_at`] of
    /// it, the same figure [`tail`](Self::tail) gives once the filter takes that design. It reads
    /// only its argument, never the filter's state or ramp, so a node can ask for its
    /// `Shape::tail` ceiling before [`retarget`](Self::retarget). No allocation.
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

    /// Runs channel `c` of the block's input through the section into channel `c` of its output,
    /// frame `i` at the coefficients of step `taken + 1 + i` of the ramp. No allocation.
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
