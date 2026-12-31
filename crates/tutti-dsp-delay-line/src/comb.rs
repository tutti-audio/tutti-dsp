use alloc::boxed::Box;
use core::array::from_fn;
use core::num::NonZeroUsize;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::OnePole;
use tutti_units::{Bipolar, Db, Latency, Samples, Tail};

use crate::{CombFilter, CombForm};

/// A comb filter on every channel of a block, with a gain that changes smoothly.
///
/// It is a [`CombFilter`] per channel, all with the same delay and gain. Use [`CombFilter`] itself
/// for one channel, for freezing or for a delay that moves. [`CombForm`] says what a comb does.
///
/// # Examples
///
/// A stereo feedback comb of 4 frames, whose gain glides from 0.5 to 0.25 over 8 frames:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::{Comb, CombForm};
/// use tutti_units::{Bipolar, Samples};
///
/// let mut comb = Comb::<f32>::new(
///     ChannelCount::STEREO,
///     CombForm::Feedback,
///     NonZeroUsize::new(4).unwrap(),
///     Bipolar::new(0.5).unwrap(),
///     Samples::new(8),
/// );
/// comb.retarget(Bipolar::new(0.25).unwrap());
///
/// // Planar blocks of 16 frames: the left channel, then the right.
/// let mut input = [0.0f32; 2 * 16];
/// input[0] = 1.0;
/// input[16] = 1.0;
/// let mut output = [0.0f32; 2 * 16];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// comb.process(&mut block).unwrap();
/// assert_eq!(output[4], 1.0);
/// ```
///
/// # Changing settings while playing
///
/// [`retarget`](Self::retarget) sets a new gain, reached in a straight line over the `steps` frames
/// given to [`new`](Self::new). The output does not depend on how you split the stream into blocks.
/// [`jump_to_target`](Self::jump_to_target) skips the glide.
///
/// A new [damping](Self::retarget_damping) applies at once. It keeps the filter's state, so there
/// is no jump to smooth.
///
/// # Bad input
///
/// A channel whose loop holds a NaN or an infinity is reset after that block: the block is passed
/// on, and the next starts from silence. A feedforward comb passes a bad value on until it is `D`
/// frames old.
///
/// # Real-time use
///
/// Only [`new`](Self::new) and cloning allocate.
#[derive(Clone, Debug)]
pub struct Comb<F> {
    form: CombForm,
    delay: NonZeroUsize,
    gain: Ramp<F>,
    /// The greatest coefficient a frame has run since the loops were last found silent.
    fed: f64,
    filters: Box<[CombFilter<F>]>,
}

impl<F: Float> Comb<F> {
    /// Creates a silent comb on `width` channels, each with a delay of `delay` frames.
    ///
    /// `gain` is limited by [`CombForm::clamp`]. A later [`retarget`](Self::retarget) takes `steps`
    /// frames to arrive. It allocates, so call it while setting up and not from a real-time audio
    /// callback.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        form: CombForm,
        delay: NonZeroUsize,
        gain: Bipolar,
        steps: Samples,
    ) -> Self {
        let filter = CombFilter::new(form, delay, gain);
        Self {
            form,
            delay: filter.delay(),
            gain: Ramp::new(F::from_unit(form.clamp(gain))).with_steps(steps),
            fed: 0.0,
            filters: (0..width.count()).map(|_| filter.clone()).collect(),
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.filters.len())
    }

    /// Returns the delay in frames, as [`CombFilter::delay`] does.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        self.delay
    }

    /// Glides to a new gain, limited by [`CombForm::clamp`], over the comb's `steps` frames.
    ///
    /// The echoes are kept. Setting the same target again does not restart the glide. See the
    /// [type's example](Comb#examples).
    pub fn retarget(&mut self, gain: Bipolar) {
        self.gain.retarget(F::from_unit(self.form.clamp(gain)));
    }

    /// Sets the low-pass in every channel's loop, from the next frame.
    ///
    /// A feedforward comb ignores it.
    ///
    /// See [`CombFilter::retarget_damping`](crate::CombFilter::retarget_damping) for an example.
    pub fn retarget_damping(&mut self, damping: OnePole<F>) {
        for filter in &mut self.filters {
            filter.retarget_damping(damping);
        }
    }

    /// Moves the gain's glide forward by `frames` frames without processing any audio.
    ///
    /// Use it when you skip silent input while the comb is [at rest](Self::is_at_rest). The gain
    /// ends up where processing that much silence would have left it, in constant time.
    ///
    /// Do not use it while echoes are still sounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Comb, CombForm};
    /// use tutti_units::{Bipolar, Samples};
    ///
    /// let delay = NonZeroUsize::new(4).unwrap();
    /// let gain = Bipolar::new(0.5).unwrap();
    /// let (mono, steps) = (ChannelCount::MONO, Samples::new(8));
    /// let mut comb = Comb::<f32>::new(mono, CombForm::Feedback, delay, gain, steps);
    /// comb.advance(Samples::new(100_000));
    /// assert!(comb.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.gain.advance(frames);
        if frames != Samples::ZERO {
            for filter in &mut self.filters {
                StatefulProcessor::advance(filter, frames);
            }
            self.fed = 0.0;
        }
    }

    /// Moves the gain to its target at once, with no glide.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so that the comb starts at its
    /// setting.
    pub fn jump_to_target(&mut self) {
        self.gain.jump_to_target();
    }

    /// Silences every channel. Settings stay, and the gain's glide ends at its target.
    pub fn reset(&mut self) {
        self.gain.jump_to_target();
        for filter in &mut self.filters {
            filter.reset();
        }
        self.fed = 0.0;
    }

    /// Returns `true` if every channel [is at rest](CombFilter::is_at_rest).
    ///
    /// Silent input then gives exactly silent output, even while the gain is still gliding. A glide
    /// moves only when frames are processed or [`advance`](Self::advance)d.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.filters.iter().all(CombFilter::is_at_rest)
    }

    /// Returns zero: the comb adds no processing latency. The delay is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the comb keeps sounding after its input stops, until it is `floor` below
    /// the input's peak.
    ///
    /// The answer may be longer than the real tail, never shorter. A feedforward comb returns its
    /// delay.
    ///
    /// A feedback comb uses the largest of the current gain, the target, and every gain used since
    /// it was last at rest or reset. With no channels it returns [`Tail::Unknown`]. See
    /// [`CombFilter::tail`].
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{Comb, CombForm};
    /// use tutti_units::{Bipolar, Db, Samples, Tail};
    ///
    /// let delay = NonZeroUsize::new(100).unwrap();
    /// let gain = Bipolar::new(0.5).unwrap();
    /// let (mono, steps) = (ChannelCount::MONO, Samples::new(8));
    /// let comb = Comb::<f32>::new(mono, CombForm::Feedback, delay, gain, steps);
    /// assert_eq!(comb.tail(Db::new(-60.0)), Tail::Finite(Samples::new(12 * 102)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        match self.form {
            CombForm::Feedforward => Tail::Finite(Samples::new(self.delay.get())),
            CombForm::Feedback => {
                // A feedback comb's coefficient is from 0 up, so the larger is the longer ring.
                let gain = f64::max(self.gain.now().into(), self.gain.target().into());
                // At rest, nothing is left of a higher coefficient.
                let gain = if self.is_at_rest() {
                    gain
                } else {
                    gain.max(self.fed)
                };
                self.filters
                    .first()
                    .map_or(Tail::Unknown, |f| f.tail_at_gain(gain, floor))
            }
        }
    }

    /// Processes one block: each input channel through its comb into the same output channel.
    ///
    /// The gain moves one step along its glide every frame.
    ///
    /// # Errors
    ///
    /// Returns a [`BlockMismatch`] if the block's input or output does not have the comb's number
    /// of channels. Nothing is processed then.
    ///
    /// See [`Comb`](Self#examples) for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        if self.is_at_rest() {
            self.fed = 0.0;
        }
        let from: f64 = self.gain.now().into();
        let ramp = self.gain.block(frames);
        if frames != Samples::ZERO {
            // The ramp is a straight line, so no frame's coefficient is past both ends.
            self.fed = self.fed.max(from).max(self.gain.now().into());
        }
        let blended = ramp.blended().get();
        let target = ramp.target();
        let gain = |i| {
            if i < blended {
                ramp.value_at(i)
            } else {
                target
            }
        };
        let (fours, rest) = self.filters.as_chunks_mut::<4>();
        let first = 4 * fours.len();
        for (i, four) in fours.iter_mut().enumerate() {
            side_by_side(four, 4 * i, &input, &mut output, gain);
        }
        let (pairs, last) = rest.as_chunks_mut::<2>();
        for pair in &mut *pairs {
            side_by_side(pair, first, &input, &mut output, gain);
        }
        if let [filter] = last {
            let filter = core::array::from_mut(filter);
            side_by_side(filter, width.count() - 1, &input, &mut output, gain);
        }
        Ok(())
    }
}

/// One block of the `N` channels from `first` on through their filters, `filters`, at the gain
/// `gain` of each frame: each frame goes through all of them before the next, so the compiler
/// overlaps their recursions. A filter left not finite is reset after the block.
#[inline]
fn side_by_side<F: Float, const N: usize>(
    filters: &mut [CombFilter<F>; N],
    first: usize,
    input: &Planes<'_, F>,
    output: &mut PlanesMut<'_, F>,
    gain: impl Fn(usize) -> F,
) {
    let x: [&[F]; N] = from_fn(|l| input.plane(first + l));
    let mut planes = output.slice_channels_mut(first..first + N);
    let mut planes = planes.iter_mut();
    let mut y: [&mut [F]; N] = from_fn(|_| planes.next().unwrap_or_default());
    for i in 0..x[0].len() {
        let gain = gain(i);
        for ((filter, x), y) in filters.iter_mut().zip(x).zip(&mut y) {
            y[i] = filter.tick_with(gain, x[i]);
        }
    }
    for filter in filters {
        if !filter.is_finite() {
            filter.reset();
        }
    }
}

impl<F: Float> StatefulProcessor for Comb<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.gain.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
