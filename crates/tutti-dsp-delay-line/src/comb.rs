use alloc::boxed::Box;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::OnePole;
use tutti_units::{Bipolar, Db, Latency, Samples, Tail};

use crate::{CombFilter, CombForm};

/// A comb of one form and delay on every channel of a [`Block`], at one coefficient: a
/// [`CombFilter`] per channel, and the [`Ramp`] that carries the coefficient from one value to the
/// next (Julius O. Smith, *Physical Audio Signal Processing*, "Comb Filters").
///
/// The comb owns the ramp, so the caller never smooths a value the comb smooths. [`retarget`] sets
/// the target of the coefficient, clamped to the range of the comb's form ([`CombForm::clamp`]); it
/// reaches it in the `steps` the comb was built with and moves the same way however the stream is
/// cut into blocks, because step `k` of `n` is read in closed form from the two ends. A feedback
/// comb's [damping](Self::retarget_damping) is not ramped: it moves the loop's cutoff and keeps the
/// loop's state, so the output has no step to smooth.
///
/// A channel whose loop holds a NaN or an infinity after a block is reset after that block: the
/// block that wrote it is passed on, and the next one starts from silence. A feedforward comb has
/// no loop and passes the frame on until it leaves its `D` frames.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// [`retarget`]: Self::retarget
///
/// # Examples
///
/// A stereo feedback comb of 4 frames, whose coefficient moves from 0.5 to 0.25 over 8 frames:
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
    /// A silent comb of `form` on `width` channels, each `delay` frames, at `gain` clamped to
    /// the form's range. A new coefficient set by [`retarget`](Self::retarget) takes `steps` frames
    /// to arrive. Allocates, so call it when setting up and not from a real-time audio callback.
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

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.filters.len())
    }

    /// The delay in frames, as [`CombFilter::delay`] answers it.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        self.delay
    }

    /// Sets the target of the coefficient to `gain`, clamped to the form's range: it moves in a line
    /// from where it is over the comb's `steps`. The loops keep what they hold. A `gain` that is
    /// already the target leaves the ramp as it is.
    pub fn retarget(&mut self, gain: Bipolar) {
        self.gain.retarget(F::from_unit(self.form.clamp(gain)));
    }

    /// Takes the one-pole `damping` of every channel's loop, from the next frame on: see
    /// [`CombFilter::retarget_damping`]. A feedforward comb has no loop, so it changes nothing
    /// there.
    pub fn retarget_damping(&mut self, damping: OnePole<F>) {
        for filter in &mut self.filters {
            filter.retarget_damping(damping);
        }
    }

    /// Moves the coefficient's ramp on by `frames` frames, as processing that many does, without
    /// touching the loops, in constant time. For a comb that is [at rest](Self::is_at_rest) this is
    /// a run of `frames` frames of silent input, bit for bit: a caller that skips such a stretch
    /// calls it with the frames it skipped, and a ramp in flight is where the run leaves it. A comb
    /// that still rings is not moved on by this.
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
    /// let mut comb = Comb::<f32>::new(ChannelCount::MONO, CombForm::Feedback, delay, gain, Samples::new(8));
    /// comb.advance(Samples::new(100_000));
    /// assert!(comb.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.gain.advance(frames);
    }

    /// Moves the coefficient to its target immediately, skipping the transition. Call it after the
    /// first `retarget` so the comb starts at its settings and does not fade in.
    pub fn jump_to_target(&mut self) {
        self.gain.jump_to_target();
    }

    /// Silences every channel's loop. The coefficient and the damping keep their targets.
    pub fn reset(&mut self) {
        for filter in &mut self.filters {
            filter.reset();
        }
        self.fed = 0.0;
    }

    /// Whether every channel's comb [is at rest](CombFilter::is_at_rest): silent input gives exactly 0
    /// out for ever, whatever the coefficient's ramp does. The ramp's position is not state this reads: a
    /// ramp still moving moves only as frames are rendered.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.filters.iter().all(CombFilter::is_at_rest)
    }

    /// The processing latency: none, the echo is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the comb rings after its input stops, until it is `floor` down the peak of
    /// its input. A feedback comb's is taken at the largest of the coefficient the ramp is at, the
    /// one it is aimed at (the ramp is a straight line between them, so no later frame's gain is
    /// past them) and every one a frame has run since the loops were last at rest or reset, which
    /// is what they were fed round at. The result may be longer than the true ring-out but never
    /// shorter. See [`CombFilter::tail`].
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

    /// Runs channel `c` of the block's input through the comb into channel `c` of its output.
    ///
    /// The coefficient moves one step along its ramp for every frame, so the result does not depend
    /// on how the stream is split into blocks.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the comb's width. Nothing is
    /// processed then.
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
        for (c, filter) in self.filters.iter_mut().enumerate() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let (x_blended, x_rest) = x.split_at(blended);
            let (y_blended, y_rest) = y.split_at_mut(blended);
            for (i, (y, &x)) in y_blended.iter_mut().zip(x_blended).enumerate() {
                *y = filter.tick_with(ramp.value_at(i), x);
            }
            for (y, &x) in y_rest.iter_mut().zip(x_rest) {
                *y = filter.tick_with(target, x);
            }
            if !filter.is_finite() {
                filter.reset();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
