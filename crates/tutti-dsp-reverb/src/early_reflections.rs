use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, MAX_CHANNELS};
use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_units::{Db, Latency, ReadPosition, SampleSpan, Samples, Tail};

use crate::Tap;
use crate::chunk::{CHUNK, mix_down};

/// The longest delay an echo may have: 1,920,000 frames (10 s at 192 kHz).
pub const MAX_TAP_DELAY: Samples = Samples::new(1_920_000);

/// Why a list of echoes cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum EarlyReflectionsError {
    /// An echo's level is NaN or infinite.
    #[error("tap {index} has a gain that is not finite")]
    Gain {
        /// The echo's place in the list.
        index: usize,
    },
    /// An echo goes to a channel past the last one there can be.
    #[error("tap {index} feeds channel {channel}, past the {MAX_CHANNELS} channels a stage has")]
    Channel {
        /// The echo's place in the list.
        index: usize,
        /// The channel it names.
        channel: usize,
    },
    /// An echo is later than [`MAX_TAP_DELAY`].
    #[error("tap {index} is {delay} frames late, past the longest delay ({longest})")]
    Delay {
        /// The echo's place in the list.
        index: usize,
        /// The echo's delay.
        delay: SampleSpan,
        /// The longest delay allowed.
        longest: Samples,
    },
}

/// One tap, lowered to the float.
#[derive(Clone, Copy, Debug)]
struct Reflection<F> {
    delay: ReadPosition,
    gain: F,
    channel: usize,
}

// It is a tapped delay line (Julius O. Smith, *Physical Audio Signal Processing*,
// "Tapped Delay Line" and "Early Reflections").
//
// Each tap is `g z^-d` on an output channel: `y_c[n] = sum over the taps t of channel c of g_t x[n -
// d_t]`, where `x` is the mean of the input's channels. There is no feedback and no direct term unless a tap sits at delay zero, so the
// response is finite, `d_max` frames long. A whole delay reads one frame of the line; a fractional one
// is the linear blend of the two frames around it, so an impulse puts `g (1 - f)` at `floor(d)` and
// `g f` one frame later, `f` the fraction of the delay (PASP, "Delay-Line Interpolation").
//
// The stage has one output channel more than the highest a [`Tap`] feeds. Early reflections are the
// first sound of a room: [`ShoeboxRoom`](crate::ShoeboxRoom) makes the taps of a rectangular one. A
// NaN or an infinity in the input affects the output only for `d_max` frames, since there is no
// feedback.
/// A set of echoes: delayed, scaled copies of the input, each sent to an output channel.
///
/// These are the first distinct reflections of a room, before the wash of a reverb. Make the list
/// by hand, or from a room with [`ShoeboxRoom`](crate::ShoeboxRoom). A single echo at full level is
/// also a *pre-delay*, the gap before a reverb.
///
/// The output holds only the echoes, unless one sits at delay zero.
///
/// # Examples
///
/// A click comes back after 3 frames, and inverted after 5:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
/// use tutti_dsp_reverb::{EarlyReflections, Tap};
/// use tutti_units::{Gain, SampleSpan};
///
/// let tap = |delay, gain| Tap {
///     delay: SampleSpan::new(delay).unwrap(),
///     gain: Gain::new(gain),
///     channel: ChannelIndex::new(0).unwrap(),
/// };
/// let mut echoes = EarlyReflections::<f32>::new(&[tap(3.0, 0.5), tap(5.0, -0.25)]).unwrap();
/// let mut input = [0.0f32; 8];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 8];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// echoes.process(&mut block).unwrap();
/// assert_eq!((output[3], output[5]), (0.5, -0.25));
/// ```
///
/// # Details
///
/// The input's channels are averaged. The output has one channel more than the highest an echo goes
/// to. A delay between two frames is read as a mix of the two.
///
/// It has no feedback, so a NaN or an infinity leaves after the longest delay. Only
/// [`new`](Self::new) allocates.
///
/// # Background
///
/// *PASP*, "Tapped Delay Line" and "Early Reflections".
#[derive(Clone, Debug)]
pub struct EarlyReflections<F> {
    line: DelayLine<F>,
    taps: Box<[Reflection<F>]>,
    channels: ChannelCount,
    tail: Samples,
}

impl<F: Float> EarlyReflections<F> {
    /// Creates the echoes in `taps`. Allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// [`EarlyReflectionsError`] for the first echo whose level is not finite, whose channel is
    /// past [`MAX_CHANNELS`] or whose delay is past [`MAX_TAP_DELAY`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelIndex;
    /// use tutti_dsp_reverb::{EarlyReflections, EarlyReflectionsError, Tap};
    /// use tutti_units::{Gain, SampleSpan};
    ///
    /// let broken = Tap {
    ///     delay: SampleSpan::new(10.0).unwrap(),
    ///     gain: Gain::new(f64::NAN),
    ///     channel: ChannelIndex::new(0).unwrap(),
    /// };
    /// let refused = EarlyReflections::<f32>::new(&[broken]).unwrap_err();
    /// assert_eq!(refused, EarlyReflectionsError::Gain { index: 0 });
    /// ```
    pub fn new(taps: &[Tap]) -> Result<Self, EarlyReflectionsError> {
        let mut list = alloc::vec::Vec::with_capacity(taps.len());
        let (mut channels, mut last) = (1, Samples::ZERO);
        for (index, tap) in taps.iter().enumerate() {
            if !tap.gain.get().is_finite() {
                return Err(EarlyReflectionsError::Gain { index });
            }
            let channel = tap.channel.get();
            if channel >= MAX_CHANNELS {
                return Err(EarlyReflectionsError::Channel { index, channel });
            }
            let ceiling = tap.delay.to_samples_ceil();
            if ceiling > MAX_TAP_DELAY {
                return Err(EarlyReflectionsError::Delay {
                    index,
                    delay: tap.delay,
                    longest: MAX_TAP_DELAY,
                });
            }
            list.push(Reflection {
                delay: ReadPosition::from_span(tap.delay),
                gain: F::from_design(tap.gain.get()),
                channel,
            });
            channels = channels.max(channel + 1);
            last = last.max(ceiling);
        }
        Ok(Self {
            // A fractional read reaches one frame past the whole part of the longest delay.
            line: DelayLine::new(last + Samples::new(1)),
            taps: list.into_boxed_slice(),
            channels: ChannelCount::clamped(channels),
            tail: last,
        })
    }

    /// Returns the number of output channels: one more than the highest an echo goes to.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.channels
    }

    /// Returns zero: the echoes are the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long it rings after its input stops: just past the last echo.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        match self.taps.last() {
            None => Tail::None,
            Some(_) => Tail::Finite(self.tail + Samples::new(1)),
        }
    }

    /// Silences the echoes.
    pub fn reset(&mut self) {
        self.line.reset();
    }

    /// Processes a block: each output channel is the sum of the echoes sent to it.
    ///
    /// The input's channels are averaged, and a channel with no echo is silent.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the block's output is not [`width`](Self::width) wide.
    /// Nothing is processed then.
    ///
    /// See [`EarlyReflections`](Self#examples) for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(self.channels)?;
        let frames = block.frames().get();
        let scale = F::from_design(1.0 / block.input().channels().count().max(1) as f64);
        for start in (0..frames).step_by(CHUNK) {
            let mut part = block.slice_mut(start..(start + CHUNK).min(frames));
            let (input, mut output) = part.split();
            let run = input.frames().get();
            let mut mean = [F::ZERO; CHUNK];
            mix_down(&input, scale, &mut mean[..run]);
            for (i, &x) in mean[..run].iter().enumerate() {
                self.line.push(x);
                let mut sum = [F::ZERO; MAX_CHANNELS];
                for t in &self.taps {
                    sum[t.channel] += t.gain * self.line.read(t.delay, InterpolationMode::Linear);
                }
                for (c, &s) in sum.iter().enumerate().take(self.channels.count()) {
                    output.plane_mut(c)[i] = s;
                }
            }
        }
        Ok(())
    }
}

impl<F: Float> StatefulProcessor for EarlyReflections<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
    }

    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.line.forget();
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
