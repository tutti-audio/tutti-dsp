//! [`Quantizer`]: floats into an integer sample format, with dither and noise shaping.

use alloc::boxed::Box;
use alloc::vec;

use thiserror::Error;
use tutti_buffers::{ChannelCount, Float, Interleaved, InterleavedMut, Sample};
use tutti_units::{ClippedSamples, Samples};

use crate::{DitherNoise, DitherShape, NoiseShaping};

/// A view that is not the shape a [`Quantizer`] takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum QuantizerMismatch {
    /// The input is not the quantizer's width.
    #[error("the input has {} channels; the quantizer takes {}", found.count(), expected.count())]
    Input {
        /// The quantizer's width.
        expected: ChannelCount,
        /// The input's width.
        found: ChannelCount,
    },
    /// The output is not the quantizer's width.
    #[error("the output has {} channels; the quantizer writes {}", found.count(), expected.count())]
    Output {
        /// The quantizer's width.
        expected: ChannelCount,
        /// The output's width.
        found: ChannelCount,
    },
    /// The input and the output have different frame counts.
    #[error("the input has {} frames; the output has {}", input.get(), output.get())]
    Frames {
        /// The input's frames.
        input: Samples,
        /// The output's frames.
        output: Samples,
    },
}

/// Floats `F` quantized to an integer sample format, as an export or a recording does: each value is
/// given dither noise one step of the target format wide ([`Sample::STEP`]) and converted to that
/// format by the rule in [`Sample`] (rounded half to even, clipped to the format's range, NaN as
/// silence), and the values the conversion clipped are counted (Zölzer, *Digital Audio Signal
/// Processing*, "Quantization").
///
/// The target format `I` of [`process`](Self::process) is the one grid: its step scales the noise
/// and its conversion rounds, so the two cannot disagree. A float `I` has no step, so no noise is
/// added to it and the conversion alone runs.
///
/// The noise is a [`DitherNoise`], one draw per sample in the order the samples arrive (frame by
/// frame, channel by channel), so the stream is continuous across blocks and across channels. With
/// `None` for the shape no noise is added. Seed the quantizers of signals that are summed later
/// with different seeds, so they do not share a noise sequence.
///
/// The channels draw from the one stream, so each channel's noise is its own (the errors of the left
/// and the right are uncorrelated), and which words a channel gets depends on the width and on
/// whether there is dither: a mono and a stereo quantizer of the same seed give different noise.
///
/// The dither is added in `F`. For a target wider than 16 bits use `F = f64`: in `f32` the dither
/// of an `I24` target sits on the `2^-24` grid near full scale and the step of an `i32` target
/// (`2^-31`) is finer than the float resolves.
///
/// [`with_noise_shaping`](Self::with_noise_shaping) runs the quantizer as error feedback through a
/// [`NoiseShaping`]: the error of each value (against the signal, dither included) is held within
/// two steps and fed through the filter into the next values, so a clip cannot make the loop run
/// away, and a NaN or an infinity in the input leaves nothing in the history. With dither of up to
/// one step the error is at most 1.5 steps while the quantizer is in range, so the bound only acts
/// when a value clips; the filter then forgets the overload after as many frames as it has taps.
///
/// Everything is allocated in [`new`](Self::new) and
/// [`with_noise_shaping`](Self::with_noise_shaping); [`process`](Self::process) allocates nothing.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
/// use tutti_dsp_quantization::{DitherShape, Quantizer};
///
/// let mut quantizer = Quantizer::<f32>::new(ChannelCount::STEREO, None, 0);
/// let input = [0.5f32, -0.5, 2.0, 0.0];
/// let mut out = [0i16; 4];
/// let clipped = quantizer
///     .process(
///         Interleaved::new(&input, ChannelCount::STEREO).unwrap(),
///         InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
///     )
///     .unwrap();
/// assert_eq!(out, [16384, -16384, i16::MAX, 0]);
/// assert_eq!(clipped.get(), 1);
/// ```
#[derive(Clone, Debug)]
pub struct Quantizer<F: Float> {
    width: ChannelCount,
    noise: DitherNoise<F>,
    dither: Option<DitherShape>,
    feedback: Option<ErrorFeedback<F>>,
}

impl<F: Float> Quantizer<F> {
    /// A quantizer of `width` channels adding `dither` (none for `None`) from the stream of `seed`.
    #[must_use]
    pub fn new(width: ChannelCount, dither: Option<DitherShape>, seed: u64) -> Self {
        Self {
            width,
            noise: DitherNoise::new(seed),
            dither,
            feedback: None,
        }
    }

    /// Runs the quantizer as error feedback through `shaping`. The quantizer has no rate of its own,
    /// so the caller designs `shaping` for the rate of the blocks it quantizes. Allocates its state,
    /// one history of [`order`](NoiseShaping::order) errors per channel.
    #[must_use]
    pub fn with_noise_shaping(mut self, shaping: &NoiseShaping) -> Self {
        self.feedback = Some(ErrorFeedback::new(shaping, self.width.count()));
        self
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Back to the start of the noise stream, with the error history empty. No allocation.
    pub fn reset(&mut self) {
        self.noise.reset();
        if let Some(feedback) = &mut self.feedback {
            feedback.reset();
        }
    }

    /// Quantizes `input` into `output`, a view of the target format `I`, and returns the values that
    /// clipped. No allocation.
    ///
    /// # Errors
    ///
    /// [`QuantizerMismatch`] when a view is not the quantizer's width or the two differ in frames.
    /// Nothing is processed then.
    pub fn process<I: Sample>(
        &mut self,
        input: Interleaved<'_, F>,
        mut output: InterleavedMut<'_, I>,
    ) -> Result<ClippedSamples, QuantizerMismatch> {
        if input.channels() != self.width {
            return Err(QuantizerMismatch::Input {
                expected: self.width,
                found: input.channels(),
            });
        }
        if output.channels() != self.width {
            return Err(QuantizerMismatch::Output {
                expected: self.width,
                found: output.channels(),
            });
        }
        if input.frames() != output.frames() {
            return Err(QuantizerMismatch::Frames {
                input: input.frames(),
                output: output.frames(),
            });
        }
        let mut clipped = ClippedSamples::ZERO;
        let Some(step) = I::STEP else {
            // A float format has no step: no noise and no shaping, the conversion alone.
            for (y, &x) in output.samples_mut().iter_mut().zip(input.samples()) {
                let (value, clip) = x.convert_to_clipped::<I>();
                *y = value;
                clipped += ClippedSamples::new(u64::from(clip));
            }
            return Ok(clipped);
        };
        let step = F::from_design(step);
        for (x, y) in input.iter().zip(output.iter_mut()) {
            for (c, (&x, y)) in x.iter().zip(y).enumerate() {
                let noise = self
                    .dither
                    .map_or(F::ZERO, |shape| self.noise.tick(shape) * step);
                let (value, clip) = match &mut self.feedback {
                    Some(feedback) => feedback.quantize(c, x, noise, step),
                    None => (x + noise).convert_to_clipped::<I>(),
                };
                *y = value;
                clipped += ClippedSamples::new(u64::from(clip));
            }
            if let Some(feedback) = &mut self.feedback {
                feedback.advance();
            }
        }
        Ok(clipped)
    }
}

/// The error history of every channel and the filter that feeds it back.
#[derive(Clone, Debug)]
struct ErrorFeedback<F> {
    /// `c_n..=c_1`: oldest error first, to match a window of the history.
    taps: Box<[F]>,
    /// Per channel, `2 * order` errors: each is written at `head` and at `head + order`, so
    /// `[head, head + order)` holds the last `order` errors, oldest first, as one slice.
    history: Box<[F]>,
    head: usize,
}

impl<F: Float> ErrorFeedback<F> {
    fn new(shaping: &NoiseShaping, channels: usize) -> Self {
        let taps: Box<[F]> = shaping
            .taps()
            .iter()
            .rev()
            .map(|&c| F::from_design(c))
            .collect();
        Self {
            history: vec![F::ZERO; 2 * taps.len() * channels].into(),
            taps,
            head: 0,
        }
    }

    fn reset(&mut self) {
        self.history.fill(F::ZERO);
        self.head = 0;
    }

    /// Quantizes `x + noise + feedback` of channel `c` to the format `I` and records the error of the
    /// value against `x + feedback`, held within two steps. A non-finite error is recorded as zero.
    #[inline]
    fn quantize<I: Sample>(&mut self, c: usize, x: F, noise: F, step: F) -> (I, bool) {
        let order = self.taps.len();
        let history = &mut self.history[c * 2 * order..(c + 1) * 2 * order];
        let window = &history[self.head..self.head + order];
        let feedback = self
            .taps
            .iter()
            .zip(window)
            .fold(F::ZERO, |acc, (&tap, &e)| acc + tap * e);
        let (value, clip) = (x + noise + feedback).convert_to_clipped::<I>();
        let error = value.convert_to::<F>() - (x + feedback);
        let bound = step * F::lit(2.0);
        let error = if error.is_finite() {
            error.clamp(-bound, bound)
        } else {
            F::ZERO
        };
        history[self.head] = error;
        history[self.head + order] = error;
        (value, clip)
    }

    /// Moves on to the next frame.
    #[inline]
    fn advance(&mut self) {
        self.head = (self.head + 1) % self.taps.len();
    }
}

#[cfg(test)]
mod tests;
