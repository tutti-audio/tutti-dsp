use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Interleaved, InterleavedMut, Sample};

use crate::{DitherNoise, DitherShape, NoiseShaping};

/// Converts floating-point samples `F` to an integer (or float) sample format `I`, with optional
/// dither and noise shaping, and counts the samples that had to be clipped.
///
/// A step is the size of the least significant bit of the target format, [`Sample::STEP`]. Each
/// value gets dither noise one step wide and is converted by the rule of [`Sample`]: rounded half
/// to even, clipped to the format's range, and NaN as silence. The samples are interleaved, one
/// frame after another (frame by frame, channel by channel). A float `I` has no step, so no noise
/// is added to it and the conversion alone runs.
///
/// The target format `I` of [`process`](Self::process) is the one grid: its step scales the noise
/// and its conversion rounds, so the two cannot disagree.
///
/// # Dither
///
/// The noise is a [`DitherNoise`], one draw per sample in the order the samples arrive, so the
/// stream is continuous across blocks and across channels. With `None` for the shape no noise is
/// added. Seed the quantizers of signals that are summed later with different seeds, so they do not
/// share a noise sequence.
///
/// The channels draw from the one stream, so each channel's noise is its own (the errors of the
/// left and the right are uncorrelated), and which words a channel gets depends on the width and on
/// whether there is dither: a mono and a stereo quantizer of the same seed give different noise.
///
/// # Noise shaping
///
/// [`with_noise_shaping`](Self::with_noise_shaping) runs the quantizer as error feedback through a
/// [`NoiseShaping`]. The error of each value, against the signal with the dither included, is
/// clamped to within two steps before it is fed through the filter into the next values, so a clip
/// cannot make the loop run away, and a NaN or an infinity in the input leaves nothing in the
/// history. With dither of up to one step the error is at most 1.5 steps while the quantizer is in
/// range, so the bound only acts when a value clips; the filter then forgets the overload after as
/// many frames as it has taps.
///
/// # Precision
///
/// The dither is added in `F`. For a target wider than 16 bits use `F = f64`: in `f32` the dither
/// of an `I24` target sits on the `2^-24` grid near full scale, and the step of an `i32` target
/// (`2^-31`) is finer than `f32` resolves.
///
/// The error feedback is a finite filter of the last errors, each within two steps. A denormal in
/// that history can come only from a denormal in the input, so flushing denormals is the caller's.
///
/// # Real-time
///
/// Everything is allocated in [`new`](Self::new) and
/// [`with_noise_shaping`](Self::with_noise_shaping), which allocates one history of
/// [`order`](NoiseShaping::order) errors per channel: call them on the control side. The other
/// methods allocate nothing, and [`process`](Self::process) does a bounded amount of work for each
/// sample (one draw, and one multiply-add for each tap of the filter).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
/// use tutti_dsp_quantization::Quantizer;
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
/// assert_eq!(clipped, 1);
/// ```
#[derive(Clone, Debug)]
pub struct Quantizer<F: Float> {
    width: ChannelCount,
    noise: DitherNoise<F>,
    dither: Option<DitherShape>,
    feedback: Option<ErrorFeedback<F>>,
}

impl<F: Float> Quantizer<F> {
    /// Creates a quantizer for `width` interleaved channels. `dither` is the shape of the dither
    /// added, or `None` for none, and `seed` seeds the noise: the same seed and width give the
    /// same noise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_quantization::{DitherShape, Quantizer};
    ///
    /// let plain = Quantizer::<f32>::new(ChannelCount::MONO, None, 0);
    /// let dithered = Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 7);
    /// assert_eq!(plain.width(), ChannelCount::MONO);
    /// assert_eq!(dithered.width(), ChannelCount::STEREO);
    /// ```
    #[must_use]
    pub fn new(width: ChannelCount, dither: Option<DitherShape>, seed: u64) -> Self {
        Self {
            width,
            noise: DitherNoise::new(seed),
            dither,
            feedback: None,
        }
    }

    /// Returns the quantizer with error feedback through `shaping`. The quantizer has no rate of
    /// its own, so the caller designs `shaping` for the rate of the blocks it quantizes. The
    /// quantizer keeps its own copy of the taps.
    ///
    /// # Real-time
    ///
    /// Allocates the state, one history of [`order`](NoiseShaping::order) errors per channel.
    #[must_use]
    pub fn with_noise_shaping(mut self, shaping: &NoiseShaping) -> Self {
        self.feedback = Some(ErrorFeedback::new(shaping, self.width.count()));
        self
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Empties the error history. The signal state alone is cleared: the noise stream keeps its
    /// position, as running silence would leave it ([`restart`](Self::restart) goes back to its
    /// start).
    pub fn reset(&mut self) {
        if let Some(feedback) = &mut self.feedback {
            feedback.reset();
        }
    }

    /// Returns the noise stream to its start, with no draw carried over. The error history is kept:
    /// [`reset`](Self::reset) empties it.
    pub fn restart(&mut self) {
        self.noise.restart();
    }

    /// Quantizes `input` into `output`, a view of the target format `I`, and returns the number of
    /// values that clipped.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when a view is not the quantizer's width or the two differ in frames.
    /// Nothing is processed then.
    pub fn process<I: Sample>(
        &mut self,
        input: Interleaved<'_, F>,
        mut output: InterleavedMut<'_, I>,
    ) -> Result<u64, BlockMismatch> {
        BlockMismatch::check_interleaved(&input, &output, self.width)?;
        let mut clipped = 0;
        let Some(step) = I::STEP else {
            // A float format has no step: no noise and no shaping, the conversion alone.
            for (y, &x) in output.samples_mut().iter_mut().zip(input.samples()) {
                let (value, clip) = x.convert_to_clipped::<I>();
                *y = value;
                clipped += u64::from(clip);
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
                clipped += u64::from(clip);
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
    /// value against `x + feedback`, clamped to within two steps. A non-finite error is recorded as zero.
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
