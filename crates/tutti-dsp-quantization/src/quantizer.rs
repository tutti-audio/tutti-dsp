use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Interleaved, InterleavedMut, Sample};

use crate::{DitherNoise, DitherShape, NoiseShaping};

/// Converts audio to an integer (or float) format, with optional dither and noise shaping.
///
/// This is what an export does when it writes a 16-bit or 24-bit file. Audio goes in as `f32` or
/// `f64`, and each value comes out in the format you ask [`process`](Self::process) for. It counts
/// the values that *clipped*: that were louder than the format can hold.
///
/// The samples are *interleaved*: frame by frame, and channel by channel within a frame.
///
/// # Examples
///
/// No dither, to see the conversion alone:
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
/// // 2.0 is past full scale: it is limited and counted.
/// assert_eq!(out, [16384, -16384, i16::MAX, 0]);
/// assert_eq!(clipped, 1);
/// ```
///
/// # Rounding
///
/// A *step* is the smallest change the target format can store
/// ([`Sample::STEP`]). Each value is converted by the rule of [`Sample`]: rounded half to even,
/// limited to the format's range, and NaN as silence. That format's step also scales the dither.
///
/// A float format has no step, so no dither or shaping is applied to it. The conversion alone runs.
///
/// # Dither
///
/// With a [`DitherShape`], one draw of [`DitherNoise`], scaled by the format's step, is added to
/// each value before rounding. The noise is continuous across blocks. Give quantizers of signals
/// that are mixed later different seeds.
///
/// All channels draw from one stream, so each channel gets noise of its own. Which draws a channel
/// gets depends on the width and on whether there is dither: a mono and a stereo quantizer with the
/// same seed give different noise.
///
/// # Noise shaping
///
/// [`with_noise_shaping`](Self::with_noise_shaping) feeds each rounding error back through a
/// [`NoiseShaping`] filter into the next values, which moves the noise to other frequencies.
///
/// The error fed back, measured against the signal with the dither included, is limited to two
/// steps. So clipping cannot make the loop run away, and a NaN or infinite input leaves nothing
/// behind. With dither of up to one step the error is at most 1.5 steps while in range, so the
/// limit only acts when a value clips. The filter forgets the overload after as many frames as it
/// has taps.
///
/// # Precision
///
/// The dither is added in `F`. For a target wider than 16 bits use `f64`: in `f32` the dither of a
/// 24-bit target sits on the `2^-24` grid near full scale, and a 32-bit target's step (`2^-31`) is
/// finer than `f32` can resolve.
///
/// A denormal in the error history can only come from one in the input, so flushing them is up to
/// you.
///
/// # Real-time use
///
/// [`new`](Self::new) and [`with_noise_shaping`](Self::with_noise_shaping) allocate, the latter one
/// history of [`order`](NoiseShaping::order) errors for each channel. So call them while setting
/// up. The other methods allocate nothing, and [`process`](Self::process) does a bounded amount of
/// work for each sample (one draw, and one multiply-add for each tap).
#[derive(Clone, Debug)]
pub struct Quantizer<F: Float> {
    width: ChannelCount,
    noise: DitherNoise<F>,
    dither: Option<DitherShape>,
    feedback: Option<ErrorFeedback<F>>,
}

impl<F: Float> Quantizer<F> {
    /// Creates a quantizer for `width` interleaved channels.
    ///
    /// `dither` is the shape of the noise added, or `None` for none. The same `seed` and width give
    /// the same noise.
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

    /// Returns the quantizer with noise shaping through `shaping`.
    ///
    /// The quantizer has no sample rate of its own, so design `shaping` for the rate of your audio.
    /// The quantizer keeps its own copy of the taps. This allocates.
    ///
    /// # Examples
    ///
    /// Exporting to 16 bits with noise shaped to the ear:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
    /// use tutti_dsp_quantization::{DitherShape, NoiseShaping, Quantizer};
    /// use tutti_units::SampleRate;
    ///
    /// let shaping = NoiseShaping::psychoacoustic(SampleRate::HZ_44100);
    /// let mut quantizer = Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 7)
    ///     .with_noise_shaping(&shaping);
    /// let input = [0.25f32; 64];
    /// let mut out = [0i16; 64];
    /// let clipped = quantizer
    ///     .process(
    ///         Interleaved::new(&input, ChannelCount::STEREO).unwrap(),
    ///         InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    ///     )
    ///     .unwrap();
    /// assert_eq!(clipped, 0);
    /// ```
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

    /// Forgets the past rounding errors.
    ///
    /// The noise keeps its position, as running silence would leave it.
    /// [`restart`](Self::restart) goes back to its start.
    pub fn reset(&mut self) {
        if let Some(feedback) = &mut self.feedback {
            feedback.reset();
        }
    }

    /// Returns the noise to its start. The past errors are kept: [`reset`](Self::reset) forgets
    /// them.
    ///
    /// # Examples
    ///
    /// The same silence, quantized twice from the start of the noise:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
    /// use tutti_dsp_quantization::{DitherShape, Quantizer};
    ///
    /// let mut quantizer = Quantizer::<f32>::new(ChannelCount::MONO, Some(DitherShape::Triangular), 5);
    /// let silence = [0.0f32; 16];
    /// let (mut first, mut again) = ([0i16; 16], [0i16; 16]);
    /// quantizer.process(Interleaved::mono(&silence), InterleavedMut::mono(&mut first)).unwrap();
    /// quantizer.restart();
    /// quantizer.process(Interleaved::mono(&silence), InterleavedMut::mono(&mut again)).unwrap();
    /// assert_eq!(first, again);
    /// ```
    pub fn restart(&mut self) {
        self.noise.restart();
    }

    /// Converts `input` into `output` and returns how many values clipped.
    ///
    /// # Errors
    ///
    /// Returns a [`BlockMismatch`] if a view is not the quantizer's width or the two differ in
    /// length. Nothing is processed then.
    ///
    /// See [`Quantizer`] for an example.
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

    /// Quantizes `x + noise + feedback` of channel `c` to the format `I` and records the error of
    /// the value against `x + feedback`, clamped to within two steps. A non-finite error is
    /// recorded as zero.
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
