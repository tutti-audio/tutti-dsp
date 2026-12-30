use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_lti::{Lti, TAIL_FLOOR};
use tutti_units::{Db, Latency, Samples, Tail};

use crate::direct::{Line, convolve};

/// The frames filtered at a time: a longer block runs as pieces of this.
const PIECE: usize = 256;

/// Runs a short FIR filter on a block of audio.
///
/// It multiplies and adds the taps for every output sample, on each channel. Use it for filters of
/// up to a few hundred taps; for long responses use `Convolver` (feature `fft`).
///
/// It adds no delay beyond the filter's own [`latency`](Self::latency).
///
/// # Examples
///
/// A click in gives the taps out:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{FirDesign, FirFilter, FirResponse};
/// use tutti_units::{Hz, SampleRate};
///
/// let low_pass = FirResponse::LowPass { cutoff: Hz::new(4_000.0) };
/// let fir = FirDesign::new(low_pass, Hz::new(1_000.0)).design(SampleRate::HZ_48000).unwrap();
/// let mut filter = FirFilter::<f32>::new(ChannelCount::MONO, &fir);
///
/// let mut input = vec![0.0f32; fir.taps().len()];
/// input[0] = 1.0;
/// let mut output = vec![0.0f32; input.len()];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// filter.process(&mut block).unwrap();
/// assert!((f64::from(output[3]) - fir.taps()[3]).abs() < 1e-7);
/// ```
///
/// # Blocks and bad input
///
/// The output is bit for bit the same however you cut the stream into blocks.
///
/// A NaN or an infinity in the input does not stick. After `len` frames of good input the output is
/// finite again.
///
/// # Memory and real-time use
///
/// [`new`](Self::new) allocates the taps and each channel's history. Nothing allocates after that.
///
/// See Julius O. Smith, *Introduction to Digital Filters*, "Finite Impulse Response Filters":
/// `y[n] = Σₖ h[k] x[n - k]`.
#[derive(Clone, Debug)]
pub struct FirFilter<F: Float> {
    width: ChannelCount,
    taps: Box<[F]>,
    latency: Latency,
    tail: Tail,
    /// Every channel's input, with the `taps.len() - 1` frames before the newest block.
    lines: Box<[Line<F>]>,
}

impl<F: Float> FirFilter<F> {
    /// Creates a silent filter of `width` channels with the taps of `fir`.
    ///
    /// `fir` is a [`Fir`](crate::Fir) or, with the `fft` feature, a `MinimumPhaseFir`. Its taps are
    /// narrowed to `F` here. No taps at all gives silence.
    ///
    /// This allocates. See [`FirFilter`] for an example.
    #[must_use]
    pub fn new<T: Lti + AsRef<[f64]>>(width: ChannelCount, fir: &T) -> Self {
        let taps: Box<[F]> = fir.as_ref().iter().map(|&h| F::from_design(h)).collect();
        let lines = (0..width.count())
            .map(|_| Line::new(taps.len().saturating_sub(1), PIECE))
            .collect();
        Self {
            width,
            taps,
            latency: fir.latency(),
            tail: fir.tail(TAIL_FLOOR),
            lines,
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Silences the history of every channel; the taps stay.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.clear();
        }
    }

    /// Returns the latency of the filter it runs.
    ///
    /// For a [`Fir`](crate::Fir) that is the frames from the input to the centre tap.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.latency
    }

    /// Returns the tail of the filter it runs: how long it sounds after the input stops.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        self.tail
    }

    /// Filters each channel of the block's input into the same channel of its output.
    ///
    /// It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output does not have the filter's number
    /// of channels. Nothing is processed then.
    ///
    /// See [`FirFilter`] for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let (input, mut output) = block.split();
        for (c, line) in self.lines.iter_mut().enumerate() {
            let pieces = input.plane(c).chunks(PIECE);
            for (x, y) in pieces.zip(output.plane_mut(c).chunks_mut(PIECE)) {
                convolve(&self.taps, line.push(x), y, |frame, sum| *frame = sum);
            }
        }
        Ok(())
    }
}

impl<F: Float> StatefulProcessor for FirFilter<F> {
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
        self.lines.iter().all(Line::is_at_rest)
    }

    fn advance(&mut self, _frames: Samples) {}

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
