//! [`FirFilter`]: a [`Fir`](crate::Fir) run over the channels of a block in direct form.

use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_lti::{Lti, TAIL_FLOOR};
use tutti_units::{Latency, Tail};

/// The direct-form runner of a [`Fir`](crate::Fir) or a `MinimumPhaseFir`: every channel of a block through the same taps,
/// `y[n] = sum_k h[k] x[n - k]` (Julius O. Smith, *Introduction to Digital Filters*, "Finite Impulse
/// Response Filters"), one multiply-add per tap and frame.
///
/// A [`Fir`](crate::Fir) is the taps and the queries of them as a system; this type is the state that applies
/// them to a signal, as `Convolver` (with the `fft` feature) is for a long response. It is the choice for a
/// short filter, a design's few hundred taps, where it costs less than the transforms and has no
/// latency of its own: the output at frame `n` is the filtered input at frame `n`, whose delay is
/// the filter's group delay ([`latency`](Self::latency)). Every output frame sums its products in
/// ascending tap order, so the output is bit for bit the same however the stream is cut into blocks.
///
/// The taps are narrowed to `F` in [`new`](Self::new), which allocates them and the history of every
/// channel; nothing allocates afterward. A non-finite input is not recursive: it reaches the
/// outputs of the next `len` frames and leaves with them, so `len` frames of finite input after it
/// return the output to finite values.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{FirDesign, FirFilter, FirResponse};
/// use tutti_units::{Hz, SampleRate};
///
/// let fir = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(4_000.0) }, Hz::new(1_000.0))
///     .design(SampleRate::HZ_48000)
///     .unwrap();
/// let mut filter = FirFilter::<f32>::new(ChannelCount::MONO, &fir);
///
/// // The impulse response is the taps.
/// let mut input = vec![0.0f32; fir.taps().len()];
/// input[0] = 1.0;
/// let mut output = vec![0.0f32; input.len()];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// filter.process(&mut block).unwrap();
/// assert!((f64::from(output[3]) - fir.taps()[3]).abs() < 1e-7);
/// ```
#[derive(Clone, Debug)]
pub struct FirFilter<F: Float> {
    width: ChannelCount,
    taps: Box<[F]>,
    latency: Latency,
    tail: Tail,
    /// The last `taps.len() - 1` input frames of every channel, oldest first, channel after channel.
    history: Box<[F]>,
}

impl<F: Float> FirFilter<F> {
    /// A silent filter of the taps of `fir`, a [`Fir`](crate::Fir) or, with the `fft` feature, a
    /// `MinimumPhaseFir`, over `width` channels. This allocates the taps and the
    /// history; build it while setting up, not in the audio callback.
    #[must_use]
    pub fn new<T: Lti + AsRef<[f64]>>(width: ChannelCount, fir: &T) -> Self {
        let taps: Box<[F]> = fir.as_ref().iter().map(|&h| F::from_design(h)).collect();
        let history = vec![F::ZERO; (taps.len() - 1) * width.count()].into_boxed_slice();
        Self {
            width,
            taps,
            latency: fir.latency(),
            tail: fir.tail(TAIL_FLOOR),
            history,
        }
    }

    /// The channels the filter runs.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Silences the history of every channel. The taps stay.
    pub fn reset(&mut self) {
        self.history.fill(F::ZERO);
    }

    /// The filter's group delay, the latency of the filter it runs: for a [`Fir`](crate::Fir), the frames from the input to the centre tap.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.latency
    }

    /// The frames the output rings after the centre tap, the tail of the filter it runs.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.tail
    }

    /// Filters channel `c` of the block's input into channel `c` of its output. This does not
    /// allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the filter's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let (input, mut output) = block.split();
        let past = self.taps.len() - 1;
        for c in 0..self.width.count() {
            let history = &mut self.history[c * past..(c + 1) * past];
            run(&self.taps, history, input.plane(c), output.plane_mut(c));
        }
        Ok(())
    }
}

/// `x` through `taps` into `y`, as many frames, with `history` the `taps.len() - 1` frames before
/// `x`; the history becomes the last frames of the stream so far.
fn run<F: Float>(taps: &[F], history: &mut [F], x: &[F], y: &mut [F]) {
    let past = history.len();
    for (n, out) in y.iter_mut().enumerate() {
        let from_input = (n + 1).min(taps.len());
        let mut sum = F::ZERO;
        for (&h, &s) in taps.iter().zip(x[..=n].iter().rev()).take(from_input) {
            sum += h * s;
        }
        // Frame `n - k` of the stream is `history[past + n - k]` for `k > n`.
        for (k, &h) in taps.iter().enumerate().skip(from_input) {
            sum += h * history[past + n - k];
        }
        *out = sum;
    }
    if x.len() >= past {
        history.copy_from_slice(&x[x.len() - past..]);
    } else {
        history.copy_within(x.len().., 0);
        history[past - x.len()..].copy_from_slice(x);
    }
}

#[cfg(test)]
mod tests;
