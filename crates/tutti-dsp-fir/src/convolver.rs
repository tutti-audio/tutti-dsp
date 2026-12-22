use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use num_complex::Complex;
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, Sample};
use tutti_units::{Latency, Samples, Tail};

use crate::FftFloat;

/// The error returned when an impulse response cannot be turned into a [`PartitionedResponse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PartitionedResponseError {
    /// An impulse response that is not one channel.
    #[error("an impulse response is one channel, not {0:?}")]
    NotMono(ChannelCount),
    /// An impulse response of no frames, whose convolution is silence.
    #[error("the impulse response has no frames")]
    EmptyResponse,
    /// A partition of no frames.
    #[error("a partition is at least one frame")]
    EmptyPartition,
    /// A partition longer than [`MAX_PARTITION`], whose transform of twice its length and
    /// per-channel buffers are out of proportion to any response this builds.
    #[error("a partition of {partition} frames is longer than the {max} supported")]
    PartitionTooLong {
        /// The partition asked for.
        partition: Samples,
        /// The longest partition, [`MAX_PARTITION`].
        max: Samples,
    },
    /// A tap that is NaN or infinite: its transform would make every output NaN.
    #[error("tap {frame} of the impulse response is not finite")]
    NotFinite {
        /// The first such tap.
        frame: usize,
    },
    /// Taps so large that their transform overflows.
    #[error("the impulse response is too large to transform")]
    Overflow,
}

/// The error [`Convolver::swap_response`] returns, inside a [`SwapRefused`], when the new response
/// was cut differently from the one the convolver was built for: the same partition length, the same
/// number of partitions after the direct head and the same head are required, because the
/// convolver's buffers are sized by them. The fields give both shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "the response has {found_partitions} partitions of {found_partition} frames and a head of {found_head} taps, \
     but the convolver is built for {partitions} of {partition} and a head of {head}"
)]
pub struct ResponseMismatch {
    /// The convolver's partition.
    pub partition: Samples,
    /// The convolver's partitions after the head.
    pub partitions: usize,
    /// The taps of the convolver's direct head, zero for a response with latency.
    pub head: usize,
    /// The partition of the response offered.
    pub found_partition: Samples,
    /// The partitions of the response offered after its head.
    pub found_partitions: usize,
    /// The taps of the head of the response offered.
    pub found_head: usize,
}

/// A response [`Convolver::swap_response`] refused: why, and the response itself, handed back so the
/// caller keeps its handle.
#[derive(Clone)]
pub struct SwapRefused<F: Float + FftFloat> {
    /// What the response's shape differs in.
    pub mismatch: ResponseMismatch,
    /// The response that was offered.
    pub response: Arc<PartitionedResponse<F>>,
}

impl<F: Float + FftFloat> fmt::Debug for SwapRefused<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SwapRefused")
            .field("mismatch", &self.mismatch)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> fmt::Display for SwapRefused<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.mismatch, f)
    }
}

impl<F: Float + FftFloat> core::error::Error for SwapRefused<F> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        Some(&self.mismatch)
    }
}

/// The longest partition of [`PartitionedResponse`], in frames: 2^20, whose transform is 2^21 points.
/// A longer one is refused before `2 * partition` can overflow.
pub const MAX_PARTITION: usize = 1 << 20;

/// An impulse response prepared for fast convolution: split into partitions of equal length and
/// transformed once.
///
/// Build it with [`new`](Self::new) or [`zero_latency`](Self::zero_latency), wrap it in an [`Arc`],
/// and give it to as many [`Convolver`]s as you like (a channel, a clone): nothing writes it after
/// it is built, so they share one.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::PartitionedResponse;
/// use tutti_buffers::Planes;
/// use tutti_units::Samples;
///
/// let ir = [1.0f32, 0.0, 0.5];
/// let response = PartitionedResponse::<f32>::new(&Planes::mono(&ir), Samples::new(4)).unwrap();
/// assert_eq!(response.len(), Samples::new(3));
/// assert_eq!(response.partition(), Samples::new(4));
/// assert!(!response.is_zero_latency());
/// ```
pub struct PartitionedResponse<F: Float + FftFloat> {
    partition: usize,
    ir_len: usize,
    /// The partitions covered by the transforms.
    count: usize,
    /// `count` spectra of `partition + 1` bins, one after another.
    spectra: Vec<Complex<F>>,
    /// The first taps of a zero-latency response, as a direct filter; empty otherwise.
    head: Box<[F]>,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
}

impl<F: Float + FftFloat> fmt::Debug for PartitionedResponse<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PartitionedResponse")
            .field("partition", &self.partition)
            .field("ir_len", &self.ir_len)
            .field("count", &self.count)
            .field("head", &self.head.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> PartitionedResponse<F> {
    /// The response `ir`, one channel, cut into partitions of `partition` frames and transformed.
    /// The convolver built from it delays its output by `partition` frames;
    /// [`zero_latency`](Self::zero_latency) removes the delay. This allocates; call it while setting
    /// up, not from the audio callback.
    ///
    /// # Errors
    ///
    /// [`PartitionedResponseError::NotMono`] for a response of more than one channel,
    /// [`PartitionedResponseError::EmptyResponse`] for one of no frames and
    /// [`PartitionedResponseError::EmptyPartition`] for a `partition` of zero,
    /// [`PartitionedResponseError::PartitionTooLong`] for one past [`MAX_PARTITION`],
    /// [`PartitionedResponseError::NotFinite`] for a tap that is NaN or infinite and
    /// [`PartitionedResponseError::Overflow`] for finite taps whose transform is not.
    pub fn new<S: Sample>(
        ir: &Planes<'_, S>,
        partition: Samples,
    ) -> Result<Self, PartitionedResponseError> {
        Self::split(ir, partition, false)
    }

    /// As [`new`](Self::new), and the first `partition` taps run as a direct filter so the
    /// convolution has no latency (see "Zero latency" on [`Convolver`]). The head costs `partition` multiply-adds
    /// a frame, fewer for a shorter response.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn zero_latency<S: Sample>(
        ir: &Planes<'_, S>,
        partition: Samples,
    ) -> Result<Self, PartitionedResponseError> {
        Self::split(ir, partition, true)
    }

    fn split<S: Sample>(
        ir: &Planes<'_, S>,
        partition: Samples,
        zero_latency: bool,
    ) -> Result<Self, PartitionedResponseError> {
        if ir.channels() != ChannelCount::MONO {
            return Err(PartitionedResponseError::NotMono(ir.channels()));
        }
        if ir.frames().is_zero() {
            return Err(PartitionedResponseError::EmptyResponse);
        }
        if partition.is_zero() {
            return Err(PartitionedResponseError::EmptyPartition);
        }
        if partition.get() > MAX_PARTITION {
            return Err(PartitionedResponseError::PartitionTooLong {
                partition,
                max: Samples::new(MAX_PARTITION),
            });
        }
        let p = partition.get();
        if let Some(frame) = ir.plane(0).iter().position(|x| !x.to_f64().is_finite()) {
            return Err(PartitionedResponseError::NotFinite { frame });
        }
        let taps: Vec<F> = ir
            .plane(0)
            .iter()
            .map(|&x| F::from_design(x.to_f64()))
            .collect();
        let (head, tail) = taps.split_at(if zero_latency { p.min(taps.len()) } else { 0 });
        let mut planner = RealFftPlanner::<F>::new();
        let forward = planner.plan_fft_forward(2 * p);
        let inverse = planner.plan_fft_inverse(2 * p);
        let count = tail.len().div_ceil(p);
        let bins = p + 1;
        let mut spectra = vec![Complex::new(F::ZERO, F::ZERO); count * bins];
        let mut buffer = vec![F::ZERO; 2 * p];
        let mut scratch = vec![Complex::new(F::ZERO, F::ZERO); forward.get_scratch_len()];
        for (part, spectrum) in tail.chunks(p).zip(spectra.chunks_mut(bins)) {
            buffer[..part.len()].copy_from_slice(part);
            buffer[part.len()..].fill(F::ZERO);
            let done = forward.process_with_scratch(&mut buffer, spectrum, &mut scratch);
            // The buffer, spectrum and scratch have the lengths the plan made, so it cannot refuse.
            debug_assert!(done.is_ok());
        }
        let finite = |z: &Complex<F>| z.re.to_f64().is_finite() && z.im.to_f64().is_finite();
        if !spectra.iter().all(finite) {
            return Err(PartitionedResponseError::Overflow);
        }
        Ok(Self {
            partition: p,
            ir_len: taps.len(),
            count,
            spectra,
            head: head.into(),
            forward,
            inverse,
        })
    }

    /// The frames of the response.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.ir_len)
    }

    /// The partition: the latency of a convolver that is not zero-latency.
    #[must_use]
    pub fn partition(&self) -> Samples {
        Samples::new(self.partition)
    }

    /// Whether the first partition is a direct filter, so the convolution has no latency.
    #[must_use]
    pub fn is_zero_latency(&self) -> bool {
        !self.head.is_empty()
    }
}

/// One channel's running state: everything here is the channel's own; the spectra are only read.
#[derive(Clone)]
struct ChannelState<F: Float + FftFloat> {
    /// The block being collected: the frames so far, then zeros up to `2 * partition`.
    input: Vec<F>,
    /// The frames of the block collected.
    pos: usize,
    /// The input blocks' spectra, a ring of `count + 1` slots of `partition + 1` bins: the `count`
    /// the sum reads and the one before them, which [`rebuild`](Self::rebuild) reads.
    history: Vec<Complex<F>>,
    /// The slot of the newest block's spectrum.
    newest: usize,
    /// The sum of the products, then scratch for the inverse transform.
    sum: Vec<Complex<F>>,
    /// The inverse transform, `2 * partition` frames.
    time: Vec<F>,
    /// The output block being read.
    block: Vec<F>,
    /// The second half of the last inverse transform, added to the next.
    overlap: Vec<F>,
    scratch: Vec<Complex<F>>,
    /// The newest input frames of the direct head, a ring of the head's length.
    ring: Vec<F>,
    /// The slot of the newest frame in `ring`.
    ring_at: usize,
    /// Whether no frame has been processed since the state was made or reset: everything a frame
    /// reads is zero, so silence moves the position alone.
    silent: bool,
}

impl<F: Float + FftFloat> ChannelState<F> {
    fn new(response: &PartitionedResponse<F>) -> Self {
        let p = response.partition;
        let zero = Complex::new(F::ZERO, F::ZERO);
        let scratch = response
            .forward
            .get_scratch_len()
            .max(response.inverse.get_scratch_len());
        Self {
            input: vec![F::ZERO; 2 * p],
            pos: 0,
            history: vec![zero; (response.count + 1) * (p + 1)],
            newest: 0,
            sum: vec![zero; p + 1],
            time: vec![F::ZERO; 2 * p],
            block: vec![F::ZERO; p],
            overlap: vec![F::ZERO; p],
            scratch: vec![zero; scratch],
            ring: vec![F::ZERO; response.head.len()],
            ring_at: 0,
            silent: true,
        }
    }

    fn reset(&mut self) {
        let zero = Complex::new(F::ZERO, F::ZERO);
        self.input.fill(F::ZERO);
        self.history.fill(zero);
        self.newest = 0;
        self.sum.fill(zero);
        self.time.fill(F::ZERO);
        self.block.fill(F::ZERO);
        self.overlap.fill(F::ZERO);
        self.ring.fill(F::ZERO);
        self.ring_at = 0;
        self.silent = true;
    }

    /// The sum `sum_j H_j X_(newest + back + j)` over the partitions into `sum`: the products of the
    /// blocks `back` before the newest.
    fn product(&mut self, response: &PartitionedResponse<F>, back: usize) {
        let bins = response.partition + 1;
        let slots = response.count + 1;
        self.sum.fill(Complex::new(F::ZERO, F::ZERO));
        for (j, h) in response.spectra.chunks(bins).enumerate() {
            // The block `j` before the one `back` before the newest is at slot `newest + back + j`.
            let at = (self.newest + back + j) % slots;
            let x = &self.history[at * bins..(at + 1) * bins];
            for ((s, h), x) in self.sum.iter_mut().zip(h).zip(x) {
                s.re += h.re * x.re - h.im * x.im;
                s.im += h.re * x.im + h.im * x.re;
            }
        }
    }

    /// The inverse transform of `sum` into `time`, normalised: `2 * partition` frames.
    fn invert(&mut self, response: &PartitionedResponse<F>) {
        // A spectrum of a real signal has no imaginary part at DC and Nyquist; one that contained a NaN
        // or an infinity may, and the transform ignores it and completes.
        if let Err(e) =
            response
                .inverse
                .process_with_scratch(&mut self.sum, &mut self.time, &mut self.scratch)
        {
            debug_assert!(matches!(e, FftError::InputValues(..)));
        }
        // The inverse is unnormalised.
        let norm = F::from_design(0.5 / response.partition as f64);
        for t in &mut self.time {
            *t *= norm;
        }
    }

    /// The block of `partition` frames is complete: transform it, sum its products with every
    /// partition, and make the output block the inverse's first half plus the overlap.
    fn run_block(&mut self, response: &PartitionedResponse<F>) {
        let p = response.partition;
        let bins = p + 1;
        self.input[p..].fill(F::ZERO);
        let slots = response.count + 1;
        self.newest = (self.newest + slots - 1) % slots;
        let slot = &mut self.history[self.newest * bins..(self.newest + 1) * bins];
        let done = response
            .forward
            .process_with_scratch(&mut self.input, slot, &mut self.scratch);
        // The input, slot and scratch were sized from this response's plan, so it cannot refuse.
        debug_assert!(done.is_ok());

        self.product(response, 0);
        self.invert(response);
        let (first, second) = self.time.split_at(p);
        for ((b, &y), (o, &z)) in self
            .block
            .iter_mut()
            .zip(first)
            .zip(self.overlap.iter_mut().zip(second))
        {
            // The leading zero makes a silent block +0.0, whatever signs the transform's zeros
            // have, so the block of a silent run is the one a reset leaves.
            *b = F::ZERO + y + *o;
            *o = z;
        }
    }

    /// Makes the output block being read and the overlap what `response` would have made of the
    /// blocks so far: the inverse of the block before the newest, whose second half is the output
    /// block's overlap, and of the newest, whose first half is its own and whose second is the next
    /// overlap. Nothing of the input is lost by a swap, for the history is of the input.
    fn rebuild(&mut self, response: &PartitionedResponse<F>) {
        if response.count == 0 {
            return;
        }
        let p = response.partition;
        self.product(response, 1);
        self.invert(response);
        self.block.copy_from_slice(&self.time[p..]);
        self.product(response, 0);
        self.invert(response);
        let (first, second) = self.time.split_at(p);
        for ((b, &y), (o, &z)) in self
            .block
            .iter_mut()
            .zip(first)
            .zip(self.overlap.iter_mut().zip(second))
        {
            // As in `run_block`: a silent block is +0.0.
            *b = F::ZERO + *b + y;
            *o = z;
        }
    }

    /// Adds the direct head's output for `input` to `output`: `y[n] += sum_k h[k] x[n - k]`.
    fn head(&mut self, taps: &[F], input: &[F], output: &mut [F]) {
        let len = taps.len();
        for (&x, y) in input.iter().zip(output) {
            self.ring_at = (self.ring_at + 1) % len;
            self.ring[self.ring_at] = x;
            let at = self.ring_at;
            // Tap `k` meets the frame `k` back: the ring from `at` down to 0, then from the end
            // down to `at + 1`.
            let near = self.ring[..=at].iter().rev().zip(&taps[..=at]);
            let far = self.ring[at + 1..].iter().rev().zip(&taps[at + 1..]);
            *y += near.chain(far).fold(F::ZERO, |sum, (&x, &h)| sum + h * x);
        }
    }

    /// Leaves the state as `frames` frames of silence through [`process`](Self::process) would, the
    /// output aside, by at most three blocks' work whatever `frames` is.
    fn advance(&mut self, response: &PartitionedResponse<F>, frames: usize) {
        let p = response.partition;
        // The position `frames` on and the partitions completed on the way, without overflow.
        let ahead = self.pos + frames % p;
        let (blocks, pos) = (frames / p + ahead / p, ahead % p);
        if self.silent {
            self.pos = pos;
            return;
        }
        // The direct head: the frames of silence that are still within its length.
        let len = self.ring.len();
        for _ in 0..frames.min(len) {
            self.ring_at = (self.ring_at + 1) % len;
            self.ring[self.ring_at] = F::ZERO;
        }
        if blocks == 0 {
            self.input[self.pos..pos].fill(F::ZERO);
        } else if response.count > 0 {
            // The partition being collected: its frames so far, then silence.
            self.input[self.pos..p].fill(F::ZERO);
            self.run_block(response);
            // The blocks after it are silent. The output block and the overlap are made by the
            // last two alone, so the ones before them only put zero spectra into the history.
            // Where the newest slot is matters to no sum once every slot is zero.
            let silent = blocks - 1;
            let skipped = silent.saturating_sub(2);
            let slots = response.count + 1;
            let zero = Complex::new(F::ZERO, F::ZERO);
            if skipped >= slots {
                self.history.fill(zero);
            } else {
                let bins = p + 1;
                for _ in 0..skipped {
                    self.newest = (self.newest + slots - 1) % slots;
                    self.history[self.newest * bins..(self.newest + 1) * bins].fill(zero);
                }
            }
            for _ in 0..silent.min(2) {
                // The forward transform uses its input as scratch.
                self.input[..p].fill(F::ZERO);
                self.run_block(response);
            }
            self.input[..p].fill(F::ZERO);
        }
        self.pos = pos;
    }

    fn process(&mut self, response: &PartitionedResponse<F>, x: &[F], y: &mut [F]) {
        let p = response.partition;
        self.silent &= x.is_empty();
        let mut done = 0;
        while done < x.len() {
            let run = (p - self.pos).min(x.len() - done);
            let (from, to) = (done..done + run, self.pos..self.pos + run);
            y[from.clone()].copy_from_slice(&self.block[to.clone()]);
            self.input[to].copy_from_slice(&x[from.clone()]);
            if !response.head.is_empty() {
                self.head(&response.head, &x[from.clone()], &mut y[from]);
            }
            self.pos += run;
            done += run;
            if self.pos == p {
                if response.count > 0 {
                    self.run_block(response);
                }
                self.pos = 0;
            }
        }
    }
}

/// The fast convolution of every channel of a block with one impulse response: a uniformly
/// partitioned overlap-add convolver whose transformed response is the one
/// [`PartitionedResponse`] its channels and its clones share.
///
/// The output at frame `n` is the convolution at frame `n - latency`, `latency` being the
/// [`partition`](PartitionedResponse::partition) or zero. A NaN or an infinity in the input is not recursive:
/// it spreads over the partitions that carry it and leaves the output when they have gone by, so
/// `ir_len + 2 * partition` frames of silence after it return the output to silence.
///
/// The convolution of a signal with an impulse response of `L` taps costs `L` multiplies a frame
/// done directly. Cutting the response into partitions of `P` taps and the signal into blocks of
/// `P` frames turns each block's product with each partition into a product of spectra (Julius O.
/// Smith, *Spectral Audio Signal Processing*, "Convolving with Long Signals", and *Mathematics of
/// the DFT*, "Convolution Theorem"): this is the uniformly partitioned overlap-add convolution.
///
/// # The algorithm
///
/// Each partition `h_j` of the response (`P` taps from `jP`) is transformed once, zero-padded to `2P`
/// points, into `H_j`, a spectrum of `P + 1` bins; the [`PartitionedResponse`] holds them, and every channel's
/// [`Convolver`] reads the one copy. A block of `P` input frames, zero-padded to `2P` points, is
/// transformed into `X_n`; the output block is the inverse transform of `sum_j H_j X_(n-j)`, whose
/// first `P` frames, added to the last `P` frames of the previous block's inverse (the overlap),
/// are the convolution. So the output at frame `n` is the convolution at frame `n - P`: the latency
/// is `P`. The history of the input blocks' spectra that the sum reads is the frequency-domain delay
/// line of Wefers, *Partitioned Convolution Algorithms for Real-Time Auralization* (2015); the
/// uniform partitioning is after that work.
///
/// # Zero latency
///
/// [`PartitionedResponse::zero_latency`] splits the response at `P` (Gardner, "Efficient Convolution without
/// Input-Output Delay", 1995). The first `P` taps run as a direct-form FIR, one output a frame with
/// no wait: `P` multiply-adds a frame per channel. The taps from `P` on are a response of their own
/// whose convolution has latency `P`, and a response starting `P` taps late is exactly that delay,
/// so the partitioned output at frame `n` is the tail's contribution to the full convolution at
/// frame `n`. The two are summed and the latency is `0`.
///
/// # Swapping the response
///
/// The history of the input blocks' spectra does not depend on the response, so
/// [`Convolver::swap_response`] points a convolver at another response of the same shape with no
/// replay of the input: it re-forms the output block being read and the overlap from the history, and
/// the output from that frame on is the convolution of the whole input so far with the new response.
///
/// # Splitting and allocation
///
/// Every frame goes through the same arithmetic in the same order whatever the length of the calls,
/// so the output does not depend on how the stream is cut into blocks (the transforms run at the
/// frame a partition completes, and the blocks' sums are in a fixed order). Everything is allocated
/// when the state is built; [`process`](Convolver::process) allocates nothing. A transform costs
/// its time in the call that completes a partition, so a block as long as `P` carries one forward
/// and one inverse transform and the sum over every partition. The call that completes a partition
/// is several times slower than the rest (the `convolver` bench's `longest_call_64_frames_ir_240000` case measures
/// the longest call); the work is not spread over the calls of a partition.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{Convolver, PartitionedResponse};
/// use tutti_units::Samples;
///
/// // An echo: the response is a 1 at frame 0 and a 0.5 at frame 5.
/// let ir = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.5];
/// let response = Arc::new(PartitionedResponse::zero_latency(&Planes::mono(&ir), Samples::new(4)).unwrap());
/// let mut convolver = Convolver::<f32>::new(ChannelCount::MONO, &response);
///
/// let mut input = [0.0f32; 8];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 8];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::mono(&mut output),
/// )
/// .unwrap();
/// convolver.process(&mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-6 && (output[5] - 0.5).abs() < 1e-6);
/// ```
#[derive(Clone)]
pub struct Convolver<F: Float + FftFloat> {
    response: Arc<PartitionedResponse<F>>,
    channels: Box<[ChannelState<F>]>,
}

impl<F: Float + FftFloat> fmt::Debug for Convolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Convolver")
            .field("response", &self.response)
            .field("width", &self.channels.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> Convolver<F> {
    /// A silent convolver of `width` channels over `response`, which it shares. This allocates; build it
    /// while setting up, not in the audio callback.
    #[must_use]
    pub fn new(width: ChannelCount, spectra: &Arc<PartitionedResponse<F>>) -> Self {
        Self {
            response: Arc::clone(spectra),
            channels: (0..width.count())
                .map(|_| ChannelState::new(spectra))
                .collect(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.channels.len())
    }

    /// The transformed response this convolver reads, shared.
    #[must_use]
    pub fn response(&self) -> &Arc<PartitionedResponse<F>> {
        &self.response
    }

    /// Replaces the response this convolver reads with `response`, from the next frame it processes,
    /// and returns the response it read until now: the output before the call is the convolution
    /// with the old response and the output from there on is the convolution of the whole input so
    /// far, the frames before the call included, with the new one. A pool of convolvers that hear
    /// one input can so be pointed at another response without being replayed over the input.
    ///
    /// The convolver keeps the spectra of the input blocks, which do not depend on the response, so
    /// the swap re-forms the output block being read and the overlap from them: one sum over the
    /// partitions and one inverse transform for each, per channel. It allocates nothing, and may be
    /// called between any two calls of [`process`](Self::process).
    ///
    /// # Errors
    ///
    /// [`SwapRefused`] when `response` has not the partition, the number of partitions after the
    /// head or the head's taps of the response this convolver was built over: its state is that
    /// size. Nothing changes then, and the refusal carries `response` back.
    ///
    /// # Real-time
    ///
    /// Safe on the audio thread, which hands the returned handle to the control side to drop: the
    /// old response is freed when its last handle is, and an `Arc` dropped here may be that one.
    #[must_use = "the old response is freed where its last handle is dropped: hand it to the control side"]
    pub fn swap_response(
        &mut self,
        response: Arc<PartitionedResponse<F>>,
    ) -> Result<Arc<PartitionedResponse<F>>, SwapRefused<F>> {
        let current = &self.response;
        if (current.partition, current.count, current.head.len())
            != (response.partition, response.count, response.head.len())
        {
            return Err(SwapRefused {
                mismatch: ResponseMismatch {
                    partition: current.partition(),
                    partitions: current.count,
                    head: current.head.len(),
                    found_partition: response.partition(),
                    found_partitions: response.count,
                    found_head: response.head.len(),
                },
                response,
            });
        }
        if Arc::ptr_eq(current, &response) {
            return Ok(response);
        }
        let old = core::mem::replace(&mut self.response, response);
        for channel in &mut self.channels {
            channel.rebuild(&self.response);
        }
        Ok(old)
    }

    /// Silences every channel: the input, the spectra of the blocks, the overlap and the direct
    /// head. The signal state alone is cleared: the response stays, and so does the position in the
    /// partition, counted from the build, so that the blocks of the sound that comes back fall where
    /// a run of silence puts them. [`advance`](Self::advance) moves that position over frames that
    /// are not processed.
    pub fn reset(&mut self) {
        for channel in &mut self.channels {
            channel.reset();
        }
    }

    /// Moves every channel on by `frames` frames of silence without reading a block or writing one:
    /// after it the convolver is, for every output that follows and every
    /// [swap](Self::swap_response), bit for bit the one that ran the silence. The position in the
    /// partition moves with the rest, so the next transform falls on the same frame.
    ///
    /// It asks nothing of the state: a convolver with sound still ringing loses the frames of the
    /// ring that fall in those `frames`, and keeps the rest.
    ///
    /// # Real-time
    ///
    /// Allocates nothing, and its cost does not grow with `frames`. For a convolver not processed
    /// since it was built or [reset](Self::reset) it moves a counter per channel. Otherwise it does,
    /// per channel, at most three partitions' worth of the work of [`process`](Self::process) (a
    /// transform, the sum over every partition and an inverse transform each) and clears at most the
    /// history of spectra and the direct head.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{Convolver, PartitionedResponse};
    /// use tutti_units::Samples;
    ///
    /// let ir = [1.0f32; 100];
    /// let response = Arc::new(PartitionedResponse::new(&Planes::mono(&ir), Samples::new(8)).unwrap());
    /// let mut convolver = Convolver::<f32>::new(ChannelCount::STEREO, &response);
    /// convolver.reset();
    /// // A node that skipped a second of silence moves on by it.
    /// convolver.advance(Samples::new(48_000));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        for channel in &mut self.channels {
            channel.advance(&self.response, frames.get());
        }
    }

    /// The processing latency: the partition, or none for a
    /// [zero-latency](PartitionedResponse::zero_latency) response.
    ///
    /// # Panics
    ///
    /// Never: a partition is at most [`MAX_PARTITION`] frames, which a [`Latency`] holds.
    #[must_use]
    pub fn latency(&self) -> Latency {
        if self.response.is_zero_latency() {
            Latency::ZERO
        } else {
            Latency::new(self.response.partition())
                .expect("a partition is at most MAX_PARTITION, 2^20 frames")
        }
    }

    /// How long the output rings after the response's onset (the latency) once the input stops: the
    /// response's frames after its first.
    #[must_use]
    pub fn tail(&self) -> Tail {
        match self.response.ir_len - 1 {
            0 => Tail::None,
            n => Tail::Finite(Samples::new(n)),
        }
    }

    /// Convolves channel `c` of the block's input into channel `c` of its output. This does not
    /// allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the convolver's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let (input, mut output) = block.split();
        for (c, channel) in self.channels.iter_mut().enumerate() {
            channel.process(&self.response, input.plane(c), output.plane_mut(c));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
