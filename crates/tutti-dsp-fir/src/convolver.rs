//! [`Convolver`]: fast convolution with a long impulse response.
//!
//! The convolution of a signal with an impulse response of `L` taps costs `L` multiplies a frame
//! done directly. Cutting the response into partitions of `P` taps and the signal into blocks of
//! `P` frames turns each block's product with each partition into a product of spectra (Julius O.
//! Smith, *Spectral Audio Signal Processing*, "Convolving with Long Signals", and *Mathematics of
//! the DFT*, "Convolution Theorem"): this is the uniformly partitioned overlap-add convolution.
//!
//! # The algorithm
//!
//! Each filter partition `h_j` (`P` taps from `jP`, Wefers, *Partitioned Convolution Algorithms for
//! Real-Time Auralization*) is transformed once, zero-padded to `2P` points, into `H_j`, a spectrum
//! of `P + 1` bins; the [`FilterPartitions`] holds them, and every channel's
//! [`Convolver`] reads the one copy. A block of `P` input frames, zero-padded to `2P` points, is
//! transformed into `X_n`; the output block is the inverse transform of `sum_j H_j X_(n-j)`, whose
//! first `P` frames, added to the last `P` frames of the previous block's inverse (the overlap),
//! are the convolution. So the output at frame `n` is the convolution at frame `n - P`: the latency
//! is `P`.
//!
//! # Zero latency
//!
//! [`FilterPartitions::zero_latency`] splits the response at `P` (Gardner, "Efficient Convolution without
//! Input-Output Delay", 1995). The first `P` taps run as a direct-form FIR, one output a frame with
//! no wait: `P` multiply-adds a frame per channel. The taps from `P` on are a response of their own
//! whose convolution has latency `P`, and a response starting `P` taps late is exactly that delay,
//! so the partitioned output at frame `n` is the tail's contribution to the full convolution at
//! frame `n`. The two are summed and the latency is `0`.
//!
//! # Splitting and allocation
//!
//! Every frame goes through the same arithmetic in the same order whatever the length of the calls,
//! so the output does not depend on how the stream is cut into blocks (the transforms run at the
//! frame a partition completes, and the blocks' sums are in a fixed order). Everything is allocated
//! when the state is built; [`process`](Convolver::process) allocates nothing. A transform costs
//! its time in the call that completes a partition, so a block as long as `P` carries one forward
//! and one inverse transform and the sum over every partition. The call that completes a partition
//! is several times slower than the rest (the `convolver` bench's `longest_call_64_frames_ir_240000` case measures
//! the longest call); the work is not spread over the calls of a partition.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use num_complex::Complex;
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use rustfft::FftNum;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, Sample};
use tutti_units::{Latency, Samples, Tail};

/// What an [`FilterPartitions`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ConvolverError {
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
}

/// The longest partition of [`FilterPartitions`], in frames: 2^20, whose transform is 2^21 points.
/// A longer one is refused before `2 * partition` can overflow.
pub const MAX_PARTITION: usize = 1 << 20;

/// An impulse response cut into filter partitions and transformed: its partitions' spectra and the plans of the transforms, built
/// once and read-only after that. Nothing writes it, so every [`Convolver`] built from it (a
/// channel, a clone) shares one behind an `Arc`.
pub struct FilterPartitions<F: FftNum> {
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

impl<F: FftNum> fmt::Debug for FilterPartitions<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilterPartitions")
            .field("partition", &self.partition)
            .field("ir_len", &self.ir_len)
            .field("count", &self.count)
            .field("head", &self.head.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftNum> FilterPartitions<F> {
    /// The response `ir`, one channel, cut into partitions of `partition` frames and transformed.
    /// The convolution's latency is `partition`. Control side; allocates.
    ///
    /// # Errors
    ///
    /// [`ConvolverError::NotMono`] for a response of more than one channel,
    /// [`ConvolverError::EmptyResponse`] for one of no frames and
    /// [`ConvolverError::EmptyPartition`] for a `partition` of zero and
    /// [`ConvolverError::PartitionTooLong`] for one past [`MAX_PARTITION`].
    pub fn new<S: Sample>(ir: &Planes<'_, S>, partition: Samples) -> Result<Self, ConvolverError> {
        Self::split(ir, partition, false)
    }

    /// As [`new`](Self::new), and the first `partition` taps run as a direct filter so the
    /// convolution has no latency (see the module docs). The head costs `partition` multiply-adds
    /// a frame, fewer for a shorter response.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn zero_latency<S: Sample>(
        ir: &Planes<'_, S>,
        partition: Samples,
    ) -> Result<Self, ConvolverError> {
        Self::split(ir, partition, true)
    }

    fn split<S: Sample>(
        ir: &Planes<'_, S>,
        partition: Samples,
        zero_latency: bool,
    ) -> Result<Self, ConvolverError> {
        if ir.channels() != ChannelCount::MONO {
            return Err(ConvolverError::NotMono(ir.channels()));
        }
        if ir.frames().is_zero() {
            return Err(ConvolverError::EmptyResponse);
        }
        if partition.is_zero() {
            return Err(ConvolverError::EmptyPartition);
        }
        if partition.get() > MAX_PARTITION {
            return Err(ConvolverError::PartitionTooLong {
                partition,
                max: Samples::new(MAX_PARTITION),
            });
        }
        let p = partition.get();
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
            debug_assert!(done.is_ok());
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
struct ChannelState<F: FftNum> {
    /// The block being collected: the frames so far, then zeros up to `2 * partition`.
    input: Vec<F>,
    /// The frames of the block collected.
    pos: usize,
    /// The input blocks' spectra, a ring of `count` slots of `partition + 1` bins.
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
}

impl<F: Float + FftNum> ChannelState<F> {
    fn new(spectra: &FilterPartitions<F>) -> Self {
        let p = spectra.partition;
        let zero = Complex::new(F::ZERO, F::ZERO);
        let scratch = spectra
            .forward
            .get_scratch_len()
            .max(spectra.inverse.get_scratch_len());
        Self {
            input: vec![F::ZERO; 2 * p],
            pos: 0,
            history: vec![zero; spectra.count * (p + 1)],
            newest: 0,
            sum: vec![zero; p + 1],
            time: vec![F::ZERO; 2 * p],
            block: vec![F::ZERO; p],
            overlap: vec![F::ZERO; p],
            scratch: vec![zero; scratch],
            ring: vec![F::ZERO; spectra.head.len()],
            ring_at: 0,
        }
    }

    fn reset(&mut self) {
        let zero = Complex::new(F::ZERO, F::ZERO);
        self.input.fill(F::ZERO);
        self.pos = 0;
        self.history.fill(zero);
        self.newest = 0;
        self.sum.fill(zero);
        self.time.fill(F::ZERO);
        self.block.fill(F::ZERO);
        self.overlap.fill(F::ZERO);
        self.ring.fill(F::ZERO);
        self.ring_at = 0;
    }

    /// The block of `partition` frames is complete: transform it, sum its products with every
    /// partition, and make the output block the inverse's first half plus the overlap.
    fn run_block(&mut self, spectra: &FilterPartitions<F>) {
        let p = spectra.partition;
        let bins = p + 1;
        let count = spectra.count;
        self.input[p..].fill(F::ZERO);
        // The block `j` back from the newest is at slot `newest + j`.
        self.newest = (self.newest + count - 1) % count;
        let slot = &mut self.history[self.newest * bins..(self.newest + 1) * bins];
        let done = spectra
            .forward
            .process_with_scratch(&mut self.input, slot, &mut self.scratch);
        debug_assert!(done.is_ok());

        self.sum.fill(Complex::new(F::ZERO, F::ZERO));
        for (j, h) in spectra.spectra.chunks(bins).enumerate() {
            let at = (self.newest + j) % count;
            let x = &self.history[at * bins..(at + 1) * bins];
            for ((s, h), x) in self.sum.iter_mut().zip(h).zip(x) {
                s.re += h.re * x.re - h.im * x.im;
                s.im += h.re * x.im + h.im * x.re;
            }
        }
        // A spectrum of a real signal has no imaginary part at DC and Nyquist; one that held a NaN
        // or an infinity may, and the transform ignores it and completes.
        if let Err(e) =
            spectra
                .inverse
                .process_with_scratch(&mut self.sum, &mut self.time, &mut self.scratch)
        {
            debug_assert!(matches!(e, FftError::InputValues(..)));
        }
        // The inverse is unnormalised.
        let norm = F::from_design(0.5 / p as f64);
        let (first, second) = self.time.split_at(p);
        for ((b, &y), (o, &z)) in self
            .block
            .iter_mut()
            .zip(first)
            .zip(self.overlap.iter_mut().zip(second))
        {
            *b = y * norm + *o;
            *o = z * norm;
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

    fn process(&mut self, spectra: &FilterPartitions<F>, x: &[F], y: &mut [F]) {
        let p = spectra.partition;
        let mut done = 0;
        while done < x.len() {
            let run = (p - self.pos).min(x.len() - done);
            let (from, to) = (done..done + run, self.pos..self.pos + run);
            y[from.clone()].copy_from_slice(&self.block[to.clone()]);
            self.input[to].copy_from_slice(&x[from.clone()]);
            if !spectra.head.is_empty() {
                self.head(&spectra.head, &x[from.clone()], &mut y[from]);
            }
            self.pos += run;
            done += run;
            if self.pos == p {
                if spectra.count > 0 {
                    self.run_block(spectra);
                }
                self.pos = 0;
            }
        }
    }
}

/// The fast convolution of every channel of a block with one impulse response: a uniformly
/// partitioned overlap-add convolver (see the module docs) whose transformed response is the one
/// [`FilterPartitions`] its channels and its clones share.
///
/// The output at frame `n` is the convolution at frame `n - latency`, `latency` being the
/// [`partition`](FilterPartitions::partition) or zero. A NaN or an infinity in the input is not recursive:
/// it spreads over the partitions that carry it and leaves the output when they have gone by, so
/// `ir_len + 2 * partition` frames of silence after it return the output to silence.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{Convolver, FilterPartitions};
/// use tutti_units::Samples;
///
/// // An echo: the response is a 1 at frame 0 and a 0.5 at frame 5.
/// let ir = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.5];
/// let spectra = Arc::new(FilterPartitions::zero_latency(&Planes::mono(&ir), Samples::new(4)).unwrap());
/// let mut convolver = Convolver::<f32>::new(ChannelCount::MONO, &spectra);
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
pub struct Convolver<F: FftNum> {
    spectra: Arc<FilterPartitions<F>>,
    channels: Box<[ChannelState<F>]>,
}

impl<F: FftNum> fmt::Debug for Convolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Convolver")
            .field("spectra", &self.spectra)
            .field("width", &self.channels.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftNum> Convolver<F> {
    /// A silent convolver of `width` channels over `spectra`, which it shares. Allocates: build it
    /// on the control side.
    #[must_use]
    pub fn new(width: ChannelCount, spectra: &Arc<FilterPartitions<F>>) -> Self {
        Self {
            spectra: Arc::clone(spectra),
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
    pub fn spectra(&self) -> &Arc<FilterPartitions<F>> {
        &self.spectra
    }

    /// Silences every channel: the input, the spectra of the blocks, the overlap and the direct
    /// head. The response stays.
    pub fn reset(&mut self) {
        for channel in &mut self.channels {
            channel.reset();
        }
    }

    /// The processing latency: the partition, or none for a
    /// [zero-latency](FilterPartitions::zero_latency) response.
    #[must_use]
    pub fn latency(&self) -> Latency {
        if self.spectra.is_zero_latency() {
            Latency::ZERO
        } else {
            Latency::new(self.spectra.partition())
        }
    }

    /// How long the output rings after the response's onset (the latency) once the input stops: the
    /// response's frames after its first.
    #[must_use]
    pub fn tail(&self) -> Tail {
        match self.spectra.ir_len - 1 {
            0 => Tail::None,
            n => Tail::Finite(Samples::new(n)),
        }
    }

    /// Convolves channel `c` of the block's input into channel `c` of its output. No allocation.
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
            channel.process(&self.spectra, input.plane(c), output.plane_mut(c));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
