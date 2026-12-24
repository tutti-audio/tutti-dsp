use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use num_complex::Complex;
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use tutti_buffers::{Block, ChannelCount, Float, Planes, Sample};
use tutti_units::{Db, Latency, SampleRate, Samples, Tail};

use crate::FftFloat;
use crate::mass::Mass;
use crate::swap::{
    ConvolveError, ConvolverShape, ResponseRefused, ResponseState, Responses, next_id,
};

/// The frames a fading call is cut into: the size of the scratch for the outgoing response's output.
pub(crate) const CHUNK: usize = 64;

/// The error returned when an impulse response cannot be turned into a [`PartitionedResponse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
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

/// The longest partition of [`PartitionedResponse`], in frames: 2^20, whose transform is 2^21 points.
/// A longer one is refused before `2 * partition` can overflow.
pub const MAX_PARTITION: usize = 1 << 20;

/// An impulse response prepared for fast convolution: split into partitions of equal length and
/// transformed once.
///
/// Build it with [`new`](Self::new) or [`zero_latency`](Self::zero_latency), from the taps and the
/// sample rate they were made at. A convolver at another rate refuses it: nothing here resamples.
/// Nothing writes it after
/// it is built, and a [`Convolver`] borrows it for each call, so as many as you like read one.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::PartitionedResponse;
/// use tutti_buffers::Planes;
/// use tutti_units::{SampleRate, Samples};
///
/// let impulse_response = [1.0f32, 0.0, 0.5];
/// let response = PartitionedResponse::<f32>::new(&Planes::mono(&impulse_response), SampleRate::HZ_48000, Samples::new(4)).unwrap();
/// assert_eq!(response.len(), Samples::new(3));
/// assert_eq!(response.partition(), Samples::new(4));
/// assert!(!response.is_zero_latency());
/// ```
#[derive(Clone)]
pub struct PartitionedResponse<F: Float + FftFloat> {
    pub(crate) id: usize,
    rate: SampleRate,
    partition: usize,
    response_len: usize,
    /// The partitions covered by the transforms.
    count: usize,
    /// `count` spectra of `partition + 1` bins, one after another.
    spectra: Vec<Complex<F>>,
    /// The first taps of a zero-latency response, as a direct filter; empty otherwise.
    head: Box<[F]>,
    pub(crate) mass: Mass,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
}

impl<F: Float + FftFloat> fmt::Debug for PartitionedResponse<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PartitionedResponse")
            .field("partition", &self.partition)
            .field("response_len", &self.response_len)
            .field("count", &self.count)
            .field("head", &self.head.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> PartitionedResponse<F> {
    /// The response `impulse_response`, one channel of taps made at `rate`, cut into partitions of `partition`
    /// frames and transformed.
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
        impulse_response: &Planes<'_, S>,
        rate: SampleRate,
        partition: Samples,
    ) -> Result<Self, PartitionedResponseError> {
        Self::split(impulse_response, rate, partition, false)
    }

    /// As [`new`](Self::new), and the first `partition` taps run as a direct filter so the
    /// convolution has no latency (see "Zero latency" on [`Convolver`]). The head costs `partition` multiply-adds
    /// a frame, fewer for a shorter response.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn zero_latency<S: Sample>(
        impulse_response: &Planes<'_, S>,
        rate: SampleRate,
        partition: Samples,
    ) -> Result<Self, PartitionedResponseError> {
        Self::split(impulse_response, rate, partition, true)
    }

    fn split<S: Sample>(
        impulse_response: &Planes<'_, S>,
        rate: SampleRate,
        partition: Samples,
        zero_latency: bool,
    ) -> Result<Self, PartitionedResponseError> {
        if impulse_response.channels() != ChannelCount::MONO {
            return Err(PartitionedResponseError::NotMono(
                impulse_response.channels(),
            ));
        }
        if impulse_response.frames().is_zero() {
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
        if let Some(frame) = impulse_response
            .plane(0)
            .iter()
            .position(|x| !x.to_f64().is_finite())
        {
            return Err(PartitionedResponseError::NotFinite { frame });
        }
        let taps: Vec<F> = impulse_response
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
        let mass = Mass::from_taps(taps.iter().map(|t| t.to_f64()));
        Ok(Self {
            id: next_id(),
            rate,
            mass,
            partition: p,
            response_len: taps.len(),
            count,
            spectra,
            head: head.into(),
            forward,
            inverse,
        })
    }

    /// The sample rate the taps were made at.
    #[must_use]
    pub fn rate(&self) -> SampleRate {
        self.rate
    }

    /// The frames of the response.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.response_len)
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

    /// The partitions covered by the transforms.
    pub(crate) fn partitions(&self) -> usize {
        self.count
    }

    /// The latency of a convolver over this response: the partition, or none for a
    /// [zero-latency](Self::zero_latency) response.
    ///
    /// # Panics
    ///
    /// Never: a partition is at most [`MAX_PARTITION`] frames, which a [`Latency`] holds.
    #[must_use]
    pub fn latency(&self) -> Latency {
        if self.is_zero_latency() {
            Latency::ZERO
        } else {
            Latency::new(self.partition())
                .expect("a partition is at most MAX_PARTITION, 2^20 frames")
        }
    }

    /// How many frames after the last non-zero input frame a convolver over this response can still
    /// be above `floor` of the input's peak, its [latency](Self::latency) included: for every
    /// input, the frames past them are under it.
    ///
    /// With `S(k) = Σ_{m ≥ k} |h[m]|`, `n` is the first `k` with `S(k) ≤ floor × min(1, S(0))`, and
    /// the tail is `latency + n - 1`. **Proof.** Let `|x| ≤ X` and `x[m] = 0` from frame `T` on. The
    /// convolution `j ≥ 0` frames after the last input is
    /// `y[T-1+j] = Σ_{m ≥ j} h[m] x[T-1+j-m]`, at most `X S(j)` in magnitude, `S` never rises, and
    /// a latent convolver writes it `latency` frames later. So every frame from
    /// `T + latency + n - 1` on is at most `X S(n) ≤ floor × X`. The bound is reached by the input
    /// of the signs of `h` reversed, so the tail is exact when `S(0) ≥ 1`. A response whose whole
    /// mass is under 1 is cut at `floor` of that mass, not of the input, which errs long.
    ///
    /// The figure is of the exact convolution. The transforms' rounding, a few units in the last
    /// place of `X S(0)`, is on top of it, and ends `len + 2 × partition` frames after the input.
    ///
    /// The sums are made when the response is built: this is a binary search, with no allocation.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.mass.tail(self.latency(), floor)
    }
}

/// The output of one response: the block being read and what its inverse left for the next.
#[derive(Clone)]
struct Side<F> {
    /// The output block being read.
    block: Vec<F>,
    /// The second half of the last inverse transform, added to the next.
    overlap: Vec<F>,
}

impl<F: Float> Side<F> {
    fn new(partition: usize) -> Self {
        Self {
            block: vec![F::ZERO; partition],
            overlap: vec![F::ZERO; partition],
        }
    }

    fn reset(&mut self) {
        self.block.fill(F::ZERO);
        self.overlap.fill(F::ZERO);
    }

    /// Adds the first half of `time` and the overlap into the output block, and keeps the second.
    fn overlap_add(&mut self, time: &[F]) {
        let (first, second) = time.split_at(self.block.len());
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
}

/// One channel's running state: everything here is the channel's own; a response is only read.
#[derive(Clone)]
pub(crate) struct ChannelState<F: Float + FftFloat> {
    /// The block being collected: the frames so far, then zeros up to `2 * partition`.
    input: Vec<F>,
    /// The frames of the block collected.
    position: usize,
    /// The input blocks' spectra, a ring of `capacity + 1` slots of `partition + 1` bins: the
    /// `capacity` a sum may read and the one before them, which [`rebuild`](Self::rebuild) reads.
    history: Vec<Complex<F>>,
    /// The most partitions of a response this state has the history for.
    capacity: usize,
    /// The slot of the newest block's spectrum.
    newest: usize,
    /// The sum of the products, then scratch for the inverse transform.
    sum: Vec<Complex<F>>,
    /// The inverse transform, `2 * partition` frames.
    time: Vec<F>,
    /// The current response's output and, while a fade is under way, the outgoing one's.
    sides: [Side<F>; 2],
    scratch: Vec<Complex<F>>,
    /// The newest input frames of the direct head, a ring of a partition; empty with latency.
    ring: Vec<F>,
    /// The slot of the newest frame in `ring`.
    ring_at: usize,
    /// Whether no frame has been processed since the state was made or reset: everything a frame
    /// reads is zero, so silence moves the position alone.
    silent: bool,
}

/// Adds `sum_k h[k] x[n - k]` over the ring, whose newest frame is at `at`, to `y`.
fn direct<F: Float>(ring: &[F], at: usize, taps: &[F], y: &mut F) {
    // Tap `k` meets the frame `k` back: the ring from `at` down to 0, then from the end down to
    // `at + 1`.
    let near = ring[..=at].iter().rev().zip(taps);
    let far = ring[at + 1..]
        .iter()
        .rev()
        .zip(taps.get(at + 1..).unwrap_or_default());
    *y += near.chain(far).fold(F::ZERO, |sum, (&x, &h)| sum + h * x);
}

impl<F: Float + FftFloat> ChannelState<F> {
    /// A silent channel for responses of `like`'s partition and head, of up to `capacity`
    /// partitions.
    pub(crate) fn new(like: &PartitionedResponse<F>, capacity: usize) -> Self {
        let p = like.partition;
        let zero = Complex::new(F::ZERO, F::ZERO);
        let scratch = like
            .forward
            .get_scratch_len()
            .max(like.inverse.get_scratch_len());
        Self {
            input: vec![F::ZERO; 2 * p],
            position: 0,
            history: vec![zero; (capacity + 1) * (p + 1)],
            capacity,
            newest: 0,
            sum: vec![zero; p + 1],
            time: vec![F::ZERO; 2 * p],
            sides: [Side::new(p), Side::new(p)],
            scratch: vec![zero; scratch],
            ring: vec![F::ZERO; if like.is_zero_latency() { p } else { 0 }],
            ring_at: 0,
            silent: true,
        }
    }

    pub(crate) fn reset(&mut self) {
        let zero = Complex::new(F::ZERO, F::ZERO);
        self.input.fill(F::ZERO);
        self.history.fill(zero);
        self.newest = 0;
        self.sum.fill(zero);
        self.time.fill(F::ZERO);
        for side in &mut self.sides {
            side.reset();
        }
        self.ring.fill(F::ZERO);
        self.ring_at = 0;
        self.silent = true;
    }

    /// The sum `sum_j H_j X_(newest + back + j)` over the partitions into `sum`: the products of the
    /// blocks `back` before the newest.
    fn product(&mut self, response: &PartitionedResponse<F>, back: usize) {
        let bins = response.partition + 1;
        let slots = self.capacity + 1;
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

    /// The block of `partition` frames is complete: transform it, and for the current response and
    /// the outgoing one, sum its products with every partition into that response's output.
    fn run_block(
        &mut self,
        front: usize,
        current: &PartitionedResponse<F>,
        outgoing: Option<&PartitionedResponse<F>>,
    ) {
        let p = current.partition;
        let bins = p + 1;
        self.input[p..].fill(F::ZERO);
        let slots = self.capacity + 1;
        self.newest = (self.newest + slots - 1) % slots;
        let slot = &mut self.history[self.newest * bins..(self.newest + 1) * bins];
        let done = current
            .forward
            .process_with_scratch(&mut self.input, slot, &mut self.scratch);
        // The input, slot and scratch were sized from a plan of this length, so it cannot refuse.
        debug_assert!(done.is_ok());

        for (side, response) in [(front, Some(current)), (front ^ 1, outgoing)] {
            if let Some(response) = response {
                self.product(response, 0);
                self.invert(response);
                self.sides[side].overlap_add(&self.time);
            }
        }
    }

    /// Makes the output block being read and the overlap of side `front` what `response` would have
    /// made of the blocks so far: the inverse of the block before the newest, whose second half is
    /// the output block's overlap, and of the newest, whose first half is its own and whose second
    /// is the next overlap. Nothing of the input is lost by a change of response, for the history
    /// is of the input.
    pub(crate) fn rebuild(&mut self, front: usize, response: &PartitionedResponse<F>) {
        let p = response.partition;
        self.product(response, 1);
        self.invert(response);
        self.sides[front].overlap.copy_from_slice(&self.time[p..]);
        self.product(response, 0);
        self.invert(response);
        self.sides[front].overlap_add(&self.time);
    }

    /// Leaves the state as `frames` frames of silence through [`process`](Self::process) would, the
    /// output aside, by at most three blocks' work whatever `frames` is.
    pub(crate) fn advance(
        &mut self,
        front: usize,
        current: &PartitionedResponse<F>,
        outgoing: Option<&PartitionedResponse<F>>,
        frames: usize,
    ) {
        let p = current.partition;
        // The position `frames` on and the partitions completed on the way, without overflow.
        let ahead = self.position + frames % p;
        let (blocks, position) = (frames / p + ahead / p, ahead % p);
        if self.silent {
            self.position = position;
            return;
        }
        // The direct head: the frames of silence that are still within its length.
        let len = self.ring.len();
        for _ in 0..frames.min(len) {
            self.ring_at = (self.ring_at + 1) % len;
            self.ring[self.ring_at] = F::ZERO;
        }
        if blocks == 0 {
            self.input[self.position..position].fill(F::ZERO);
        } else if self.capacity > 0 {
            // The partition being collected: its frames so far, then silence.
            self.input[self.position..p].fill(F::ZERO);
            self.run_block(front, current, outgoing);
            // The blocks after it are silent. The output block and the overlap are made by the
            // last two alone, so the ones before them only put zero spectra into the history.
            // Where the newest slot is matters to no sum once every slot is zero.
            let silent = blocks - 1;
            let skipped = silent.saturating_sub(2);
            let slots = self.capacity + 1;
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
                self.run_block(front, current, outgoing);
            }
            self.input[..p].fill(F::ZERO);
        }
        self.position = position;
    }

    /// Convolves `x` with the current response into `y` and, when there is an outgoing one, with it
    /// into `old`, as long as `x`.
    pub(crate) fn process(
        &mut self,
        front: usize,
        current: &PartitionedResponse<F>,
        outgoing: Option<&PartitionedResponse<F>>,
        x: &[F],
        y: &mut [F],
        old: &mut [F],
    ) {
        let p = current.partition;
        self.silent &= x.is_empty();
        let mut done = 0;
        while done < x.len() {
            let run = (p - self.position).min(x.len() - done);
            let (from, to) = (done..done + run, self.position..self.position + run);
            y[from.clone()].copy_from_slice(&self.sides[front].block[to.clone()]);
            if outgoing.is_some() {
                old[from.clone()].copy_from_slice(&self.sides[front ^ 1].block[to.clone()]);
            }
            self.input[to].copy_from_slice(&x[from.clone()]);
            if !self.ring.is_empty() {
                for n in from {
                    self.ring_at = (self.ring_at + 1) % self.ring.len();
                    self.ring[self.ring_at] = x[n];
                    direct(&self.ring, self.ring_at, &current.head, &mut y[n]);
                    if let Some(outgoing) = outgoing {
                        direct(&self.ring, self.ring_at, &outgoing.head, &mut old[n]);
                    }
                }
            }
            self.position += run;
            done += run;
            if self.position == p {
                if self.capacity > 0 {
                    self.run_block(front, current, outgoing);
                }
                self.position = 0;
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
/// `response_len + 2 * partition` frames of silence after it return the output to silence.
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
/// # The response is borrowed
///
/// A convolver keeps no response: every call that computes a block is given the one it is on, so a
/// caller that publishes responses to the audio thread lends one for the call and keeps the handle
/// elsewhere. The convolver knows which response it is on and refuses another.
///
/// # Swapping the response
///
/// [`fade_to`](Convolver::fade_to) moves a convolver to another response. The history of the input
/// blocks' spectra does not depend on the response, so the new one is given the whole input so far:
/// the output block being read and the overlap are re-formed from the history, and nothing is
/// replayed. Over the fade's `L` frames both convolutions run, one forward transform and two sums
/// and inverse transforms a block, and frame `k` of the fade is
///
/// ```text
/// y = y_old + (k + 1) / (L + 1) * (y_new - y_old)
/// ```
///
/// From frame `L` on the output is the new response's alone, bit for bit that of a convolver that
/// was on it from the start, and with `L = 0` that is so from the first frame. The fade is linear
/// in amplitude, not equal in power: the two outputs are convolutions of one input and are
/// correlated, two responses that are alike would swell by up to 3 dB under an equal-power law, and
/// a linear one stays between them, at most the larger in magnitude. So the output during a fade is
/// under a floor wherever both responses' outputs are, and the tail then is the longer of the two
/// [tails](PartitionedResponse::tail). Two unrelated reverbs dip by up to 3 dB in power mid-fade.
///
/// One fade runs at a time: another [`fade_to`](Convolver::fade_to) before it ends is refused. A
/// response of any length the [shape](ConvolverShape) has room for is taken; the partition and the
/// head cannot change.
///
/// # Splitting and allocation
///
/// Every frame goes through the same arithmetic in the same order whatever the length of the calls,
/// so the output does not depend on how the stream is cut into blocks (the transforms run at the
/// frame a partition completes, and the blocks' sums are in a fixed order). Everything is allocated
/// when the state is built; [`process`](Convolver::process), [`fade_to`](Convolver::fade_to) and
/// [`advance`](Convolver::advance) allocate and free nothing. A transform costs
/// its time in the call that completes a partition, so a block as long as `P` carries one forward
/// and one inverse transform and the sum over every partition. The call that completes a partition
/// is several times slower than the rest (the `convolver` bench's `longest_call_64_frames_ir_240000` case measures
/// the longest call); the work is not spread over the calls of a partition.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{Convolver, PartitionedResponse};
/// use tutti_units::{SampleRate, Samples};
///
/// // An echo: the response is a 1 at frame 0 and a 0.5 at frame 5.
/// let impulse_response = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.5];
/// let response = PartitionedResponse::zero_latency(&Planes::mono(&impulse_response), SampleRate::HZ_48000, Samples::new(4)).unwrap();
/// let mut convolver = Convolver::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &response).unwrap();
///
/// let mut input = [0.0f32; 8];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 8];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// convolver.process(&response, &mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-6 && (output[5] - 0.5).abs() < 1e-6);
///
/// // Fade to a delta over 16 frames: the convolver is given both while it lasts.
/// let dry = PartitionedResponse::zero_latency(&Planes::mono(&[1.0f32]), SampleRate::HZ_48000, Samples::new(4)).unwrap();
/// convolver.fade_to(&dry, Samples::new(16)).unwrap();
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// convolver.process((&response, &dry), &mut block).unwrap();
/// assert!(convolver.is_fading());
/// ```
#[derive(Clone)]
pub struct Convolver<F: Float + FftFloat> {
    shape: ConvolverShape,
    follow: ResponseState,
    channels: Box<[ChannelState<F>]>,
}

impl<F: Float + FftFloat> fmt::Debug for Convolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Convolver")
            .field("shape", &self.shape)
            .field("follow", &self.follow)
            .field("width", &self.channels.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> Convolver<F> {
    /// A silent convolver of `width` channels running at `rate`, on `response`, with room for no
    /// longer one. This allocates; build it while setting up, not in the audio callback.
    ///
    /// # Errors
    ///
    /// [`ResponseRefused::Rate`] for a response made at another rate.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        response: &PartitionedResponse<F>,
    ) -> Result<Self, ResponseRefused> {
        Self::with_longest(width, rate, response, response.len())
    }

    /// As [`new`](Self::new), with room for a response of `longest` frames: the input's history is
    /// kept that far back, so that [`fade_to`](Self::fade_to) can take a response longer than this
    /// one. A `longest` under the response's own length is the response's.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_longest(
        width: ChannelCount,
        rate: SampleRate,
        response: &PartitionedResponse<F>,
        longest: Samples,
    ) -> Result<Self, ResponseRefused> {
        let mut shape = ConvolverShape {
            rate,
            inputs: ChannelCount::MONO,
            outputs: ChannelCount::MONO,
            partition: response.partition,
            zero_latency: response.is_zero_latency(),
            partitions: response.count,
        };
        shape.partitions = shape.partitions_of(longest.get()).max(response.count);
        shape.admits(response)?;
        Ok(Self {
            shape,
            follow: ResponseState::new(response.id),
            channels: (0..width.count())
                .map(|_| ChannelState::new(response, shape.partitions))
                .collect(),
        })
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.channels.len())
    }

    /// What the convolver's buffers are sized for.
    #[must_use]
    pub fn shape(&self) -> ConvolverShape {
        self.shape
    }

    /// Whether `response` is the one the convolver is on: the last it was built over or faded to.
    #[must_use]
    pub fn is_on(&self, response: &PartitionedResponse<F>) -> bool {
        self.follow.is_on(response.id)
    }

    /// Whether a fade is under way, so that calls need the outgoing response too.
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.follow.fade.is_some()
    }

    /// Moves to `response`: the output goes from the old response's to the new one's over the next
    /// `frames` frames (see "Swapping the response" on [`Convolver`]), and from there on is the
    /// convolution of the whole input so far with `response`. `frames` of zero moves at once. The
    /// response the convolver is already on changes nothing, fading or not.
    ///
    /// Until the fade ends, [`process`](Self::process) and [`advance`](Self::advance) are given
    /// both, as `(outgoing, current)`.
    ///
    /// # Errors
    ///
    /// [`ResponseRefused::Fading`] while a fade is under way, and otherwise what
    /// [`ConvolverShape::admits`] refuses. Nothing changes then.
    ///
    /// # Real-time
    ///
    /// Allocates and frees nothing. It costs two sums over the new response's partitions and two
    /// inverse transforms a channel, in this call.
    pub fn fade_to(
        &mut self,
        response: &PartitionedResponse<F>,
        frames: Samples,
    ) -> Result<(), ResponseRefused> {
        if self.follow.is_on(response.id) {
            return Ok(());
        }
        if self.follow.fade.is_some() {
            return Err(ResponseRefused::Fading);
        }
        self.shape.admits(response)?;
        self.follow.fade_to(response.id, frames.get());
        for channel in &mut self.channels {
            channel.rebuild(self.follow.front, response);
        }
        Ok(())
    }

    /// Silences every channel: the input, the spectra of the blocks, the overlap and the direct
    /// head. A fade under way ends, for there is nothing left to fade: the convolver is on the
    /// response it was fading to. The position in the partition stays, counted from the build, so
    /// that the blocks of the sound that comes back fall where a run of silence puts them.
    /// [`advance`](Self::advance) moves that position over frames that are not processed.
    pub fn reset(&mut self) {
        self.follow.fade = None;
        for channel in &mut self.channels {
            channel.reset();
        }
    }

    /// Moves every channel on by `frames` frames of silence without reading a block or writing one:
    /// after it the convolver is, for every output that follows and every
    /// [fade](Self::fade_to), bit for bit the one that ran the silence. The position in the
    /// partition moves with the rest, so the next transform falls on the same frame, and a fade
    /// under way moves on and ends as it would have.
    ///
    /// It asks nothing of the state: a convolver with sound still ringing loses the frames of the
    /// ring that fall in those `frames`, and keeps the rest.
    ///
    /// # Errors
    ///
    /// [`ConvolveError`] when `responses` are not the ones the convolver is on. Nothing moves then.
    ///
    /// # Real-time
    ///
    /// Allocates nothing, and its cost does not grow with `frames`. For a convolver not processed
    /// since it was built or [reset](Self::reset) it moves a counter per channel. Otherwise it does,
    /// per channel, at most three partitions' worth of the work of [`process`](Self::process) (a
    /// transform, the sum over every partition and an inverse transform for each response read) and
    /// clears at most the history of spectra and the direct head.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{Convolver, PartitionedResponse};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let impulse_response = [1.0f32; 100];
    /// let response = PartitionedResponse::new(&Planes::mono(&impulse_response), SampleRate::HZ_48000, Samples::new(8)).unwrap();
    /// let mut convolver = Convolver::<f32>::new(ChannelCount::STEREO, SampleRate::HZ_48000, &response).unwrap();
    /// convolver.reset();
    /// // A node that skipped a second of silence moves on by it.
    /// convolver.advance(&response, Samples::new(48_000)).unwrap();
    /// ```
    pub fn advance<'a>(
        &mut self,
        responses: impl Into<Responses<'a, PartitionedResponse<F>>>,
        frames: Samples,
    ) -> Result<(), ConvolveError> {
        let Responses { outgoing, current } = responses.into();
        self.follow
            .check(current.id, outgoing.map(|response| response.id))?;
        // A fade that ends inside the silence leaves nothing of the outgoing response to compute.
        self.follow.advance(frames.get());
        let outgoing = outgoing.filter(|_| self.follow.fade.is_some());
        for channel in &mut self.channels {
            channel.advance(self.follow.front, current, outgoing, frames.get());
        }
        Ok(())
    }

    /// The processing latency: the partition, or none for a
    /// [zero-latency](PartitionedResponse::zero_latency) response.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.shape.latency()
    }

    /// Convolves channel `c` of the block's input into channel `c` of its output. This does not
    /// allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`ConvolveError::Block`] when the block's input or output is not the convolver's width, and
    /// the other [`ConvolveError`]s when `responses` are not the ones the convolver is on. Nothing
    /// is processed then.
    pub fn process<'a>(
        &mut self,
        responses: impl Into<Responses<'a, PartitionedResponse<F>>>,
        block: &mut Block<'_, F>,
    ) -> Result<(), ConvolveError> {
        let Responses { outgoing, current } = responses.into();
        let width = self.width();
        block.check_channels(width, width)?;
        self.follow
            .check(current.id, outgoing.map(|response| response.id))?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let front = self.follow.front;
        let mut at = 0;
        let mut old = [F::ZERO; CHUNK];
        while at < frames {
            let Some(fade) = self.follow.fade else { break };
            let n = CHUNK.min(frames - at).min(fade.remaining());
            for (c, channel) in self.channels.iter_mut().enumerate() {
                let x = &input.plane(c)[at..at + n];
                let y = &mut output.plane_mut(c)[at..at + n];
                channel.process(front, current, outgoing, x, y, &mut old[..n]);
                fade.mix(&old[..n], y);
            }
            self.follow.advance(n);
            at += n;
        }
        if at < frames {
            for (c, channel) in self.channels.iter_mut().enumerate() {
                let y = &mut output.plane_mut(c)[at..];
                channel.process(front, current, None, &input.plane(c)[at..], y, &mut []);
            }
        }
        Ok(())
    }
}

// Shared between threads through an `Arc`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<PartitionedResponse<f32>>();
    send_sync::<PartitionedResponse<f64>>();
};

#[cfg(test)]
mod tests;
