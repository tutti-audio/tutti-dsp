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
use crate::direct::{Line, convolve};
use crate::mass::Mass;
use crate::swap::{
    ConvolveError, ConvolverShape, ResponseRefused, ResponseState, Responses, next_id,
};

/// The frames a fading call is cut into: the size of the scratch for the outgoing response's
/// output.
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
    /// A partition longer than [`MAX_PARTITION`].
    #[error("a partition of {partition} frames is longer than the {max} supported")]
    PartitionTooLong {
        /// The partition asked for.
        partition: Samples,
        /// The longest partition, [`MAX_PARTITION`].
        max: Samples,
    },
    /// A tap that is NaN or infinite, which would make every output NaN.
    #[error("tap {frame} of the impulse response is not finite")]
    NotFinite {
        /// The first such tap.
        frame: usize,
    },
    /// Taps so large that their transform overflows.
    #[error("the impulse response is too large to transform")]
    Overflow,
}

/// The longest partition a [`PartitionedResponse`] takes, in frames: 2^20.
///
/// Its transform has 2^21 points.
pub const MAX_PARTITION: usize = 1 << 20;

/// An impulse response made ready for fast convolution: cut into equal pieces and transformed once.
///
/// An *impulse response* is what a room, a cabinet or a filter gives back for a single click.
/// Convolving a signal with it puts the signal through that room. Build this while setting up, then
/// hand it to a [`Convolver`] for each block.
///
/// The *partition* is the length of each piece. A shorter one means less delay and more work.
///
/// The response is never changed after it is built, so any number of convolvers can read one. A
/// convolver at another sample rate refuses it, because nothing here resamples.
///
/// # Examples
///
/// ```
/// use tutti_buffers::Planes;
/// use tutti_dsp_fir::PartitionedResponse;
/// use tutti_units::{SampleRate, Samples};
///
/// let click_and_echo = [1.0f32, 0.0, 0.5];
/// let response = PartitionedResponse::<f32>::new(
///     &Planes::mono(&click_and_echo),
///     SampleRate::HZ_48000,
///     Samples::new(4),
/// )
/// .unwrap();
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
    /// Creates the response of one channel of taps made at `rate`, in pieces of `partition` frames.
    ///
    /// A convolver over it delays its output by `partition` frames;
    /// [`zero_latency`](Self::zero_latency) removes that delay. This allocates, so call it while
    /// setting up.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedResponseError`]:
    ///
    /// - [`NotMono`](PartitionedResponseError::NotMono) if there is more than one channel.
    /// - [`EmptyResponse`](PartitionedResponseError::EmptyResponse) if there are no frames.
    /// - [`EmptyPartition`](PartitionedResponseError::EmptyPartition) if `partition` is 0.
    /// - [`PartitionTooLong`](PartitionedResponseError::PartitionTooLong) if it is over
    ///   [`MAX_PARTITION`].
    /// - [`NotFinite`](PartitionedResponseError::NotFinite) if a tap is NaN or infinite.
    /// - [`Overflow`](PartitionedResponseError::Overflow) if the transform of the taps overflows.
    ///
    /// See [`PartitionedResponse`] for an example.
    pub fn new<S: Sample>(
        impulse_response: &Planes<'_, S>,
        rate: SampleRate,
        partition: Samples,
    ) -> Result<Self, PartitionedResponseError> {
        Self::split(impulse_response, rate, partition, false)
    }

    /// Creates a response whose convolution has no delay.
    ///
    /// The first `partition` taps run as a plain FIR filter. That costs `partition` multiply-adds a
    /// frame, fewer for a shorter response.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`new`](Self::new).
    ///
    /// See [`Convolver`] for an example.
    pub fn zero_latency<S: Sample>(
        impulse_response: &Planes<'_, S>,
        rate: SampleRate,
        partition: Samples,
    ) -> Result<Self, PartitionedResponseError> {
        // The head (the first `P` taps) runs as a direct-form FIR, one output a frame with no
        // wait. The taps from `P` on are a response of their own whose convolution has latency `P`,
        // and a response starting `P` taps late is exactly that delay, so the partitioned output at
        // frame `n` is the tail's contribution to the full convolution at frame `n`. The two are
        // summed and the latency is 0.
        // The head (the first `P` taps) runs as a direct-form FIR, one output a frame with no
        // wait. The taps from `P` on are a response of their own whose convolution has latency `P`,
        // and a response starting `P` taps late is exactly that delay, so the partitioned output at
        // frame `n` is the tail's contribution to the full convolution at frame `n`. The two are
        // summed and the latency is 0.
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

    /// Returns the sample rate the taps were made at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Returns the number of frames of the response.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.response_len)
    }

    /// Returns the partition, which is the latency unless the response is zero-latency.
    #[must_use]
    pub fn partition(&self) -> Samples {
        Samples::new(self.partition)
    }

    /// Returns whether the first partition runs as a plain filter, so there is no latency.
    #[must_use]
    pub fn is_zero_latency(&self) -> bool {
        !self.head.is_empty()
    }

    /// Returns the number of partitions covered by the transforms.
    pub(crate) fn partitions(&self) -> usize {
        self.count
    }

    /// Returns the delay of a convolver over this response: the partition, or none for a
    /// [zero-latency](Self::zero_latency) one.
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

    /// Returns how long the output still sounds after the input stops, down to `floor`.
    ///
    /// `floor` is in decibels relative to the input's peak. The figure includes the
    /// [latency](Self::latency), and every frame past it is under the floor for every input. It
    /// does not allocate.
    ///
    /// It bounds the exact convolution, and errs long for a response whose taps add up to less than 1. The
    /// rounding of the transforms, far below any floor in use, ends `len + 2 × partition` frames after the
    /// input.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::Planes;
    /// use tutti_dsp_fir::PartitionedResponse;
    /// use tutti_units::{Db, SampleRate, Samples, Tail};
    ///
    /// // A click and an echo 5 frames later: after the input stops, the echo is still to come.
    /// let echo = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.5];
    /// let response = PartitionedResponse::<f32>::zero_latency(
    ///     &Planes::mono(&echo),
    ///     SampleRate::HZ_48000,
    ///     Samples::new(4),
    /// )
    /// .unwrap();
    /// assert_eq!(response.tail(Db::new(-60.0)), Tail::Finite(Samples::new(5)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // With `S(k) = sum_{m >= k} |h[m]|`, `n` is the first `k` with `S(k) <= floor * min(1, S(0))`,
        // and the tail is `latency + n - 1`. Proof: let `|x| <= X` and `x[m] = 0` from frame `T` on.
        // The convolution `j >= 0` frames after the last input is
        // `y[T-1+j] = sum_{m >= j} h[m] x[T-1+j-m]`, at most `X S(j)` in magnitude, `S` never rises,
        // and a latent convolver writes it `latency` frames later. So every frame from
        // `T + latency + n - 1` on is at most `X S(n) <= floor * X`. The input of the signs of `h`
        // reversed reaches the bound, so the tail is exact when `S(0) >= 1`. A response whose whole
        // mass is under 1 is cut at `floor` of that mass, not of the input, which errs long.
        //
        // The sums are made when the response is built, so this is a binary search.
        // With `S(k) = sum_{m >= k} |h[m]|`, `n` is the first `k` with `S(k) <= floor * min(1, S(0))`,
        // and the tail is `latency + n - 1`. Proof: let `|x| <= X` and `x[m] = 0` from frame `T` on.
        // The convolution `j >= 0` frames after the last input is
        // `y[T-1+j] = sum_{m >= j} h[m] x[T-1+j-m]`, at most `X S(j)` in magnitude, `S` never rises,
        // and a latent convolver writes it `latency` frames later. So every frame from
        // `T + latency + n - 1` on is at most `X S(n) <= floor * X`. The input of the signs of `h`
        // reversed reaches the bound, so the tail is exact when `S(0) >= 1`. A response whose whole
        // mass is under 1 is cut at `floor` of that mass, not of the input, which errs long.
        //
        // The sums are made when the response is built, so this is a binary search.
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
    /// The input of the direct head, with the partition's frames before it; none with latency.
    head: Option<Line<F>>,
    /// Whether no frame has been processed since the state was made or reset: everything a frame
    /// reads is zero, so silence moves the position alone.
    silent: bool,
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
            head: like.is_zero_latency().then(|| Line::new(p - 1, p)),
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
        if let Some(head) = &mut self.head {
            head.clear();
        }
        self.silent = true;
    }

    /// The sum `sum_j H_j X_(newest + back + j)` over the partitions into `sum`: the products of
    /// the blocks `back` before the newest.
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
        // The direct head takes the silence too.
        if let Some(head) = &mut self.head {
            head.skip(frames);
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
            if let Some(head) = &mut self.head {
                let line = head.push(&x[from.clone()]);
                let add = |y: &mut F, sum| *y += sum;
                convolve(&current.head, line, &mut y[from.clone()], add);
                if let Some(outgoing) = outgoing {
                    convolve(&outgoing.head, line, &mut old[from], add);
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

/// Puts every channel of a signal through one impulse response: a reverb, a cabinet, a long filter.
///
/// Use it for responses of thousands of taps, where [`FirFilter`](crate::FirFilter) would cost a
/// multiply per tap on every frame. This one works on the spectrum of a block at a time.
///
/// The output is the convolution, late by [`latency`](Self::latency) frames: the partition, or none
/// for a [zero-latency](PartitionedResponse::zero_latency) response.
///
/// # Examples
///
/// A response of a click and a quieter echo 5 frames later, then a fade to the dry signal:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{Convolver, PartitionedResponse};
/// use tutti_units::{SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let room = |taps: &[f32]| {
///     PartitionedResponse::zero_latency(&Planes::mono(taps), rate, Samples::new(4)).unwrap()
/// };
/// let echo = room(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.5]);
/// let mut convolver = Convolver::<f32>::new(ChannelCount::MONO, rate, &echo).unwrap();
///
/// let mut input = [0.0f32; 8];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 8];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// convolver.process(&echo, &mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-6 && (output[5] - 0.5).abs() < 1e-6);
///
/// // While it fades, the convolver is given both responses.
/// let dry = room(&[1.0]);
/// convolver.fade_to(&dry, Samples::new(16)).unwrap();
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// convolver.process((&echo, &dry), &mut block).unwrap();
/// assert!(convolver.is_fading());
/// ```
///
/// # The response is borrowed
///
/// A convolver does not keep the response. Every call is given the one it is on, and another one is
/// refused. So you can own the responses wherever you like and lend them to the audio thread.
///
/// # Changing the response
///
/// [`fade_to`](Self::fade_to) moves to another response without a click. The new one is given the
/// whole input so far, so its echoes of earlier sound are there at once.
///
/// Over the `L` frames of the fade both run, and frame `k` is
/// `y = y_old + (k + 1) / (L + 1) × (y_new − y_old)`. After the fade, the output is bit for bit
/// that of a convolver that had the new response from the start.
///
/// The fade is linear, so the output is never louder than the louder of the two. The tail during a
/// fade is the longer of the two [tails](PartitionedResponse::tail). Two unrelated reverbs dip by
/// up to 3 dB in power halfway.
///
/// One fade runs at a time. The new response may be any length the [shape](ConvolverShape) has room
/// for, but its partition and latency must match.
///
/// # Blocks and bad input
///
/// The output does not depend on how you cut the stream into blocks.
///
/// A NaN or an infinity in the input does not stick. After `len + 2 × partition` frames of silence
/// the output is silent again.
///
/// # Real-time use
///
/// [`new`](Self::new) allocates everything; [`process`](Self::process), [`fade_to`](Self::fade_to)
/// and [`advance`](Self::advance) allocate and free nothing.
///
/// The work is not even. The call that completes a partition does the transforms, and is several
/// times slower than the others. The `convolver` benchmark's `longest_call_64_frames_ir_240000`
/// case measures it.
///
/// # Algorithm
///
/// This is uniformly partitioned overlap-add convolution. Each piece `h_j` of `P` taps is padded to
/// `2P` points and transformed once, into `H_j`. Each block of `P` input frames gives `X_n`.
///
/// The output block is the inverse transform of `Σⱼ H_j X_(n−j)`, its first half added to the
/// second half of the previous block's. So it is `P` frames late.
///
/// See Julius O. Smith, *Spectral Audio Signal Processing*, "Convolving with Long Signals"; Wefers,
/// *Partitioned Convolution Algorithms for Real-Time Auralization*, 2015; and, for the zero-latency
/// split, Gardner, "Efficient Convolution without Input-Output Delay", 1995.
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
    /// Creates a silent convolver of `width` channels at `rate`, on `response`.
    ///
    /// It has no room for a longer response; see [`with_longest`](Self::with_longest). This
    /// allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseRefused::Rate`] if the response was made at another rate.
    ///
    /// See [`Convolver`] for an example.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        response: &PartitionedResponse<F>,
    ) -> Result<Self, ResponseRefused> {
        Self::with_longest(width, rate, response, response.len())
    }

    /// Creates a convolver that can later [`fade_to`](Self::fade_to) responses of up to `longest`
    /// frames.
    ///
    /// A `longest` under the length of `response` counts as that length.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`new`](Self::new).
    ///
    /// See [`ConvolverShape`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.channels.len())
    }

    /// Returns what the convolver has room for.
    #[must_use]
    pub fn shape(&self) -> ConvolverShape {
        self.shape
    }

    /// Returns whether `response` is the one the convolver is on: the last it was built over or
    /// faded to.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{Convolver, PartitionedResponse};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let make = || PartitionedResponse::<f32>::new(&Planes::mono(&[1.0f32]), rate, Samples::new(8)).unwrap();
    /// let (first, second) = (make(), make());
    /// let convolver = Convolver::new(ChannelCount::MONO, rate, &first).unwrap();
    /// assert!(convolver.is_on(&first));
    /// // Equal taps, but another response.
    /// assert!(!convolver.is_on(&second));
    /// ```
    #[must_use]
    pub fn is_on(&self, response: &PartitionedResponse<F>) -> bool {
        self.follow.is_on(response.id)
    }

    /// Returns whether a fade is under way, so that calls need the outgoing response too.
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.follow.fade.is_some()
    }

    /// Moves to `response` over the next `frames` frames.
    ///
    /// Until the fade ends, give [`process`](Self::process) and [`advance`](Self::advance) both
    /// responses, as `(outgoing, current)`. A `frames` of 0 moves at once. Fading to the response
    /// it is already on changes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseRefused::Fading`] while a fade is under way, and otherwise what
    /// [`ConvolverShape::admits`] refuses. Nothing changes then.
    ///
    /// # Real-time use
    ///
    /// It does not allocate or free. This call does two sums over the new response's pieces and two
    /// inverse transforms per channel.
    ///
    /// See [`Convolver`] for an example.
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

    /// Silences every channel, and ends a fade on the response being faded to.
    ///
    /// The position within the partition is kept, counted from when the convolver was built.
    pub fn reset(&mut self) {
        self.follow.fade = None;
        for channel in &mut self.channels {
            channel.reset();
        }
    }

    /// Moves on by `frames` frames of silence without reading or writing a block.
    ///
    /// Use it for a part of a graph that was skipped. Afterwards the convolver behaves, bit for
    /// bit, as one that processed the silence, fades included. Sound still ringing loses those
    /// frames.
    ///
    /// # Errors
    ///
    /// Returns [`ConvolveError`] if `responses` are not the ones the convolver is on. Nothing moves
    /// then.
    ///
    /// # Real-time use
    ///
    /// It does not allocate, and its cost does not grow with `frames`. At most it does three
    /// partitions' worth of [`process`](Self::process) per channel. Straight after building or
    /// [`reset`](Self::reset) it only moves a counter.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{Convolver, PartitionedResponse};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let taps = [1.0f32; 100];
    /// let rate = SampleRate::HZ_48000;
    /// let response = PartitionedResponse::new(&Planes::mono(&taps), rate, Samples::new(8)).unwrap();
    /// let mut convolver = Convolver::<f32>::new(ChannelCount::STEREO, rate, &response).unwrap();
    /// // One second was skipped.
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

    /// Returns the delay: the partition, or none for a
    /// [zero-latency](PartitionedResponse::zero_latency) response.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.shape.latency()
    }

    /// Convolves each channel of the block's input into the same channel of its output.
    ///
    /// It does not allocate, so call it from the audio callback.
    ///
    /// # Errors
    ///
    /// Returns [`ConvolveError::Block`] if the block does not have the convolver's channels, and
    /// another [`ConvolveError`] if `responses` are not the ones it is on. Nothing is processed
    /// then.
    ///
    /// See [`Convolver`] for an example.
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
