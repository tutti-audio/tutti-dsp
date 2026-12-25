use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use tutti_buffers::{Block, ChannelCount, Float};
use tutti_units::{Db, Latency, SampleRate, Samples, Tail};

use crate::convolver::{CHUNK, ChannelState};
use crate::mass::Mass;
use crate::swap::{
    ConvolveError, ConvolverShape, ResponseRefused, ResponseState, Responses, next_id,
};
use crate::{FftFloat, PartitionedResponse};

/// Responses that cannot be a matrix of convolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixResponseError {
    /// No input or no output channel.
    #[error("a matrix of responses needs at least one input and one output channel")]
    NoChannels,
    /// The responses are not `inputs * outputs` many.
    #[error("a {inputs}-in {outputs}-out matrix needs {expected} responses, not {found}")]
    PathCount {
        /// The input channels.
        inputs: usize,
        /// The output channels.
        outputs: usize,
        /// The paths of a matrix of that shape.
        expected: usize,
        /// The responses given.
        found: usize,
    },
    /// A path whose rate, partition or latency differs from the first's, so its output would not
    /// line up with the others' in the sum.
    #[error("the response of path {path} has another rate, partition or latency than the first")]
    PathShape {
        /// The path, input-major.
        path: usize,
    },
}

/// An impulse response for each (input, output) path of a matrix of convolutions, which a
/// [`MatrixConvolver`] borrows for each call. A 2 by 2 matrix is true stereo, an `(order + 1)²` by 2
/// matrix is the spherical-harmonic responses that decode an ambisonic signal to the ears, and a
/// diagonal matrix is a response per channel.
///
/// The paths of one matrix have one rate, one partition and one latency (all
/// [zero latency](PartitionedResponse::zero_latency), or none), or their outputs would be summed out
/// of line. Their lengths are their own.
#[derive(Clone, Debug)]
pub struct MatrixResponse<F: Float + FftFloat> {
    id: usize,
    inputs: ChannelCount,
    outputs: ChannelCount,
    /// Input-major: path `(i, o)` is `paths[i * outputs + o]`.
    paths: Box<[Arc<PartitionedResponse<F>>]>,
    /// The mass of each output: the sum over its paths.
    mass: Box<[Mass]>,
}

impl<F: Float + FftFloat> MatrixResponse<F> {
    /// The matrix of `responses`, input-major: the response of the path from input `i` to output `o`
    /// is `responses[i * outputs + o]`. The transformed responses are shared, not copied. This
    /// allocates; build it while setting up.
    ///
    /// # Errors
    ///
    /// [`MatrixResponseError::NoChannels`] for no input or no output,
    /// [`MatrixResponseError::PathCount`] when the responses are not `inputs * outputs` many, and
    /// [`MatrixResponseError::PathShape`] for a path whose rate, partition or latency is not the
    /// first's.
    pub fn new(
        inputs: ChannelCount,
        outputs: ChannelCount,
        responses: &[Arc<PartitionedResponse<F>>],
    ) -> Result<Self, MatrixResponseError> {
        let (rows, columns) = (inputs.count(), outputs.count());
        if rows == 0 || columns == 0 {
            return Err(MatrixResponseError::NoChannels);
        }
        if responses.len() != rows * columns {
            return Err(MatrixResponseError::PathCount {
                inputs: rows,
                outputs: columns,
                expected: rows * columns,
                found: responses.len(),
            });
        }
        let shape = |r: &PartitionedResponse<F>| (r.sample_rate(), r.partition(), r.latency());
        if let Some(path) = responses
            .iter()
            .position(|r| shape(r) != shape(&responses[0]))
        {
            return Err(MatrixResponseError::PathShape { path });
        }
        let mass = (0..columns)
            .map(|o| {
                let paths = responses.iter().skip(o).step_by(columns);
                Mass::sum(paths.map(|response| &response.mass))
            })
            .collect();
        Ok(Self {
            id: next_id(),
            inputs,
            outputs,
            paths: responses.into(),
            mass,
        })
    }

    /// The input channels.
    #[must_use]
    pub fn inputs(&self) -> ChannelCount {
        self.inputs
    }

    /// The output channels.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        self.outputs
    }

    /// The sample rate the taps were made at, which every path has.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.paths[0].sample_rate()
    }

    /// The partition, which every path has.
    #[must_use]
    pub fn partition(&self) -> Samples {
        self.paths[0].partition()
    }

    /// The latency, which every path has.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.paths[0].latency()
    }

    /// The frames of the longest path.
    #[must_use]
    pub fn len(&self) -> Samples {
        self.longest().len()
    }

    /// Whether the matrix has no frames: never.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    fn longest(&self) -> &PartitionedResponse<F> {
        self.paths
            .iter()
            .fold(&self.paths[0], |a, b| if b.len() > a.len() { b } else { a })
    }

    /// The tail to `floor` under the input's peak, the latency included, for every input: the
    /// longest of the outputs'.
    ///
    /// The paths into one output add, and each input may be the worst for its own path at once. So
    /// an output's `S(k)` is the sum of its paths' (`S(k) = Σ_i Σ_{m ≥ k} |h_i[m]|`), and the
    /// bound of [`PartitionedResponse::tail`] holds for that sum: the longest path's own tail can
    /// be short.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let latency = self.latency();
        self.mass
            .iter()
            .map(|mass| mass.tail(latency, floor))
            .fold(Tail::None, Tail::max)
    }
}

/// A matrix of convolutions: `inputs` channels in, `outputs` channels out, over the impulse
/// responses of a [`MatrixResponse`]. Output `o` is the sum over inputs `i` of input `i` convolved
/// with the response of path `(i, o)`, in ascending `i`.
///
/// Every path runs as a channel of a [`Convolver`](crate::Convolver) does, so the partitioning, the
/// FFT, the bit for bit independence from the cut of the stream and the [fade](Self::fade_to) from
/// one matrix of responses to another are the convolver's. During a fade the outputs of the two
/// matrices are each summed and then mixed. Everything is allocated in [`new`](Self::new).
///
/// # Examples
///
/// True stereo: the left input reaches the right output through an echo.
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{MatrixConvolver, MatrixResponse, PartitionedResponse};
/// use tutti_units::{SampleRate, Samples};
///
/// let path = |taps: &[f32]| {
///     Arc::new(PartitionedResponse::<f32>::zero_latency(&Planes::mono(taps), SampleRate::HZ_48000, Samples::new(8)).unwrap())
/// };
/// // Input-major: [LL, LR, RL, RR].
/// let response = MatrixResponse::new(
///     ChannelCount::STEREO,
///     ChannelCount::STEREO,
///     &[path(&[1.0]), path(&[0.0, 0.0, 0.5]), path(&[0.0]), path(&[1.0])],
/// )
/// .unwrap();
/// let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
///
/// let mut input = [0.0f32; 2 * 8]; // left: an impulse, right: silence
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// matrix.process(&response, &mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-6); // left out: the left impulse
/// assert!((output[8 + 2] - 0.5).abs() < 1e-6); // right out: the echo, two frames late
/// ```
#[derive(Clone, Debug)]
pub struct MatrixConvolver<F: Float + FftFloat> {
    shape: ConvolverShape,
    follow: ResponseState,
    /// Input-major, as the response's paths.
    paths: Box<[Path<F>]>,
}

#[derive(Clone)]
struct Path<F: Float + FftFloat>(ChannelState<F>);

impl<F: Float + FftFloat> core::fmt::Debug for Path<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Path").finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> MatrixConvolver<F> {
    /// A silent matrix running at `rate`, on `response`, with room for no longer one. This
    /// allocates; build it while setting up, not in the audio callback.
    ///
    /// # Errors
    ///
    /// [`ResponseRefused::Rate`] for responses made at another rate.
    pub fn new(rate: SampleRate, response: &MatrixResponse<F>) -> Result<Self, ResponseRefused> {
        Self::with_longest(rate, response, response.len())
    }

    /// As [`new`](Self::new), with room for paths of `longest` frames, so that
    /// [`fade_to`](Self::fade_to) can take longer ones. A `longest` under the response's own is the
    /// response's.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_longest(
        rate: SampleRate,
        response: &MatrixResponse<F>,
        longest: Samples,
    ) -> Result<Self, ResponseRefused> {
        let like = response.longest();
        let mut shape = ConvolverShape {
            rate,
            inputs: response.inputs,
            outputs: response.outputs,
            partition: like.partition().get(),
            zero_latency: like.is_zero_latency(),
            partitions: like.partitions(),
        };
        shape.partitions = shape.partitions_of(longest.get()).max(like.partitions());
        shape.admits_matrix(response)?;
        let paths: Vec<Path<F>> = response
            .paths
            .iter()
            .map(|_| Path(ChannelState::new(like, shape.partitions)))
            .collect();
        Ok(Self {
            shape,
            follow: ResponseState::new(response.id),
            paths: paths.into_boxed_slice(),
        })
    }

    /// The input channels.
    #[must_use]
    pub fn inputs(&self) -> ChannelCount {
        self.shape.inputs
    }

    /// The output channels.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        self.shape.outputs
    }

    /// What the convolver's buffers are sized for.
    #[must_use]
    pub fn shape(&self) -> ConvolverShape {
        self.shape
    }

    /// Whether `response` is the one the convolver is on.
    #[must_use]
    pub fn is_on(&self, response: &MatrixResponse<F>) -> bool {
        self.follow.is_on(response.id)
    }

    /// Whether a fade is under way, so that calls need the outgoing response too.
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.follow.fade.is_some()
    }

    /// Moves every path to `response` over `frames` frames, as
    /// [`Convolver::fade_to`](crate::Convolver::fade_to) does.
    ///
    /// # Errors
    ///
    /// [`ResponseRefused::Fading`] while a fade is under way, and otherwise what
    /// [`ConvolverShape::admits_matrix`] refuses. Nothing changes then.
    ///
    /// # Real-time
    ///
    /// Allocates and frees nothing. It costs two sums over the new response's partitions and two
    /// inverse transforms a path, in this call.
    pub fn fade_to(
        &mut self,
        response: &MatrixResponse<F>,
        frames: Samples,
    ) -> Result<(), ResponseRefused> {
        if self.follow.is_on(response.id) {
            return Ok(());
        }
        if self.follow.fade.is_some() {
            return Err(ResponseRefused::Fading);
        }
        self.shape.admits_matrix(response)?;
        self.follow.fade_to(response.id, frames.get());
        for (path, response) in self.paths.iter_mut().zip(&response.paths) {
            path.0.rebuild(self.follow.front, response);
        }
        Ok(())
    }

    /// Silences every path and ends a fade, as [`Convolver::reset`](crate::Convolver::reset) does.
    pub fn reset(&mut self) {
        self.follow.fade = None;
        for path in &mut self.paths {
            path.0.reset();
        }
    }

    /// Moves every path on by `frames` frames of silence, as
    /// [`Convolver::advance`](crate::Convolver::advance) does: bit for bit the matrix that ran the
    /// silence, a fade included, at a cost that does not grow with `frames`. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ConvolveError`] when `responses` are not the ones the convolver is on. Nothing moves then.
    pub fn advance<'a>(
        &mut self,
        responses: impl Into<Responses<'a, MatrixResponse<F>>>,
        frames: Samples,
    ) -> Result<(), ConvolveError> {
        let Responses { outgoing, current } = responses.into();
        self.follow
            .check(current.id, outgoing.map(|response| response.id))?;
        self.follow.advance(frames.get());
        let outgoing = outgoing.filter(|_| self.follow.fade.is_some());
        for (i, path) in self.paths.iter_mut().enumerate() {
            path.0.advance(
                self.follow.front,
                &current.paths[i],
                outgoing.map(|response| &*response.paths[i]),
                frames.get(),
            );
        }
        Ok(())
    }

    /// The processing latency, which every path has: the partition, or none for a zero-latency matrix.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.shape.latency()
    }

    /// Convolves the block: output channel `o` is the sum over input channels `i` of input `i`
    /// through path `(i, o)`, summed in ascending `i`. This does not allocate,
    /// so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`ConvolveError::Block`] when the block's input is not the matrix's inputs wide or its output
    /// its outputs, and the other [`ConvolveError`]s when `responses` are not the ones the
    /// convolver is on. Nothing is processed then.
    pub fn process<'a>(
        &mut self,
        responses: impl Into<Responses<'a, MatrixResponse<F>>>,
        block: &mut Block<'_, F>,
    ) -> Result<(), ConvolveError> {
        let Responses { outgoing, current } = responses.into();
        block.check_channels(self.shape.inputs, self.shape.outputs)?;
        self.follow
            .check(current.id, outgoing.map(|response| response.id))?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let columns = self.shape.outputs.count();
        let front = self.follow.front;
        // The sum of the current response's paths and of the outgoing one's, and one path of each.
        let mut sum = [F::ZERO; CHUNK];
        let mut sum_old = [F::ZERO; CHUNK];
        let mut wet = [F::ZERO; CHUNK];
        let mut old = [F::ZERO; CHUNK];
        let mut at = 0;
        while at < frames {
            let fade = self.follow.fade;
            let outgoing = outgoing.filter(|_| fade.is_some());
            let n = CHUNK
                .min(frames - at)
                .min(fade.map_or(usize::MAX, |fade| fade.remaining()));
            for o in 0..columns {
                sum[..n].fill(F::ZERO);
                sum_old[..n].fill(F::ZERO);
                for i in 0..self.shape.inputs.count() {
                    let path = i * columns + o;
                    let x = &input.plane(i)[at..at + n];
                    self.paths[path].0.process(
                        front,
                        &current.paths[path],
                        outgoing.map(|response| &*response.paths[path]),
                        x,
                        &mut wet[..n],
                        &mut old[..n],
                    );
                    for (s, &y) in sum[..n].iter_mut().zip(&wet[..n]) {
                        *s += y;
                    }
                    if outgoing.is_some() {
                        for (s, &y) in sum_old[..n].iter_mut().zip(&old[..n]) {
                            *s += y;
                        }
                    }
                }
                if let Some(fade) = fade {
                    fade.mix(&sum_old[..n], &mut sum[..n]);
                }
                output.plane_mut(o)[at..at + n].copy_from_slice(&sum[..n]);
            }
            self.follow.advance(n);
            at += n;
        }
        Ok(())
    }
}

// Shared between threads through an `Arc`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<MatrixResponse<f32>>();
    send_sync::<MatrixResponse<f64>>();
};

#[cfg(test)]
mod tests;
