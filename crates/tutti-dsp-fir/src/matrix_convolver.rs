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

/// The error returned when responses cannot make a [`MatrixResponse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixResponseError {
    /// No input or no output channel.
    #[error("a matrix of responses needs at least one input and one output channel")]
    NoChannels,
    /// The number of responses is not `inputs × outputs`.
    #[error("a {inputs}-in {outputs}-out matrix needs {expected} responses, not {found}")]
    PathCount {
        /// The input channels.
        inputs: usize,
        /// The output channels.
        outputs: usize,
        /// The responses a matrix of that shape needs.
        expected: usize,
        /// The responses given.
        found: usize,
    },
    /// A path whose rate, partition or latency differs from the first one's.
    #[error("the response of path {path} has another rate, partition or latency than the first")]
    PathShape {
        /// The path's index: `input × outputs + output`.
        path: usize,
    },
}

/// An impulse response for every pair of input and output channels, for a [`MatrixConvolver`].
///
/// A 2 by 2 matrix is *true stereo*: each input reaches both ears with its own response. An
/// `(order + 1)²` by 2 matrix turns an ambisonic signal into headphones. A diagonal one is a
/// response per channel.
///
/// All paths have one rate, one partition and one latency, so that their outputs line up. Their
/// lengths may differ.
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
    /// Creates the matrix from `responses`, ordered by input: the path from input `i` to output `o`
    /// is `responses[i × outputs + o]`.
    ///
    /// The responses are shared, not copied. This allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixResponseError`]:
    ///
    /// - [`NoChannels`](MatrixResponseError::NoChannels) if there is no input or no output.
    /// - [`PathCount`](MatrixResponseError::PathCount) if there are not `inputs × outputs`
    ///   responses.
    /// - [`PathShape`](MatrixResponseError::PathShape) if a path's rate, partition or latency
    ///   differs from the first's.
    ///
    /// See [`MatrixConvolver`] for an example.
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

    /// Returns the number of input channels.
    #[must_use]
    pub fn inputs(&self) -> ChannelCount {
        self.inputs
    }

    /// Returns the number of output channels.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        self.outputs
    }

    /// Returns the sample rate of every path.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.paths[0].sample_rate()
    }

    /// Returns the partition of every path.
    #[must_use]
    pub fn partition(&self) -> Samples {
        self.paths[0].partition()
    }

    /// Returns the latency of every path.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.paths[0].latency()
    }

    /// Returns the length of the longest path, in frames.
    #[must_use]
    pub fn len(&self) -> Samples {
        self.longest().len()
    }

    /// Returns `false`: a matrix is never empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    fn longest(&self) -> &PartitionedResponse<F> {
        self.paths
            .iter()
            .fold(&self.paths[0], |a, b| if b.len() > a.len() { b } else { a })
    }

    /// Returns how long the outputs still sound after the inputs stop, down to `floor` decibels
    /// under the input's peak, the latency included.
    ///
    /// The paths into one output add up, so this can be longer than the tail of the longest path
    /// alone.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{MatrixResponse, PartitionedResponse};
    /// use tutti_units::{Db, SampleRate, Samples, Tail};
    ///
    /// let path = Arc::new(
    ///     PartitionedResponse::<f32>::zero_latency(
    ///         &Planes::mono(&[1.0f32, 1.0, 1.0]),
    ///         SampleRate::HZ_48000,
    ///         Samples::new(8),
    ///     )
    ///     .unwrap(),
    /// );
    /// let matrix = MatrixResponse::new(ChannelCount::STEREO, ChannelCount::MONO, &[path.clone(), path]).unwrap();
    /// assert_eq!(matrix.tail(Db::new(-60.0)), Tail::Finite(Samples::new(2)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // The paths into one output add, and each input may be the worst for its own path at once.
        // So an output's `S(k)` is the sum of its paths' (`S(k) = sum_i sum_{m >= k} |h_i[m]|`), and
        // the bound of `PartitionedResponse::tail` holds for that sum.
        let latency = self.latency();
        self.mass
            .iter()
            .map(|mass| mass.tail(latency, floor))
            .fold(Tail::None, Tail::max)
    }
}

/// Convolves several inputs into several outputs, one impulse response per pair.
///
/// Output `o` is the sum, over every input `i`, of input `i` through the response of path `(i, o)`.
/// Each path behaves as a [`Convolver`](crate::Convolver) does: the same latency, block
/// independence and [fade](Self::fade_to) from one set of responses to another.
///
/// [`new`](Self::new) allocates everything.
///
/// # Examples
///
/// True stereo, in which the left input reaches the right output as an echo:
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{MatrixConvolver, MatrixResponse, PartitionedResponse};
/// use tutti_units::{SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let path = |taps: &[f32]| {
///     let response = PartitionedResponse::<f32>::zero_latency(&Planes::mono(taps), rate, Samples::new(8));
///     Arc::new(response.unwrap())
/// };
/// // Left to left, left to right, right to left, right to right.
/// let paths = [path(&[1.0]), path(&[0.0, 0.0, 0.5]), path(&[0.0]), path(&[1.0])];
/// let response = MatrixResponse::new(ChannelCount::STEREO, ChannelCount::STEREO, &paths).unwrap();
/// let mut matrix = MatrixConvolver::new(rate, &response).unwrap();
///
/// let mut input = [0.0f32; 2 * 8]; // a click on the left, silence on the right
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// matrix.process(&response, &mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-6); // left: the click
/// assert!((output[8 + 2] - 0.5).abs() < 1e-6); // right: the echo, two frames late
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
    /// Creates a silent matrix convolver at `rate`, on `response`, with no room for a longer one.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseRefused::Rate`] if the responses were made at another rate.
    ///
    /// See [`MatrixConvolver`] for an example.
    pub fn new(rate: SampleRate, response: &MatrixResponse<F>) -> Result<Self, ResponseRefused> {
        Self::with_longest(rate, response, response.len())
    }

    /// Creates one that can later [`fade_to`](Self::fade_to) paths of up to `longest` frames.
    ///
    /// A `longest` under the response's own counts as the response's.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`new`](Self::new).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{MatrixConvolver, MatrixResponse, PartitionedResponse};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let path = PartitionedResponse::<f32>::new(&Planes::mono(&[1.0f32]), rate, Samples::new(8)).unwrap();
    /// let response = MatrixResponse::new(ChannelCount::MONO, ChannelCount::MONO, &[Arc::new(path)]).unwrap();
    /// let matrix = MatrixConvolver::with_longest(rate, &response, Samples::new(48_000)).unwrap();
    /// assert!(matrix.shape().longest() >= Samples::new(48_000));
    /// ```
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

    /// Returns the number of input channels.
    #[must_use]
    pub fn inputs(&self) -> ChannelCount {
        self.shape.inputs
    }

    /// Returns the number of output channels.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        self.shape.outputs
    }

    /// Returns what the convolver has room for.
    #[must_use]
    pub fn shape(&self) -> ConvolverShape {
        self.shape
    }

    /// Returns whether `response` is the one the convolver is on.
    ///
    /// See [`Convolver::is_on`](crate::Convolver::is_on) for an example.
    #[must_use]
    pub fn is_on(&self, response: &MatrixResponse<F>) -> bool {
        self.follow.is_on(response.id)
    }

    /// Returns whether a fade is under way, so that calls need the outgoing response too.
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.follow.fade.is_some()
    }

    /// Moves every path to `response` over `frames` frames, as
    /// [`Convolver::fade_to`](crate::Convolver::fade_to) does.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseRefused::Fading`] while a fade is under way, and otherwise what
    /// [`ConvolverShape::admits_matrix`] refuses. Nothing changes then.
    ///
    /// # Real-time use
    ///
    /// It does not allocate or free. This call does two sums over the new pieces and two inverse
    /// transforms per path.
    ///
    /// See [`Convolver`](crate::Convolver) for an example of a fade.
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
    /// [`Convolver::advance`](crate::Convolver::advance) does.
    ///
    /// It does not allocate, and its cost does not grow with `frames`.
    ///
    /// # Errors
    ///
    /// Returns [`ConvolveError`] if `responses` are not the ones the convolver is on. Nothing moves
    /// then.
    ///
    /// See [`Convolver::advance`](crate::Convolver::advance) for an example.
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

    /// Returns the delay: the partition, or none for a zero-latency matrix.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.shape.latency()
    }

    /// Convolves the block's input channels into its output channels.
    ///
    /// It does not allocate, so call it from the audio callback.
    ///
    /// # Errors
    ///
    /// Returns [`ConvolveError::Block`] if the block's channels are not the matrix's inputs and
    /// outputs, and another [`ConvolveError`] if `responses` are not the ones it is on. Nothing is
    /// processed then.
    ///
    /// See [`MatrixConvolver`] for an example.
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
