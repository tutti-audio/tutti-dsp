use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::{Latency, Samples, Tail};

use crate::{Convolver, FftFloat, PartitionedResponse};

/// The frames a block is cut into: the size of the scratch, fixed.
const CHUNK: usize = 64;

/// Runs `x` through `convolver` into `y`, one channel of as many frames.
fn run<F: Float + FftFloat>(convolver: &mut Convolver<F>, x: &[F], y: &mut [F]) {
    let block = Block::new(Planes::mono(x), PlanesMut::mono(y));
    debug_assert!(block.is_ok(), "equal frames on one channel");
    if let Ok(mut block) = block {
        let done = convolver.process(&mut block);
        debug_assert!(done.is_ok(), "a mono convolver takes a mono block");
    }
}

/// A matrix of responses that cannot be a matrix of convolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixConvolverError {
    /// No input or no output channel.
    #[error("a matrix convolver needs at least one input and one output channel")]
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
    /// A path whose latency differs from the first's, so its output would not line up with the
    /// others' in the sum.
    #[error("the response of path {path} has another latency than the first")]
    PathLatency {
        /// The path, input-major.
        path: usize,
    },
}

/// A matrix of convolutions: `inputs` channels in, `outputs` channels out, an impulse response for
/// each (input, output) path. Output `o` is the sum over inputs `i` of input `i` convolved with the
/// response of path `(i, o)`.
///
/// Every path is one [`Convolver`], so the partitioning, the FFT and the bit for bit
/// independence from the cut of the stream are the convolver's; this type only routes: it feeds each
/// path its input and sums the paths of an output in ascending input order. A 2 by 2 matrix is true
/// stereo, an `(order + 1)²` by 2 matrix is the spherical-harmonic responses that decode an ambisonic
/// signal to the ears, and a diagonal matrix is a convolution per channel.
///
/// The paths of one matrix must have one latency (all [zero latency](PartitionedResponse::zero_latency),
/// or all with the same partition), or their outputs would be summed out of line. Everything is
/// allocated in [`new`](Self::new).
///
/// # Examples
///
/// True stereo: the left input reaches the right output through an echo.
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_fir::{PartitionedResponse, MatrixConvolver};
/// use tutti_units::Samples;
///
/// let path = |taps: &[f32]| {
///     Arc::new(PartitionedResponse::<f32>::zero_latency(&Planes::mono(taps), Samples::new(8)).unwrap())
/// };
/// // Input-major: [LL, LR, RL, RR].
/// let mut matrix = MatrixConvolver::new(
///     ChannelCount::STEREO,
///     ChannelCount::STEREO,
///     &[path(&[1.0]), path(&[0.0, 0.0, 0.5]), path(&[0.0]), path(&[1.0])],
/// )
/// .unwrap();
///
/// let mut input = [0.0f32; 2 * 8]; // left: an impulse, right: silence
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// matrix.process(&mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-6); // left out: the left impulse
/// assert!((output[8 + 2] - 0.5).abs() < 1e-6); // right out: the echo, two frames late
/// ```
#[derive(Clone, Debug)]
pub struct MatrixConvolver<F: Float + FftFloat> {
    inputs: ChannelCount,
    outputs: ChannelCount,
    /// Input-major: path `(i, o)` is `paths[i * outputs + o]`.
    paths: Box<[Convolver<F>]>,
}

impl<F: Float + FftFloat> MatrixConvolver<F> {
    /// A silent matrix over `responses`, input-major: the response of the path from input `i` to
    /// output `o` is `responses[i * outputs + o]`. The transformed responses are shared, not copied.
    /// This allocates; build it while setting up, not in the audio callback.
    ///
    /// # Errors
    ///
    /// [`MatrixConvolverError::NoChannels`] for no input or no output,
    /// [`MatrixConvolverError::PathCount`] when the responses are not `inputs * outputs` many, and
    /// [`MatrixConvolverError::PathLatency`] for a path whose latency is not the first's.
    pub fn new(
        inputs: ChannelCount,
        outputs: ChannelCount,
        responses: &[Arc<PartitionedResponse<F>>],
    ) -> Result<Self, MatrixConvolverError> {
        let (rows, columns) = (inputs.count(), outputs.count());
        if rows == 0 || columns == 0 {
            return Err(MatrixConvolverError::NoChannels);
        }
        if responses.len() != rows * columns {
            return Err(MatrixConvolverError::PathCount {
                inputs: rows,
                outputs: columns,
                expected: rows * columns,
                found: responses.len(),
            });
        }
        let first = &responses[0];
        let paths: Vec<Convolver<F>> = responses
            .iter()
            .enumerate()
            .map(|(path, response)| {
                let aligned = response.is_zero_latency() == first.is_zero_latency()
                    && (response.is_zero_latency() || response.partition() == first.partition());
                if aligned {
                    Ok(Convolver::new(ChannelCount::MONO, response))
                } else {
                    Err(MatrixConvolverError::PathLatency { path })
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            inputs,
            outputs,
            paths: paths.into_boxed_slice(),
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

    /// Silences every path: the input, the overlap and the direct heads. The responses stay, and so
    /// does every path's position in its partition ([`Convolver::reset`]).
    pub fn reset(&mut self) {
        for path in &mut self.paths {
            path.reset();
        }
    }

    /// Moves every path on by `frames` frames of silence, as [`Convolver::advance`] does: bit for
    /// bit the matrix that ran the silence, at a cost that does not grow with `frames` and with no
    /// condition on the state. Allocates nothing.
    pub fn advance(&mut self, frames: Samples) {
        for path in &mut self.paths {
            path.advance(frames);
        }
    }

    /// The processing latency, which every path has: the partition, or none for a zero-latency matrix.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.paths[0].latency()
    }

    /// How long the output rings after the input stops: the longest path's response.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.paths
            .iter()
            .map(Convolver::tail)
            .fold(Tail::None, Tail::max)
    }

    /// Convolves the block: output channel `o` is the sum over input channels `i` of input `i`
    /// through path `(i, o)`, summed in ascending `i`. This does not allocate,
    /// so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input is not the matrix's inputs wide or its output its
    /// outputs. Nothing is processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.inputs, self.outputs)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let columns = self.outputs.count();
        let mut sum = [F::ZERO; CHUNK];
        let mut path = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = CHUNK.min(frames - start);
            for o in 0..columns {
                sum[..n].fill(F::ZERO);
                for i in 0..self.inputs.count() {
                    let x = &input.plane(i)[start..start + n];
                    run(&mut self.paths[i * columns + o], x, &mut path[..n]);
                    for (s, &p) in sum[..n].iter_mut().zip(&path[..n]) {
                        *s += p;
                    }
                }
                output.plane_mut(o)[start..start + n].copy_from_slice(&sum[..n]);
            }
            start += n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
