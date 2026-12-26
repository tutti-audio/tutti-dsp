//! The live swap of a convolver's response: what a convolver can take, the pair of responses a call
//! reads, the fade from one to the other and the errors of both.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicUsize, Ordering};

use tutti_buffers::{BlockMismatch, ChannelCount, Float};
use tutti_units::{Latency, SampleRate, Samples};

use crate::{FftFloat, MatrixResponse, PartitionedResponse};

/// A number by which a convolver knows which response it is on, one for each response built (a
/// clone keeps its original's).
///
/// The convolver keeps the number after the response is dropped. An address would not do, since
/// the next response may be allocated at it, and a shared handle could be the last one and free on
/// the audio thread.
///
/// The count wraps: `usize::MAX + 1` responses after one, a response gets its number again, and a
/// convolver still on the first would take the later one for it. That is 2^32 responses, each
/// transformed as it is built, on a 32-bit target.
pub(crate) fn next_id() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    // The numbers only have to differ: no other memory is ordered by them.
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What a convolver has room for, and so which responses it takes.
///
/// It is the sample rate, the channels, the partition, whether there is a zero-latency head, and
/// the longest response. A convolver takes the shape of the response it was built over, with more
/// room if built [`with_longest`](crate::Convolver::with_longest).
///
/// Copy the shape to the thread that builds responses, to refuse one before it reaches the audio
/// thread.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_fir::{Convolver, PartitionedResponse, ResponseRefused};
/// use tutti_units::{SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let response = |len| {
///     let taps = vec![1.0f32; len];
///     PartitionedResponse::<f32>::new(&Planes::mono(&taps), rate, Samples::new(8)).unwrap()
/// };
/// let first = response(20);
/// let convolver =
///     Convolver::with_longest(ChannelCount::STEREO, rate, &first, Samples::new(100)).unwrap();
/// let shape = convolver.shape();
/// assert!(shape.admits(&response(100)).is_ok());
/// assert!(matches!(shape.admits(&response(105)), Err(ResponseRefused::TooLong { .. })));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvolverShape {
    pub(crate) rate: SampleRate,
    pub(crate) inputs: ChannelCount,
    pub(crate) outputs: ChannelCount,
    pub(crate) partition: usize,
    pub(crate) zero_latency: bool,
    /// The most partitions after the head.
    pub(crate) partitions: usize,
}

impl ConvolverShape {
    /// Returns the sample rate the convolver runs at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Returns the partition.
    #[must_use]
    pub fn partition(&self) -> Samples {
        Samples::new(self.partition)
    }

    /// Returns the delay: the partition, or none with a zero-latency head.
    ///
    /// # Panics
    ///
    /// Never: a partition is at most [`MAX_PARTITION`](crate::MAX_PARTITION) frames, which a
    /// [`Latency`] holds.
    #[must_use]
    pub fn latency(&self) -> Latency {
        if self.zero_latency {
            Latency::ZERO
        } else {
            Latency::new(self.partition())
                .expect("a partition is at most MAX_PARTITION, 2^20 frames")
        }
    }

    /// Returns the longest response taken, in frames.
    #[must_use]
    pub fn longest(&self) -> Samples {
        let head = if self.zero_latency { self.partition } else { 0 };
        Samples::new(
            self.partitions
                .saturating_mul(self.partition)
                .saturating_add(head),
        )
    }

    /// The partitions a response of `len` frames has after the head.
    pub(crate) fn partitions_of(&self, len: usize) -> usize {
        let head = if self.zero_latency { self.partition } else { 0 };
        len.saturating_sub(head).div_ceil(self.partition)
    }

    /// Checks whether a mono convolver of this shape takes `response`.
    ///
    /// # Errors
    ///
    /// Returns [`ResponseRefused`]:
    ///
    /// - [`Rate`](ResponseRefused::Rate) if it was made at another rate.
    /// - [`Channels`](ResponseRefused::Channels) if this shape is a matrix's.
    /// - [`Partition`](ResponseRefused::Partition) if its partition differs.
    /// - [`Latency`](ResponseRefused::Latency) if only one of them has a zero-latency head.
    /// - [`TooLong`](ResponseRefused::TooLong) if there is no room for it.
    ///
    /// See [`ConvolverShape`] for an example.
    pub fn admits<F: Float + FftFloat>(
        &self,
        response: &PartitionedResponse<F>,
    ) -> Result<(), ResponseRefused> {
        self.check(
            response.sample_rate(),
            ChannelCount::MONO,
            ChannelCount::MONO,
            response.partition(),
            response.latency(),
            response.len(),
        )
    }

    /// Checks whether a matrix convolver of this shape takes `response`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`admits`](Self::admits), with
    /// [`ResponseRefused::Channels`] for a matrix of other inputs or outputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tutti_buffers::{ChannelCount, Planes};
    /// use tutti_dsp_fir::{MatrixConvolver, MatrixResponse, PartitionedResponse, ResponseRefused};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let path = Arc::new(
    ///     PartitionedResponse::<f32>::new(&Planes::mono(&[1.0f32]), rate, Samples::new(8)).unwrap(),
    /// );
    /// let mono = MatrixResponse::new(ChannelCount::MONO, ChannelCount::MONO, &[path.clone()]).unwrap();
    /// let wider =
    ///     MatrixResponse::new(ChannelCount::STEREO, ChannelCount::MONO, &[path.clone(), path]).unwrap();
    /// let shape = MatrixConvolver::new(rate, &mono).unwrap().shape();
    /// assert!(matches!(shape.admits_matrix(&wider), Err(ResponseRefused::Channels { .. })));
    /// ```
    pub fn admits_matrix<F: Float + FftFloat>(
        &self,
        response: &MatrixResponse<F>,
    ) -> Result<(), ResponseRefused> {
        self.check(
            response.sample_rate(),
            response.inputs(),
            response.outputs(),
            response.partition(),
            response.latency(),
            response.len(),
        )
    }

    fn check(
        &self,
        rate: SampleRate,
        inputs: ChannelCount,
        outputs: ChannelCount,
        partition: Samples,
        latency: Latency,
        len: Samples,
    ) -> Result<(), ResponseRefused> {
        if rate != self.rate {
            return Err(ResponseRefused::Rate {
                rate: self.rate,
                found: rate,
            });
        }
        if (inputs, outputs) != (self.inputs, self.outputs) {
            return Err(ResponseRefused::Channels {
                inputs: self.inputs,
                outputs: self.outputs,
                found_inputs: inputs,
                found_outputs: outputs,
            });
        }
        if partition != self.partition() {
            return Err(ResponseRefused::Partition {
                partition: self.partition(),
                found: partition,
            });
        }
        if latency != self.latency() {
            return Err(ResponseRefused::Latency {
                latency: self.latency(),
                found: latency,
            });
        }
        if self.partitions_of(len.get()) > self.partitions {
            return Err(ResponseRefused::TooLong {
                len,
                longest: self.longest(),
            });
        }
        Ok(())
    }
}

/// Why a convolver does not take a response. Nothing changes when it refuses one.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ResponseRefused {
    /// The response was made at another sample rate, so it would play at another pitch and length.
    /// Nothing here resamples.
    #[error("the response was made at {found:?}, the convolver runs at {rate:?}")]
    Rate {
        /// The convolver's rate.
        rate: SampleRate,
        /// The response's rate.
        found: SampleRate,
    },
    /// A matrix of other inputs or outputs.
    #[error(
        "the response is {found_inputs:?} in {found_outputs:?} out, the convolver {inputs:?} in {outputs:?} out"
    )]
    Channels {
        /// The convolver's inputs.
        inputs: ChannelCount,
        /// The convolver's outputs.
        outputs: ChannelCount,
        /// The response's inputs.
        found_inputs: ChannelCount,
        /// The response's outputs.
        found_outputs: ChannelCount,
    },
    /// The partition differs. The input's history is cut at the convolver's partition.
    #[error("the response has partitions of {found:?}, the convolver of {partition:?}")]
    Partition {
        /// The convolver's partition.
        partition: Samples,
        /// The response's partition.
        found: Samples,
    },
    /// The latency differs. A convolver's latency cannot change.
    #[error("the response has a latency of {found:?}, the convolver of {latency:?}")]
    Latency {
        /// The convolver's latency.
        latency: Latency,
        /// The response's latency.
        found: Latency,
    },
    /// The response is longer than the convolver keeps input history for.
    #[error("the response has {len:?} frames, the convolver takes at most {longest:?}")]
    TooLong {
        /// The response's frames.
        len: Samples,
        /// The longest the convolver takes.
        longest: Samples,
    },
    /// A fade is under way; there is no room for a third response.
    #[error("a fade between two responses is under way")]
    Fading,
}

/// The error returned when a convolver does not run a call. Nothing is processed or moved then.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ConvolveError {
    /// The block does not have the convolver's channels.
    #[error(transparent)]
    Block(#[from] BlockMismatch),
    /// The response given is not the one the convolver is on: it was not
    /// [faded to](crate::Convolver::fade_to).
    #[error("the response given is not the one the convolver is on")]
    NotCurrent,
    /// A fade is under way and the call gives no response to fade from.
    #[error("a fade is under way and no outgoing response was given")]
    OutgoingMissing,
    /// A fade is under way from another response than the one given as outgoing.
    #[error("the outgoing response given is not the one the fade is from")]
    NotOutgoing,
}

/// The responses one call of a convolver reads: the current one and, during a fade, the outgoing
/// one.
///
/// Make it from a reference to the current response, or from a pair `(outgoing, current)`. Outside
/// a fade the outgoing one is ignored, so you can always pass both.
///
/// See [`Convolver`](crate::Convolver) for an example.
#[derive(Debug)]
pub struct Responses<'a, R> {
    pub(crate) outgoing: Option<&'a R>,
    pub(crate) current: &'a R,
}

impl<R> Clone for Responses<'_, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for Responses<'_, R> {}

impl<'a, R> From<&'a R> for Responses<'a, R> {
    fn from(current: &'a R) -> Self {
        Self {
            outgoing: None,
            current,
        }
    }
}

impl<'a, R> From<&'a Arc<R>> for Responses<'a, R> {
    fn from(current: &'a Arc<R>) -> Self {
        Self::from(&**current)
    }
}

impl<'a, R> From<(&'a R, &'a R)> for Responses<'a, R> {
    fn from((outgoing, current): (&'a R, &'a R)) -> Self {
        Self {
            outgoing: Some(outgoing),
            current,
        }
    }
}

impl<'a, R> From<(&'a Arc<R>, &'a Arc<R>)> for Responses<'a, R> {
    fn from((outgoing, current): (&'a Arc<R>, &'a Arc<R>)) -> Self {
        Self::from((&**outgoing, &**current))
    }
}

/// A fade under way.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fade {
    /// The response faded from.
    outgoing: usize,
    /// The frames of the fade gone by, under `len`.
    done: usize,
    len: usize,
}

impl Fade {
    pub(crate) fn remaining(&self) -> usize {
        self.len - self.done
    }

    /// Mixes `current` and `outgoing`, the two convolutions of the next frames of the fade, into
    /// `current`: frame `k` of a fade of `L` frames is `outgoing + g (current - outgoing)` with
    /// `g = (k + 1) / (L + 1)`.
    pub(crate) fn mix<F: Float>(&self, outgoing: &[F], current: &mut [F]) {
        let step = self.len as f64 + 1.0;
        for (i, (y, &old)) in current.iter_mut().zip(outgoing).enumerate() {
            let gain = F::from_design((self.done + i + 1) as f64 / step);
            *y = old + gain * (*y - old);
        }
    }
}

/// Which response a convolver is on and where its fade is: the part of the state every channel and
/// path shares.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResponseState {
    current: usize,
    pub(crate) fade: Option<Fade>,
    /// The side of each channel's two output buffers that the current response's output is in; the
    /// outgoing one's is in the other.
    pub(crate) front: usize,
}

impl ResponseState {
    pub(crate) fn new(current: usize) -> Self {
        Self {
            current,
            fade: None,
            front: 0,
        }
    }

    pub(crate) fn is_on(&self, id: usize) -> bool {
        self.current == id
    }

    /// Whether a call over `current` and `outgoing` can run.
    pub(crate) fn check(
        &self,
        current: usize,
        outgoing: Option<usize>,
    ) -> Result<(), ConvolveError> {
        if current != self.current {
            return Err(ConvolveError::NotCurrent);
        }
        match (self.fade, outgoing) {
            (None, _) => Ok(()),
            (Some(_), None) => Err(ConvolveError::OutgoingMissing),
            (Some(fade), Some(id)) if id == fade.outgoing => Ok(()),
            (Some(_), Some(_)) => Err(ConvolveError::NotOutgoing),
        }
    }

    /// Fades to the response `id`, over `frames` frames. The caller has checked its shape, and then
    /// re-forms the front side of every channel from it.
    pub(crate) fn fade_to(&mut self, id: usize, frames: usize) {
        self.fade = (frames > 0).then_some(Fade {
            outgoing: self.current,
            done: 0,
            len: frames,
        });
        self.current = id;
        self.front ^= 1;
    }

    /// Counts `frames` of the fade, which ends with its last.
    pub(crate) fn advance(&mut self, frames: usize) {
        if let Some(fade) = &mut self.fade {
            if frames >= fade.remaining() {
                self.fade = None;
            } else {
                fade.done += frames;
            }
        }
    }
}

// Hashable, as the other errors are.
const _: () = {
    const fn hash<T: core::hash::Hash>() {}
    hash::<ConvolveError>();
};
