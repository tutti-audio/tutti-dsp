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

/// What a convolver's buffers are sized for, and so which responses it takes: its rate, its
/// channels, the partition, whether the first partition is a direct head, and the most partitions.
///
/// A convolver has the shape of the response it was built over, with room for a longer one when it
/// was built [`with_longest`](crate::Convolver::with_longest). A copy of the shape lets the side that
/// builds responses refuse one before it reaches the audio thread.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_fir::{Convolver, PartitionedResponse, ResponseRefused};
/// use tutti_units::{SampleRate, Samples};
///
/// let response = |len| {
///     let taps = vec![1.0f32; len];
///     PartitionedResponse::<f32>::new(&Planes::mono(&taps), SampleRate::HZ_48000, Samples::new(8)).unwrap()
/// };
/// let first = response(20);
/// let convolver = Convolver::with_longest(ChannelCount::STEREO, SampleRate::HZ_48000, &first, Samples::new(100)).unwrap();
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
    /// The sample rate the convolver runs at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// The partition.
    #[must_use]
    pub fn partition(&self) -> Samples {
        Samples::new(self.partition)
    }

    /// The latency: the partition, or none with a direct head.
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

    /// The longest response taken, in frames.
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

    /// Whether a mono convolver of this shape takes `response`.
    ///
    /// # Errors
    ///
    /// [`ResponseRefused::Rate`] for a response made at another rate,
    /// [`ResponseRefused::Channels`] for a matrix's shape, [`ResponseRefused::Partition`] for
    /// another partition, [`ResponseRefused::Latency`] for a direct head where this has none or
    /// none where this has one, and [`ResponseRefused::TooLong`] for a response of more partitions
    /// than there is room for.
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

    /// Whether a matrix convolver of this shape takes `response`.
    ///
    /// # Errors
    ///
    /// As [`admits`](Self::admits), with [`ResponseRefused::Channels`] for a matrix of other
    /// inputs or outputs.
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
    /// A response made at another sample rate, which would play at another pitch and length.
    /// Nothing here resamples.
    #[error("the response was made at {found:?}, the convolver runs at {rate:?}")]
    Rate {
        /// The convolver's rate.
        rate: SampleRate,
        /// The response's.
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
    /// Another partition: the history of the input's spectra is cut at the convolver's, and cannot
    /// be read at another.
    #[error("the response has partitions of {found:?}, the convolver of {partition:?}")]
    Partition {
        /// The convolver's partition.
        partition: Samples,
        /// The response's.
        found: Samples,
    },
    /// Another latency: a runner's latency is stated once, and a swap cannot move it.
    #[error("the response has a latency of {found:?}, the convolver of {latency:?}")]
    Latency {
        /// The convolver's latency.
        latency: Latency,
        /// The response's.
        found: Latency,
    },
    /// A response of more partitions than the convolver keeps the input's history for.
    #[error("the response has {len:?} frames, the convolver takes at most {longest:?}")]
    TooLong {
        /// The response's frames.
        len: Samples,
        /// The longest the convolver takes.
        longest: Samples,
    },
    /// A fade is under way, which carries two responses; there is no room for a third.
    #[error("a fade between two responses is under way")]
    Fading,
}

/// Why a convolver did not run a call. Nothing is processed or moved then.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ConvolveError {
    /// A block that is not the convolver's width.
    #[error(transparent)]
    Block(#[from] BlockMismatch),
    /// The response given is not the one the convolver is on: it was not
    /// [faded to](crate::Convolver::fade_to).
    #[error("the response given is not the one the convolver is on")]
    NotCurrent,
    /// A fade is under way and the call gives no response to fade from.
    #[error("a fade is under way and no outgoing response was given")]
    OutgoingMissing,
    /// A fade is under way from another response than the outgoing one given.
    #[error("the outgoing response given is not the one the fade is from")]
    NotOutgoing,
}

/// The responses one call of a convolver reads: the one it is on and, while it fades to that one,
/// the one it fades from. The convolver keeps neither.
///
/// It is made `From` a reference to the current response, or from a pair `(outgoing, current)`. A
/// call outside a fade ignores the outgoing one, so a caller that always has both, the previous and
/// the current, passes both.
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
