//! [`FftFloat`]: the float a transform of this crate runs in.

use tutti_buffers::Float;

mod sealed {
    /// The floats the transforms are planned for; no other type implements it.
    pub trait Sealed: rustfft::FftNum {}

    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// The float width of a transform of this crate: `f32` or `f64`, the two [`Float`]s the FFT
/// is planned for. It implies the bound the FFT library puts on its number type.
///
/// Every generic type of the crate that transforms ([`Convolver`](crate::Convolver),
/// [`PartitionedResponse`](crate::PartitionedResponse), [`MatrixConvolver`](crate::MatrixConvolver)) is
/// bounded by this one trait, so a crate that holds one in a `Node<F>` names `F: FftFloat` and nothing
/// of the FFT library. It is sealed: it is implemented for `f32` and `f64` and for nothing else.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_fir::{Convolver, FftFloat, PartitionedResponse};
///
/// // A node's convolver over any graph float, with no FFT library named.
/// fn stereo<F: FftFloat>(response: &Arc<PartitionedResponse<F>>) -> Convolver<F> {
///     Convolver::new(ChannelCount::STEREO, response)
/// }
/// # let _ = stereo::<f32>;
/// assert_eq!((size_of::<f32>(), size_of::<f64>()), (4, 8));
/// ```
pub trait FftFloat: Float + sealed::Sealed {}

impl FftFloat for f32 {}
impl FftFloat for f64 {}
