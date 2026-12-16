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
/// Every generic type of the crate is bounded by this one trait, so a crate that holds a
/// [`PhaseVocoder`](crate::PhaseVocoder) or a [`Stft`](crate::Stft) in a `Node<F>` names `F:
/// FftFloat` and nothing of the FFT library. It is sealed: it is implemented for `f32` and `f64`
/// and for nothing else.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::FftFloat;
///
/// fn width<F: FftFloat>() -> usize {
///     size_of::<F>()
/// }
/// assert_eq!((width::<f32>(), width::<f64>()), (4, 8));
/// ```
pub trait FftFloat: Float + sealed::Sealed {}

impl FftFloat for f32 {}
impl FftFloat for f64 {}
