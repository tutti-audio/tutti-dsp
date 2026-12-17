//! [`StftError`]: what a geometry refuses to be an inverse transform's.

use tutti_dsp_window::CosineWindow;
use tutti_units::{Normalized, Samples};

/// Why a [`StftGeometry`](crate::StftGeometry) is not a [`ColaGeometry`](crate::ColaGeometry).
///
/// The conversion returns it, so a caller who passes a hop wider than its window, or one that does
/// not divide it, learns which condition broke.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum StftError {
    /// The hop is wider than the window: the frames do not overlap, so the transform cannot be
    /// inverted.
    #[error("hop {hop} exceeds window length {length}: frames would not overlap")]
    HopExceedsWindow {
        /// The window length, in [`Samples`].
        length: Samples,
        /// The hop, in [`Samples`]; larger than `length`.
        hop: Samples,
    },
    /// The squared window does not add up to a constant at this hop. The hop must divide the window
    /// length, and the overlap `length / hop` must be at least what the window needs, its
    /// [`cola_overlap`](tutti_dsp_window::Window::cola_overlap) (4 for Hann and Hamming, 8 for
    /// Blackman).
    #[error(
        "window length {length} / hop {hop} is not constant-overlap-add for {window:?}: the hop \
         must divide the length at an overlap of {overlap} or more"
    )]
    NotConstantOverlapAdd {
        /// The window length, in [`Samples`].
        length: Samples,
        /// The hop, in [`Samples`].
        hop: Samples,
        /// The window shape, which sets the overlap the pair must reach.
        window: CosineWindow,
        /// The overlap `window` needs: [`cola_overlap`](tutti_dsp_window::Window::cola_overlap).
        overlap: usize,
    },
    /// The hop does not divide the window length, which the synthesis needs.
    #[error("hop {hop} does not divide window length {length}")]
    HopDoesNotDivideWindow {
        /// The window length, in [`Samples`].
        length: Samples,
        /// The hop, in [`Samples`].
        hop: Samples,
    },
    /// The squared window leaves a ripple above the bound at this hop: the window is not
    /// constant-overlap-add to the precision asked for. A narrower hop lowers it.
    #[error(
        "window length {length} / hop {hop} leaves a ripple of {} against a bound of {}",
        .ripple.get(),
        .bound.get()
    )]
    RippleAboveBound {
        /// The window length, in [`Samples`].
        length: Samples,
        /// The hop, in [`Samples`].
        hop: Samples,
        /// The ripple the squared window leaves at this hop.
        ripple: Normalized,
        /// The bound that was asked for.
        bound: Normalized,
    },
}
