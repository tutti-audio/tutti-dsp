use tutti_dsp_window::CosineWindow;
use tutti_units::{Normalized, Samples};

/// Why a transform cannot be turned back into a signal at this window and hop.
///
/// [`ColaGeometry`](crate::ColaGeometry) returns it when built from a
/// [`StftGeometry`](crate::StftGeometry). Each variant names the condition that failed and the
/// figures that failed it.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum StftError {
    /// The hop is wider than the window, so samples between two frames are in neither.
    #[error("hop {hop} exceeds window length {length}: frames would not overlap")]
    HopExceedsWindow {
        /// The window length.
        length: Samples,
        /// The hop, which is larger than `length`.
        hop: Samples,
    },
    /// The overlapping windows do not add up to a constant at this hop.
    ///
    /// The hop must divide the window length. The overlap, `length / hop`, must also reach the
    /// window's [`cola_overlap`](tutti_dsp_window::Window::cola_overlap): 4 for Hann and Hamming, 8
    /// for Blackman.
    #[error(
        "window length {length} / hop {hop} is not constant-overlap-add for {window:?}: the hop \
         must divide the length at an overlap of {overlap} or more"
    )]
    NotConstantOverlapAdd {
        /// The window length.
        length: Samples,
        /// The hop.
        hop: Samples,
        /// The window shape, which sets the overlap needed.
        window: CosineWindow,
        /// The overlap `window` needs.
        overlap: usize,
    },
    /// The window length is not a whole number of hops.
    #[error("hop {hop} does not divide window length {length}")]
    HopDoesNotDivideWindow {
        /// The window length.
        length: Samples,
        /// The hop.
        hop: Samples,
    },
    /// The overlapping windows add up to a sum that varies more than the bound given.
    ///
    /// A narrower hop lowers the variation.
    #[error(
        "window length {length} / hop {hop} leaves a ripple of {} against a bound of {}",
        .ripple.get(),
        .bound.get()
    )]
    RippleAboveBound {
        /// The window length.
        length: Samples,
        /// The hop.
        hop: Samples,
        /// The ripple at this hop, as [`StftGeometry::ripple`](crate::StftGeometry::ripple) gives
        /// it.
        ripple: Normalized,
        /// The bound that was asked for.
        bound: Normalized,
    },
}
