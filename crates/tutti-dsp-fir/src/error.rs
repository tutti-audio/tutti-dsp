//! [`FirError`]: what a FIR design refuses.

use tutti_units::Hz;

/// What a design in this crate refuses: the window-method [`FirDesign`](crate::FirDesign), the
/// half-band stages of an [`Oversampling`](crate::Oversampling) and, with the `fft` feature, the
/// linear-phase design, the minimum-phase conversion and the equiripple design.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FirError {
    /// A cutoff at or below 0 Hz, at or above Nyquist, or not a number.
    #[error("cutoff {cutoff:?} is not inside (0, {nyquist:?})")]
    CutoffOutOfRange {
        /// The rejected cutoff.
        cutoff: Hz,
        /// The Nyquist frequency of the rate.
        nyquist: Hz,
    },
    /// A band whose lower edge is not below its upper edge.
    #[error("band edges {low:?} and {high:?} are not in increasing order")]
    CutoffsUnordered {
        /// The lower edge.
        low: Hz,
        /// The upper edge.
        high: Hz,
    },
    /// A transition width that is not positive and finite.
    #[error("transition width {0:?} is not positive")]
    NonPositiveTransition(Hz),
    /// A transition band that does not fit between its edge and 0, Nyquist or the next edge.
    #[error("transition {transition:?} does not fit; the widest here is {widest:?}")]
    TransitionTooWide {
        /// The requested width.
        transition: Hz,
        /// The widest width the edges allow.
        widest: Hz,
    },
    /// The sample rate multiplied by the oversampling factor is not a valid sample rate.
    #[error("the rate times the oversampling factor is not a sample rate")]
    RateOverflow,
    /// A resolution that is not positive and finite (the linear-phase design).
    #[error("resolution {0:?} is not positive")]
    NonPositiveResolution(Hz),
    /// A resolution at or above the Nyquist frequency, which no length resolves (the
    /// linear-phase design).
    #[error("resolution {resolution:?} is not below the Nyquist frequency {nyquist:?}")]
    ResolutionTooWide {
        /// The resolution asked for.
        resolution: Hz,
        /// The Nyquist frequency of the rate.
        nyquist: Hz,
    },
    /// A band that is not one input and at least one output (the linear-phase design).
    #[error("a band has one input and an output, not {inputs} in and {outputs} out")]
    BandShape {
        /// The band's inputs.
        inputs: usize,
        /// The band's outputs.
        outputs: usize,
    },
    /// A target magnitude with a value that is not finite (the linear-phase design).
    #[error("the target magnitude has a value that is not finite")]
    NonFiniteTarget,
    /// A band refused the query of its frequency response, for a reason it names (the
    /// linear-phase design).
    #[error("a band refused its frequency response: {0}")]
    Response(#[from] tutti_dsp_lti::ResponseError),
    /// A band has a pole on or outside the unit circle, so its impulse response never dies away and
    /// no grid samples it without wrapping (the linear-phase design).
    #[error("a band has a pole on or outside the unit circle and never decays")]
    UnstableBand,
    /// The bands decay too slowly to be sampled on a grid of at most `MAX_GRID` points (the
    /// linear-phase design).
    #[error("the bands need a grid of {needed} points; the most is {max}")]
    GridTooLarge {
        /// The points needed.
        needed: usize,
        /// The most a design takes, `MAX_GRID`.
        max: usize,
    },
    /// A filter longer than the supported maximum.
    #[error("a filter of {len} taps exceeds the {max} supported")]
    TooLong {
        /// The length the settings need.
        len: usize,
        /// The longest length built.
        max: usize,
    },
    /// A filter whose taps are all zero, which has no logarithm and so no minimum-phase form.
    #[error("a filter of all zero taps has no minimum-phase form")]
    NoResponse,
    /// A design with no bands (the equiripple design).
    #[error("the design has no bands")]
    NoBands,
    /// Bands that cover fewer points of the frequency grid than the filter has free
    /// coefficients, plus 2 (the equiripple design).
    #[error("the bands cover {points} grid points; the filter needs {needed}")]
    BandsTooNarrow {
        /// The points the bands cover.
        points: usize,
        /// The points the length needs.
        needed: usize,
    },
    /// The Remez exchange did not converge within its iterations (the equiripple design).
    #[error(
        "the exchange did not converge in {iterations} iterations; the error reached is {error}"
    )]
    NotConverged {
        /// The largest weighted error of the last response.
        error: f64,
        /// The exchanges run.
        iterations: usize,
    },
}
