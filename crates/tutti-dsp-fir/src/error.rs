use tutti_units::Hz;

/// The error returned when a filter cannot be designed or converted.
///
/// [`FirDesign`](crate::FirDesign), [`Oversampling`](crate::Oversampling) and
/// [`RemezDesign`](crate::RemezDesign) return it, and with the `fft` feature so do the linear-phase
/// design and the minimum-phase conversion.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FirError {
    /// A cutoff at or below 0 Hz, at or above the Nyquist frequency, or not a number.
    #[error("cutoff {cutoff:?} is not inside (0, {nyquist:?})")]
    CutoffOutOfRange {
        /// The rejected cutoff.
        cutoff: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// A band's lower edge is not below its upper edge, or a band does not start after the one
    /// before.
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
    /// A slope that does not fit between its cutoff and 0, the Nyquist frequency or the next one.
    #[error("transition {transition:?} does not fit; the widest here is {widest:?}")]
    TransitionTooWide {
        /// The requested width.
        transition: Hz,
        /// The widest width that fits.
        widest: Hz,
    },
    /// The sample rate times the oversampling factor is not a valid sample rate.
    #[error("the rate times the oversampling factor is not a sample rate")]
    RateOverflow,
    /// A resolution that is not positive and finite (linear-phase design).
    #[error("resolution {0:?} is not positive")]
    NonPositiveResolution(Hz),
    /// A resolution at or above the Nyquist frequency (linear-phase design).
    #[error("resolution {resolution:?} is not below the Nyquist frequency {nyquist:?}")]
    ResolutionTooWide {
        /// The resolution asked for.
        resolution: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// A band that does not have one input and at least one output (linear-phase design).
    #[error("a band has one input and an output, not {inputs} in and {outputs} out")]
    BandShape {
        /// The band's inputs.
        inputs: usize,
        /// The band's outputs.
        outputs: usize,
    },
    /// A target gain that is not finite.
    #[error("the target magnitude has a value that is not finite")]
    NonFiniteTarget,
    /// A band would not give its frequency response (linear-phase design).
    #[error("a band refused its frequency response: {0}")]
    Response(#[from] tutti_dsp_lti::ResponseError),
    /// A band never dies away: it has a pole on or outside the unit circle (linear-phase design).
    #[error("a band has a pole on or outside the unit circle and never decays")]
    UnstableBand,
    /// The bands ring too long to be sampled in `MAX_GRID` points (linear-phase design).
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
    /// Every tap is zero, so there is no minimum-phase form.
    #[error("a filter of all zero taps has no minimum-phase form")]
    NoResponse,
    /// An equiripple design with no bands.
    #[error("the design has no bands")]
    NoBands,
    /// The bands of an equiripple design are too narrow to decide the filter.
    #[error("the bands cover {points} grid points; the filter needs {needed}")]
    BandsTooNarrow {
        /// The grid points the bands cover.
        points: usize,
        /// The points this length needs.
        needed: usize,
    },
    /// The equiripple search did not finish within its iterations.
    #[error(
        "the exchange did not converge in {iterations} iterations; the error reached is {error}"
    )]
    NotConverged {
        /// The largest weighted error it reached.
        error: f64,
        /// The iterations run.
        iterations: usize,
    },
}
