//! [`FirError`]: what a FIR design refuses.

use tutti_units::{Db, Hz};

/// What a design in this crate refuses: the window-method [`FirDesign`](crate::FirDesign), the
/// half-band stages of an [`Oversampling`](crate::Oversampling) and, with the `fft` feature, the
/// linear-phase design.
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
    /// A stopband attenuation that is not positive and finite.
    #[error("stopband attenuation {0:?} is not positive")]
    NonPositiveAttenuation(Db),
    /// A stopband attenuation past [`MAX_ATTENUATION`](crate::MAX_ATTENUATION): `f64` taps
    /// resolve about 313 dB below the passband, and past it the window's Bessel term overflows.
    #[error("stopband attenuation {attenuation:?} is past the {max:?} f64 taps resolve")]
    AttenuationTooHigh {
        /// The attenuation asked for.
        attenuation: Db,
        /// The most a design takes.
        max: Db,
    },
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
    /// A target magnitude with a value that is not finite, or a band with no response (the
    /// linear-phase design).
    #[error("the target magnitude has a value that is not finite")]
    NonFiniteTarget,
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
}
