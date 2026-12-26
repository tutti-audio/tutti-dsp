use tutti_units::{Db, Real, SampleSpan};

/// Returns how many samples a value takes to fade to `floor`, if each sample keeps `pole` of it.
///
/// Use it to size a fade or a smoothing time. `pole` is the fraction left after each sample (see
/// [`OnePole::decay`](crate::OnePole::decay)). Round up with
/// [`to_samples_ceil`](SampleSpan::to_samples_ceil).
///
/// A `pole` of 0 or less, or a NaN, gives 0. A `pole` of 1 or more never fades and gives
/// `SampleSpan::MAX`. A `floor` of 0 dB or above gives 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::ring;
/// use tutti_units::{Db, SampleSpan, Samples};
///
/// // Halving loses 6.02 dB a sample, so 60 dB takes 9.97 samples.
/// assert_eq!(ring(0.5, Db::new(-60.0)).to_samples_ceil(), Samples::new(10));
/// assert_eq!(ring(1.0, Db::new(-60.0)), SampleSpan::MAX);
/// ```
#[must_use]
pub fn ring(pole: f64, floor: Db) -> SampleSpan {
    if pole >= 1.0 {
        return SampleSpan::MAX;
    }
    if pole <= 0.0 {
        return SampleSpan::MIN;
    }
    let target = <f64 as Real>::ln(floor.to_amplitude().get());
    SampleSpan::clamped(target / <f64 as Real>::ln(pole))
}

/// As [`ring`], for a feedback loop whose echoes can all pile up.
///
/// It returns the sample after which everything still to come adds up to no more than `floor`. That
/// sum is `pole^n / (1 - pole)` for an input of peak 1.
///
/// The edges are those of [`ring`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{ring, ring_summed};
/// use tutti_units::Db;
///
/// // Halves add up to twice the first, which costs one more sample.
/// let (one, all) = (ring(0.5, Db::new(-60.0)), ring_summed(0.5, Db::new(-60.0)));
/// assert!((all.get() - one.get() - 1.0).abs() < 1e-9);
/// ```
#[must_use]
pub fn ring_summed(pole: f64, floor: Db) -> SampleSpan {
    if pole >= 1.0 {
        return SampleSpan::MAX;
    }
    if pole <= 0.0 {
        return SampleSpan::MIN;
    }
    let target = <f64 as Real>::ln(floor.to_amplitude().get() * (1.0 - pole));
    SampleSpan::clamped(target / <f64 as Real>::ln(pole))
}

#[cfg(test)]
mod tests;
