use tutti_units::{Db, Real, SampleSpan};

/// Returns how many frames the decay `pole^n` takes to fall to `floor`, as a fractional
/// [`SampleSpan`]: `ln(floor) / ln(pole)`.
///
/// `pole` is the decay factor (see [`OnePole::decay`](crate::OnePole::decay)), the fraction of the output
/// that remains after each frame. A `pole` of 0 or less decays at once (a span of 0); one of 1 or
/// more never does, and gives the longest span, `SampleSpan::MAX`. A `floor` of 0 dB or above is
/// already reached (0), and a NaN `pole` gives 0. Round up with
/// [`to_samples_ceil`](SampleSpan::to_samples_ceil) to get whole frames.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::ring;
/// use tutti_units::{Db, SampleSpan, Samples};
///
/// // A pole of one half loses 6.02 dB a frame: 60 dB takes 9.97 frames.
/// let span = ring(0.5, Db::new(-60.0));
/// assert_eq!(span.to_samples_ceil(), Samples::new(10));
/// // A pole at 1 never decays, and gives the longest span.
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

/// Returns how many frames `pole^n` takes until the sum of what follows is at `floor`, as a
/// fractional [`SampleSpan`]: `ln(floor (1 - pole)) / ln(pole)`, the `n` with `pole^n / (1 - pole)`
/// at `floor`.
///
/// It is [`ring`] for a decay whose terms an input can all add with one sign: the sum of `pole^k` for
/// `k >= n` is `pole^n / (1 - pole)`, the most a loop's output holds past the `n`th echo of an input of
/// peak 1 (a full-scale step of a feedback loop reads `1 / (1 - pole)`). The edges are `ring`'s: a
/// `pole` of 0 or less is a span of 0, one of 1 or more gives `SampleSpan::MAX`, and a NaN `pole` gives 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{ring, ring_summed};
/// use tutti_units::Db;
///
/// // A pole of one half sums to twice a term: one more frame than a term takes.
/// let (term, sum) = (ring(0.5, Db::new(-60.0)), ring_summed(0.5, Db::new(-60.0)));
/// assert!((sum.get() - term.get() - 1.0).abs() < 1e-9);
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
