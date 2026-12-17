//! The pair of feedback paths that feed one loop, bounded together.

use tutti_units::Feedback;

/// Returns the pair `(direct, cross)`, scaled down together if needed, keeping their
/// ratio, so that their sum is at most [`Feedback::MAX_STABLE`] (to within `f64`
/// rounding).
///
/// Use it when two feedback paths feed the same loop, as in a stereo delay with
/// cross-feedback: each at the maximum would give a combined 1.98, and the loop would
/// grow without end. A pair already within the limit is returned unchanged. `Feedback` has no
/// `+` or `*`, because the result could leave the range, so this is how two paths are scaled.
///
/// ```
/// use tutti_dsp_delay_line::stable_pair;
/// use tutti_units::Feedback;
///
/// let (direct, cross) = stable_pair(Feedback::MAX_STABLE, Feedback::MAX_STABLE);
/// assert!((direct.get() + cross.get() - 0.99).abs() < 1e-12);
/// assert_eq!(direct, cross);
/// ```
#[inline]
#[must_use]
pub fn stable_pair(direct: Feedback, cross: Feedback) -> (Feedback, Feedback) {
    let total = direct.get() + cross.get();
    if total <= Feedback::MAX_STABLE.get() {
        return (direct, cross);
    }
    let scale = Feedback::MAX_STABLE.get() / total;
    (
        Feedback::clamped(direct.get() * scale),
        Feedback::clamped(cross.get() * scale),
    )
}

#[cfg(test)]
mod tests;
