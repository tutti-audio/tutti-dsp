use tutti_units::Feedback;

/// Scales two feedback amounts down, if needed, so that together they stay below runaway.
///
/// Use it when two paths feed one loop, as in a stereo delay with *cross-feedback* (one channel's
/// echo fed into the other). [`Delay`](crate::Delay) does this for you.
///
/// Each may be up to [`Feedback::MAX_STABLE`] (0.99). Together at that setting they would give
/// 1.98, and every echo would be louder than the last.
///
/// [`Feedback`] has no `+` or `*`, because a result could leave its range.
///
/// A pair that sums to at most `MAX_STABLE` is returned unchanged. Otherwise both are scaled by the
/// same factor to sum to it, to within `f64` rounding.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::stable_pair;
/// use tutti_units::Feedback;
///
/// let (direct, cross) = stable_pair(Feedback::MAX_STABLE, Feedback::MAX_STABLE);
/// assert!((direct.get() + cross.get() - 0.99).abs() < 1e-12);
/// assert_eq!(direct, cross);
///
/// let quiet = Feedback::new(0.25).unwrap();
/// assert_eq!(stable_pair(quiet, quiet), (quiet, quiet));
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
