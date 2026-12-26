use tutti_units::Feedback;

/// Scales two feedback amounts down, if needed, so that together they stay below runaway.
///
/// Use it when two paths feed the same loop, as in a stereo delay with cross-feedback (one
/// channel's echo fed into the other). Each may be up to
/// [`Feedback::MAX_STABLE`] (0.99), and at that setting together they would give 1.98, so every
/// echo would be louder than the last. [`Delay`](crate::Delay) does this for you.
///
/// If `direct + cross` is at most `MAX_STABLE`, the pair is returned unchanged. Otherwise both are
/// scaled by the same factor so that they sum to `MAX_STABLE`, to within `f64` rounding.
/// `Feedback` has no `+` or `*`, because a result could leave its range.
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
