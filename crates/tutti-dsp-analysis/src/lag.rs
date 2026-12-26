use tutti_units::{Real, Samples};

/// A refusal from [`LagView::new`]: the lags asked do not fit the correlation without one
/// aliasing another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
#[error(
    "{negative} negative lags, lag 0 and {positive} positive lags need {} points, not {len}",
    .negative + .positive + 1
)]
/// The lags asked for do not fit in the correlation.
pub struct LagViewError {
    /// The negative lags asked for.
    pub negative: usize,
    /// The positive lags asked for.
    pub positive: usize,
    /// The length of the correlation.
    pub len: usize,
}

/// The strongest lag of a [`LagView`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagPeak<F> {
    /// The lag, in samples.
    pub lag: isize,
    /// The correlation there.
    pub value: F,
}

/// The result of a correlation, read by lag.
///
/// A *lag* is a shift in time: a positive lag `k` means that signal `a` is `b` delayed by `k`
/// samples. A `Correlator` writes lag `k` at index `k`, with negative lags wrapped to the end. This
/// view does the wrapping for you.
///
/// It holds the lags `-negative..=positive`. All lags of `a` against `b` are
/// `positive = a.len() - 1` and `negative = b.len() - 1`, if the transform had at least
/// `a.len() + b.len() - 1` points. A smaller range reads only the short lags, leaving out those a
/// short transform folded over.
///
/// # Examples
///
/// The correlation of `a = [1, 2, 3]` against `b = [0, 1, 0.5]` on 8 points:
///
/// ```
/// use tutti_dsp_analysis::LagView;
/// use tutti_units::Samples;
///
/// let circular = [3.5f64, 3.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0];
/// let lags = LagView::new(&circular, Samples::new(2), Samples::new(2))?;
/// assert_eq!(lags.get(-2), Some(0.5));
/// assert_eq!(lags.get(1), Some(3.0));
/// assert_eq!(lags.get(3), None);
/// assert_eq!(lags.peak_within(Samples::new(2)).map(|p| p.lag), Some(0));
/// # Ok::<(), tutti_dsp_analysis::LagViewError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagView<'a, F> {
    circular: &'a [F],
    negative: usize,
    positive: usize,
}

impl<'a, F: Real> LagView<'a, F> {
    /// Creates a view of the lags `-negative..=positive` of `circular`.
    ///
    /// See [`LagView`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`LagViewError`] if `negative + positive + 1` is more than the length of `circular`.
    pub fn new(
        circular: &'a [F],
        negative: Samples,
        positive: Samples,
    ) -> Result<Self, LagViewError> {
        let (negative, positive) = (negative.get(), positive.get());
        match negative
            .checked_add(positive)
            .and_then(|n| n.checked_add(1))
        {
            Some(needed) if needed <= circular.len() => Ok(Self {
                circular,
                negative,
                positive,
            }),
            _ => Err(LagViewError {
                negative,
                positive,
                len: circular.len(),
            }),
        }
    }

    /// Returns the most negative lag in the view.
    #[must_use]
    pub fn min_lag(&self) -> isize {
        -(self.negative as isize)
    }

    /// Returns the most positive lag in the view.
    #[must_use]
    pub fn max_lag(&self) -> isize {
        self.positive as isize
    }

    /// Returns the correlation at `lag`, or `None` outside the view.
    ///
    /// See [`LagView`](Self#examples) for an example.
    #[must_use]
    pub fn get(&self, lag: isize) -> Option<F> {
        if !(self.min_lag()..=self.max_lag()).contains(&lag) {
            return None;
        }
        let index = lag.rem_euclid(self.circular.len() as isize) as usize;
        self.circular.get(index).copied()
    }

    /// Returns the largest value among the lags `-max_lag..=max_lag`, the lowest lag on a tie.
    ///
    /// A bound beyond the view is clamped to it. NaNs are skipped, and if only they are there the
    /// result is `None`.
    ///
    /// See [`LagView`](Self#examples) for an example.
    #[must_use]
    pub fn peak_within(&self, max_lag: Samples) -> Option<LagPeak<F>> {
        let (lo, hi) = self.window(max_lag);
        (lo..=hi)
            .filter_map(|lag| self.get(lag).map(|value| LagPeak { lag, value }))
            .filter(|peak| !peak.value.is_nan())
            .fold(None, |best: Option<LagPeak<F>>, next| match best {
                Some(b) if b.value >= next.value => Some(b),
                _ => Some(next),
            })
    }

    /// The lags `peak_within(max_lag)` searches, `-max_lag..=max_lag` clamped to the view.
    pub(crate) fn window(&self, max_lag: Samples) -> (isize, isize) {
        let bound = isize::try_from(max_lag.get()).unwrap_or(isize::MAX);
        (self.min_lag().max(-bound), self.max_lag().min(bound))
    }
}

#[cfg(test)]
mod tests;
