//! A circular correlation read as signed lags.

use tutti_units::{Real, Samples};

/// A refusal from [`LagView::new`]: the lags asked do not fit the correlation without one
/// aliasing another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
#[error(
    "{negative} negative lags, lag 0 and {positive} positive lags need {} points, not {len}",
    .negative + .positive + 1
)]
pub struct LagViewError {
    /// The negative lags asked for.
    pub negative: usize,
    /// The positive lags asked for.
    pub positive: usize,
    /// The length of the circular correlation.
    pub len: usize,
}

/// The strongest lag of a [`LagView`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagPeak<F> {
    /// Where the maximum sits, in whole samples. Signed, where [`Samples`] is a count.
    pub lag: isize,
    /// The correlation there.
    pub value: F,
}

/// The circular result of a `Correlator` (`out[k mod size]`, the negative
/// lags wrapped to the end) read as lags: positive lags from the start, negative lags from the
/// end.
///
/// The view holds the lags `-negative..=positive`. For a correlation of `a` against `b` that is
/// linear (a transform of `a.len() + b.len() - 1` points or more), `positive` is `a.len() - 1` and
/// `negative` is `b.len() - 1`; a smaller extent reads only the short lags and leaves out the
/// ones a short transform aliased. A **positive lag `k` means `a` is a delayed copy of `b`**.
///
/// ```
/// use tutti_dsp_analysis::LagView;
/// use tutti_units::Samples;
///
/// // `a = [1, 2, 3]` against `b = [0, 1, 0.5]` on 8 points: lags -2..=2 are 0.5, 2, 3.5, 3 and 0.
/// let circular = [3.5f64, 3.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0];
/// let lags = LagView::new(&circular, Samples::new(2), Samples::new(2))?;
/// assert_eq!(lags.at(-2), Some(0.5));
/// assert_eq!(lags.at(1), Some(3.0));
/// assert_eq!(lags.at(3), None);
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
    /// The lags `-negative..=positive` of `circular`.
    ///
    /// # Errors
    ///
    /// [`LagViewError`] when `negative + positive + 1` is more than the length of `circular`: two
    /// of the lags would be one point.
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

    /// The most negative lag in the view.
    #[must_use]
    pub fn min_lag(&self) -> isize {
        -(self.negative as isize)
    }

    /// The most positive lag in the view.
    #[must_use]
    pub fn max_lag(&self) -> isize {
        self.positive as isize
    }

    /// The correlation at `lag`, or `None` outside `min_lag..=max_lag`.
    #[must_use]
    pub fn at(&self, lag: isize) -> Option<F> {
        if !(self.min_lag()..=self.max_lag()).contains(&lag) {
            return None;
        }
        let index = lag.rem_euclid(self.circular.len() as isize) as usize;
        self.circular.get(index).copied()
    }

    /// The largest value over lags `-max_lag..=max_lag`, the lowest lag on a tie. A bound beyond the
    /// view is clamped to it. `None` when the window holds no lag, or only NaNs: a NaN is never the
    /// largest.
    #[must_use]
    pub fn peak_within(&self, max_lag: Samples) -> Option<LagPeak<F>> {
        let (lo, hi) = self.window(max_lag);
        (lo..=hi)
            .filter_map(|lag| self.at(lag).map(|value| LagPeak { lag, value }))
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
