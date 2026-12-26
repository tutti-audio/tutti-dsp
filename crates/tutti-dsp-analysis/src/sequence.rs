use core::ops::Range;

/// Returns the middle value of `values`, or `None` if there are none.
///
/// For an even count it is the mean of the middle two. It reorders `values` and does not allocate.
/// A single wild value does not move a median, which is why it is used to smooth curves.
///
/// Values are ordered by [`f64::total_cmp`], which puts a NaN below or above every number,
/// depending on its sign bit. A median that lands on a NaN is NaN.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::median;
///
/// assert_eq!(median(&mut [9.0f32, 1.0, 5.0, 3.0, 7.0]), Some(5.0));
/// assert_eq!(median(&mut [4.0f32, 1.0, 3.0, 2.0]), Some(2.5));
/// assert_eq!(median::<f32>(&mut []), None);
/// ```
pub fn median<T: Copy + Into<f64>>(values: &mut [T]) -> Option<f64> {
    let len = values.len();
    if len == 0 {
        return None;
    }
    let mid = len / 2;
    let (lower, upper, _) =
        values.select_nth_unstable_by(mid, |a, b| (*a).into().total_cmp(&(*b).into()));
    let upper: f64 = (*upper).into();
    if len % 2 == 1 {
        return Some(upper);
    }
    let below = lower
        .iter()
        .map(|&v| v.into())
        .fold(f64::NEG_INFINITY, |a: f64, b: f64| {
            if b.total_cmp(&a).is_gt() { b } else { a }
        });
    Some((below + upper) / 2.0)
}

/// Returns the positions in `within` where `values` has a peak.
///
/// A peak is above the value before it and not below the value after. So a flat top is reported
/// once, at its first position. A NaN is never a peak.
///
/// The first and last values need only their one neighbour. Neighbours outside `within` are still
/// compared, and positions past the end are skipped.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::local_maxima;
///
/// let curve = [0, 3, 1, 1, 4, 4, 2];
/// let peaks: Vec<usize> = local_maxima(&curve, 0..curve.len()).collect();
/// assert_eq!(peaks, [1, 4]);
/// ```
pub fn local_maxima<T: PartialOrd + Copy>(
    values: &[T],
    within: Range<usize>,
) -> impl Iterator<Item = usize> + '_ {
    let end = within.end.min(values.len());
    (within.start..end.max(within.start)).filter(move |&i| {
        (i == 0 || values[i] > values[i - 1])
            && (i + 1 == values.len() || values[i] >= values[i + 1])
    })
}

#[cfg(test)]
mod tests;
