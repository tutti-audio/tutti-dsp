//! Order statistics and peak picking over a sequence of values: the median of a set, and the
//! local maxima of a curve.

use core::ops::Range;

/// The median of `values`, reordering them: the middle value for an odd count and the mean of the
/// middle two for an even count; `None` for no values. It is selection, `O(n)` and in place, so it
/// does not allocate.
///
/// A NaN sorts above every number under [`f64::total_cmp`], so a median that lands on one is NaN;
/// a caller that cannot tolerate a NaN refuses it first.
///
/// ```
/// use tutti_dsp_analysis::median;
///
/// assert_eq!(median(&mut [9.0f32, 1.0, 5.0, 3.0, 7.0]), Some(5.0));
/// assert_eq!(median(&mut [4.0f32, 1.0, 3.0, 2.0]), Some(2.5));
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

/// The indices in `within` that are local maxima of `values`: strictly above
/// the value before and not below the value after, so a plateau reports its
/// first index. The first value has no value before it, so it needs only
/// not to be below the next; the last has none after, so it needs only to be
/// above the one before. A value that compares false with a neighbour (a NaN) is
/// never a maximum. Indices at or past the end of `values` are skipped, and
/// neighbours outside `within` are still read.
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
