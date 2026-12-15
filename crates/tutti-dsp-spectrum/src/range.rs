//! The bounds of a `RangeBounds<usize>` over a length.

use core::ops::{Bound, Range, RangeBounds};

/// `range` as a `start..end` over `len`, panicking as a slice's index does if it is out of bounds.
#[track_caller]
pub(crate) fn resolve(range: &impl RangeBounds<usize>, len: usize) -> Range<usize> {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1).expect("a range start past usize"),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e.checked_add(1).expect("a range end past usize"),
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "range {start}..{end} is out of bounds for {len}"
    );
    start..end
}
