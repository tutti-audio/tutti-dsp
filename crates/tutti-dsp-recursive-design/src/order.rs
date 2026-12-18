use tutti_units::Unit;

/// The order of a prototype filter: the number of its poles, `1..=16`.
///
/// A Butterworth filter of order `N` falls `20 N` dB a decade, and a Chebyshev or an elliptic one
/// of the same order falls at least as steeply. An odd order has one first-order section and the rest second
/// order, so an order makes `ceil(N / 2)` sections. [`new`](Self::new) refuses what is not an order
/// and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::Order;
///
/// assert_eq!(Order::new(4).map(Order::get), Some(4));
/// assert_eq!(Order::new(0), None);
/// assert_eq!(Order::new(17), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 16))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Order(u8);

impl Order {
    /// Returns the number of second-order sections a filter of this order has: `ceil(N / 2)`; the
    /// first section of an odd order is first-order.
    #[must_use]
    pub const fn sections(self) -> usize {
        (self.0 as usize).div_ceil(2)
    }
}

#[cfg(test)]
mod tests;
