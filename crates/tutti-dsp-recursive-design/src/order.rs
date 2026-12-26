use tutti_units::Unit;

/// How steep a filter is: its *order*, the number of its poles, from 1 to 16.
///
/// Each step of order adds 6 dB of cut for each doubling of the frequency past the cutoff (20 dB
/// per tenfold). A higher order costs more, one second-order section for each two steps.
///
/// A Butterworth filter of order `N` falls `20 N` dB per decade, and Chebyshev and elliptic filters
/// of the same order at least as fast.
///
/// # Examples
///
/// [`new`](Self::new) refuses what is not an order, and never clamps:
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
    /// Returns the number of second-order sections a filter of this order has: `ceil(N / 2)`.
    ///
    /// An odd order starts with a first-order section.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::Order;
    ///
    /// assert_eq!(Order::new(5).unwrap().sections(), 3);
    /// ```
    #[must_use]
    pub const fn sections(self) -> usize {
        (self.0 as usize).div_ceil(2)
    }
}

#[cfg(test)]
mod tests;
