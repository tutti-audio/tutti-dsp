//! [`LagrangeOrder`]: the order of a Lagrange read.

use tutti_units::Unit;

/// The order of a Lagrange read, `1..=7`: the degree of the polynomial through the order plus one
/// frames. Order 1 is the linear read.
///
/// The cap keeps the read a fixed, small number of operations on the audio thread. [`new`](Self::new)
/// refuses anything else and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::LagrangeOrder;
///
/// assert_eq!(LagrangeOrder::new(3).map(LagrangeOrder::get), Some(3));
/// assert_eq!(LagrangeOrder::new(0), None);
/// assert_eq!(LagrangeOrder::new(8), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 7))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct LagrangeOrder(u8);

impl LagrangeOrder {
    /// Order 3, the cubic.
    pub const MID: Self = Self(3);

    /// The most frames a read of any order touches: the highest order plus one.
    pub(crate) const MAX_FRAMES: usize = 8;

    /// The frames before the delay's whole frame that the nodes start at: `(order - 1) / 2`
    /// (integer division), which puts an odd order's delay between its middle two nodes.
    pub(crate) const fn reach(self) -> usize {
        (self.0 as usize - 1) / 2
    }

    /// The frames beyond the delay's next frame that the nodes reach: the last node is
    /// `order - reach` past the whole frame, and the next frame is one.
    pub(crate) const fn spread(self) -> usize {
        self.0 as usize - self.reach() - 1
    }
}

#[cfg(test)]
mod tests;
