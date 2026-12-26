use tutti_units::Unit;

/// The order of a Lagrange interpolation, from 1 to 7.
///
/// It is the `order` of [`InterpolationMode::Lagrange`](crate::InterpolationMode::Lagrange). A read
/// combines `order + 1` stored frames, and order 1 is the same as a linear read.
///
/// A higher order keeps more treble and costs more. The upper limit keeps the cost of a read
/// small. [`new`](Self::new) returns `None` outside `1..=7` and never clamps.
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
    /// Returns how many times louder than its input a read of this order can peak, at worst.
    ///
    /// It matters in a feedback loop: over 1, one pass can raise a peak. For orders 1 to 7 the values
    /// are 1, 5/4, 5/4, 89/64, 89/64, 381/256 and 381/256, at every delay.
    ///
    /// # Background
    ///
    /// The figure is the sum of the absolute values of a read's weights, at the worst fraction of a
    /// frame. That is `1 + 2N`, where `N` is the total size of the negative weights.
    ///
    /// In the interval a centred read covers, each weight keeps one sign. So the sum is a polynomial of
    /// the fraction, and it peaks at one half.
    ///
    /// The cubic Hermite read weighs `1 + t (1 - t)`, at most 5/4 too. A read near the newest frame uses
    /// a lower, centred order, so these figures hold there as well.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::LagrangeOrder;
    ///
    /// assert_eq!(LagrangeOrder::MIN.weight_sum(), 1.0);
    /// assert_eq!(LagrangeOrder::MID.weight_sum(), 1.25);
    /// assert_eq!(LagrangeOrder::MAX.weight_sum(), 381.0 / 256.0);
    /// ```
    #[must_use]
    pub const fn weight_sum(self) -> f64 {
        match self.0 {
            1 => 1.0,
            2 | 3 => 1.25,
            4 | 5 => 89.0 / 64.0,
            _ => 381.0 / 256.0,
        }
    }

    /// Order 3, the cubic.
    pub const MID: Self = Self(3);

    /// The most frames a read of any order touches: the highest order plus one.
    pub(crate) const MAX_FRAMES: usize = 8;

    /// The frames before the delay's whole frame that the nodes start at: `(order - 1) / 2`
    /// (integer division), which puts an odd order's delay between its middle two nodes.
    pub(crate) const fn reach(self) -> usize {
        Self::reach_of(self.0)
    }

    /// [`reach`](Self::reach) of the order `order`, `1..=7`.
    pub(crate) const fn reach_of(order: u8) -> usize {
        (order as usize - 1) / 2
    }

    /// The frames beyond the delay's next frame that the nodes reach: the last node is
    /// `order - reach` past the whole frame, and the next frame is one.
    pub(crate) const fn spread(self) -> usize {
        self.0 as usize - self.reach() - 1
    }
}

#[cfg(test)]
mod tests;
