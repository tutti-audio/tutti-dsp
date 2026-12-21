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
    /// The most a read of this order weighs the frames it reads, as the sum of the weights' absolute
    /// values, at any fraction: the most a read keeps of the peak of its input. It is
    /// `1 + 2 N` for `N` the magnitude of the weights below zero, so a read with none (order 1)
    /// keeps 1, and the figures are `1`, `5/4`, `5/4`, `89/64`, `89/64`, `381/256`, `381/256` for
    /// orders 1 to 7.
    ///
    /// Inside the interval a read centres on (the delay between the middle two nodes of an odd
    /// order, and in the interval one before the middle node for an even one) each weight keeps one
    /// sign, so the sum is a polynomial of the fraction `t` that rises to `t = 1/2` and falls from it (the
    /// tests check it on a grid of 4096 fractions), where the weights are products of odd multiples of one half. The cubic Hermite read
    /// ([`InterpolationMode::CubicHermite`](crate::InterpolationMode::CubicHermite)) weighs `1 + t (1 - t)`,
    /// at most `5/4` too. Every read the line offers is centred (a delay near the newest frame
    /// reads a lower order, see [`InterpolationMode::Lagrange`](crate::InterpolationMode::Lagrange)), so these figures hold at every delay.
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
