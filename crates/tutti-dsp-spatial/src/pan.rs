//! [`PanLaw`] and [`pan_gains`]: the left and right gains that place a mono source at a [`Pan`].

use tutti_units::{Pan, Real};

/// How a [`Pan`] position splits one source over a left and a right speaker: how the two gains trade
/// off between the ends.
///
/// With `p` the position from -1 (left) to 1 (right), the laws are
///
/// | Law | left | right | constant |
/// |---|---|---|---|
/// | [`Linear`](Self::Linear) | `(1 - p) / 2` | `(1 + p) / 2` | amplitude: `left + right = 1` |
/// | [`SquareRoot`](Self::SquareRoot) | `sqrt((1 - p) / 2)` | `sqrt((1 + p) / 2)` | power: `left² + right² = 1` |
/// | [`Sine`](Self::Sine) | `cos(π (1 + p) / 4)` | `sin(π (1 + p) / 4)` | power: `left² + right² = 1` |
///
/// A law that holds the amplitude constant puts the centre 6 dB down on each side, which is the level
/// of two coherent signals summing in the air; a law that holds the power constant puts it 3 dB down,
/// which is the level of two uncorrelated ones. The hard ends are `(1, 0)` and `(0, 1)` in every law.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PanLaw {
    /// Constant amplitude: the gains sum to 1, so the centre is 0.5 on each side.
    Linear,
    /// Constant power by the square root of the linear gains: the centre is `sqrt(1/2)` on each
    /// side.
    SquareRoot,
    /// Constant power by a quarter turn of sine and cosine, the MIDI Default Pan Formula (RP-036, the
    /// MIDI Recommended Practice for the default pan law): the centre is `cos(π/4)` on each side.
    Sine,
}

impl PanLaw {
    /// Whether the squares of the two gains sum to 1 at every position (constant power), as opposed
    /// to their sum (constant amplitude).
    #[must_use]
    pub const fn is_constant_power(self) -> bool {
        match self {
            Self::Linear => false,
            Self::SquareRoot | Self::Sine => true,
        }
    }
}

/// The `(left, right)` gains of `pan` under `law`, in the float `F` the signal runs in.
///
/// The hard ends are exact in every law.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::{PanLaw, pan_gains};
/// use tutti_units::Pan;
///
/// let (left, right) = pan_gains::<f64>(Pan::LEFT, PanLaw::Sine);
/// assert_eq!((left, right), (1.0, 0.0));
///
/// // Constant power: the squares sum to 1 wherever the source sits.
/// let (left, right) = pan_gains::<f64>(Pan::new(0.3).unwrap(), PanLaw::SquareRoot);
/// assert!((left * left + right * right - 1.0).abs() < 1e-15);
/// ```
#[inline]
#[must_use]
pub fn pan_gains<F: Real>(pan: Pan, law: PanLaw) -> (F, F) {
    let p = F::from_unit(pan);
    let half = F::lit(0.5);
    let (left, right) = ((F::ONE - p) * half, (F::ONE + p) * half);
    match law {
        PanLaw::Linear => (left, right),
        PanLaw::SquareRoot => (left.sqrt(), right.sqrt()),
        PanLaw::Sine => {
            if pan == Pan::LEFT {
                (F::ONE, F::ZERO)
            } else if pan == Pan::RIGHT {
                (F::ZERO, F::ONE)
            } else {
                let angle = F::PI * F::lit(0.5) * right;
                (angle.cos(), angle.sin())
            }
        }
    }
}

#[cfg(test)]
mod tests;
