use tutti_units::{Pan, Real};

/// How a pan position is split between a left and a right speaker.
///
/// A source moving from left to right gets quieter in one speaker and louder in the other. The laws
/// differ in how loud the two are in between. See [`pan_gains`] to compute them.
///
/// # Examples
///
/// The centre under each law. Both ends are `(1, 0)` and `(0, 1)` in every law:
///
/// ```
/// use tutti_dsp_spatial::{PanLaw, pan_gains};
/// use tutti_units::Pan;
///
/// let centre = |law| pan_gains::<f64>(Pan::default(), law).0;
/// assert_eq!(centre(PanLaw::Linear), 0.5); // -6 dB
/// assert!((centre(PanLaw::Sine) - 0.5f64.sqrt()).abs() < 1e-12); // -3 dB
/// assert!((centre(PanLaw::Compromise) - 2f64.powf(-0.75)).abs() < 1e-12); // -4.5 dB
///
/// assert!(PanLaw::Sine.is_constant_power());
/// assert!(!PanLaw::Linear.is_constant_power());
/// ```
///
/// # Which law should you use?
///
/// A law of *constant power* puts the centre 3 dB down. It keeps the loudness even when the two
/// speakers carry unrelated sounds, and suits placing a source in a room.
///
/// A law of *constant amplitude* puts the centre 6 dB down. That matches two identical signals
/// adding up in the air. [`Compromise`](Self::Compromise) sits between the two.
///
/// # The gains
///
/// With `p` the position from -1 (left) to 1 (right):
///
/// | Law | left | right | constant |
/// |---|---|---|---|
/// | [`Linear`](Self::Linear) | `(1 - p) / 2` | `(1 + p) / 2` | amplitude: `left + right = 1` |
/// | [`SquareRoot`](Self::SquareRoot) | `sqrt((1 - p) / 2)` | `sqrt((1 + p) / 2)` | power: `left² + right² = 1` |
/// | [`Sine`](Self::Sine) | `cos(π (1 + p) / 4)` | `sin(π (1 + p) / 4)` | power: `left² + right² = 1` |
/// | [`Compromise`](Self::Compromise) | `sqrt(cos(π (1 + p) / 4) (1 - p) / 2)` | `sqrt(sin(π (1 + p) / 4) (1 + p) / 2)` | neither: the geometric mean of `Sine` and `Linear` |
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PanLaw {
    /// Constant amplitude: the gains sum to 1, so the centre is 0.5 on each side.
    Linear,
    /// Constant power by the square root of the linear gains: the centre is `sqrt(1/2)` on each
    /// side.
    SquareRoot,
    /// Constant power by a quarter turn of sine and cosine: the centre is `cos(π/4)` on each side.
    ///
    /// This is the MIDI Default Pan Formula (RP-036, the MIDI Recommended Practice for the default
    /// pan law).
    Sine,
    /// The "-4.5 dB" law of mixers, between constant power and constant amplitude.
    ///
    /// Each gain is the geometric mean of [`Sine`](Self::Sine)'s and [`Linear`](Self::Linear)'s, so
    /// the centre is `2^(-3/4)` on each side, 4.515 dB down. That is half way in decibels between
    /// -3.01 dB and -6.02 dB.
    ///
    /// It holds neither power nor amplitude constant. At the centre the squares of the gains sum to
    /// 0.71, 1.5 dB under the power laws, and the gains themselves to 1.19.
    Compromise,
}

impl PanLaw {
    /// Returns `true` if the squares of the two gains sum to 1 at every position.
    ///
    /// `Linear` holds the sum of the gains constant instead, and `Compromise` holds neither. See
    /// [`PanLaw`] for an example.
    #[must_use]
    pub const fn is_constant_power(self) -> bool {
        match self {
            Self::Linear | Self::Compromise => false,
            Self::SquareRoot | Self::Sine => true,
        }
    }
}

/// Returns the `(left, right)` gains that place a mono source at `pan` under `law`.
///
/// Multiply the source by each gain to get the two speaker signals. `F` is the sample type of your
/// audio. The hard ends are exact in every law.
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
    // The quarter turn, with the hard ends exact: `cos` of a quarter turn is not quite 0.
    let quarter_turn = || {
        if pan == Pan::LEFT {
            (F::ONE, F::ZERO)
        } else if pan == Pan::RIGHT {
            (F::ZERO, F::ONE)
        } else {
            let angle = F::PI * F::lit(0.5) * right;
            (angle.cos(), angle.sin())
        }
    };
    match law {
        PanLaw::Linear => (left, right),
        PanLaw::SquareRoot => (left.sqrt(), right.sqrt()),
        PanLaw::Sine => quarter_turn(),
        PanLaw::Compromise => {
            let (cos, sin) = quarter_turn();
            ((cos * left).sqrt(), (sin * right).sqrt())
        }
    }
}

/// Returns the `(left, right)` gains of a mixer strip's balance control at `b`.
///
/// A balance turns down the side it moves away from and leaves the other at full level. Use it on a
/// signal that is already stereo; use [`pan_gains`] to place a mono one.
///
/// `b` runs from -1 (left) to 1 (right): `left = min(1, 1 - b)` and `right = min(1, 1 + b)`. A
/// value outside that range counts as the nearer end, and NaN as the centre.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::balance_gains_in;
///
/// assert_eq!(balance_gains_in(0.0f64), (1.0, 1.0));
/// assert_eq!(balance_gains_in(-0.5f64), (1.0, 0.5)); // turned left: the right side drops
/// assert_eq!(balance_gains_in(1.0f32), (0.0, 1.0));
/// assert_eq!(balance_gains_in(7.0f32), (0.0, 1.0)); // the same as 1
/// assert_eq!(balance_gains_in(f32::NAN), (1.0, 1.0));
/// ```
#[inline]
#[must_use]
pub fn balance_gains_in<F: Real>(b: F) -> (F, F) {
    let one = F::ONE;
    let b = if b < -one {
        -one
    } else if b > one {
        one
    } else {
        b
    };
    let at_most_one = |x: F| if x < one { x } else { one };
    (at_most_one(one - b), at_most_one(one + b))
}

#[cfg(test)]
mod tests;
