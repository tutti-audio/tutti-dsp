use crate::Law;
use tutti_units::{Real, Samples};

/// The two volumes of a crossfade: one sound fading out while another fades in.
///
/// The *gain* of a sound is the number its samples are multiplied by. Pick by whether the two
/// sounds are *in phase* (the same signal, moving together):
///
/// - In phase, such as one recording before and after a change:
///   [`EqualAmplitude`](Self::EqualAmplitude) or [`RaisedCosine`](Self::RaisedCosine). The gains
///   add to 1.
/// - Not in phase, or unknown, such as two different sounds or the two ends of a loop:
///   [`EqualPower`](Self::EqualPower). The squares of the gains add to 1, so the loudness stays
///   even.
///
/// # Examples
///
/// Halfway through, an equal-power fade has both at about 0.707, and an equal-amplitude one at 0.5:
///
/// ```
/// use tutti_dsp_interpolation::FadeLaw;
///
/// let (a, _) = FadeLaw::EqualPower.gains_at::<f64>(0.5);
/// assert!((a - 0.707_106_78).abs() < 1e-8);
/// assert_eq!(FadeLaw::EqualAmplitude.gains_at::<f64>(0.5), (0.5, 0.5));
/// ```
///
/// # Positions
///
/// The gains depend on the fade's position `x = (k + 1) / (n + 1)` at frame `k` of an `n`-frame
/// fade. `x` is strictly between 0 and 1, so no frame of the fade is wholly the old or wholly the
/// new sound, and the two gains mirror each other. `EqualAmplitude` and `EqualPower` shape `x` with
/// a [`Law::Smootherstep`] first, and `RaisedCosine` uses it as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FadeLaw {
    /// Gains `(1 - s, s)`, where `s` is the smootherstep of the position, so they add to 1. The
    /// default.
    ///
    /// For signals in phase, which add in amplitude: an equal-power fade would raise the level by
    /// up to 3 dB in the middle. A fade from or to silence uses one side of it.
    #[default]
    EqualAmplitude,
    /// Gains `(cos(pi s / 2), sin(pi s / 2))`, so their squares add to 1.
    ///
    /// For signals not known to be in phase (a swap to another source, the seam of a sample loop),
    /// which add in power.
    EqualPower,
    /// Gains `((1 + cos(pi x)) / 2, (1 - cos(pi x)) / 2)` of the position `x`: the two halves of
    /// the Hann window.
    ///
    /// For signals in phase; the gains add to 1. They leave the ends faster than
    /// [`EqualAmplitude`](Self::EqualAmplitude)'s, and their second derivative is not zero there.
    RaisedCosine,
}

impl FadeLaw {
    /// Returns `(out, in)`, the two gains at frame `k` of a fade `n` frames long.
    ///
    /// Both are between 0 and 1. `k` counts from 0 to `n - 1`.
    ///
    /// # Panics
    ///
    /// In debug builds, if `k >= n`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::FadeLaw;
    /// use tutti_units::Samples;
    ///
    /// // The middle frame of a three-frame fade.
    /// let gains = FadeLaw::EqualAmplitude.gains::<f64>(Samples::new(1), Samples::new(3));
    /// assert_eq!(gains, (0.5, 0.5));
    /// ```
    #[inline]
    #[must_use]
    pub fn gains<F: Real>(self, k: Samples, n: Samples) -> (F, F) {
        let (k, n) = (k.get(), n.get());
        debug_assert!(k < n, "frame {k} of a {n}-frame fade");
        self.gains_at((k + 1) as f64 / (n + 1) as f64)
    }

    /// Returns `(out, in)`, the two gains at `position` of a fade.
    ///
    /// `position` 0 is the outgoing sound alone, `(1, 0)`, and 1 the incoming one, `(0, 1)`,
    /// exactly. A position outside 0 to 1 reads as the nearest end, and NaN as 0.
    /// [`gains`](Self::gains) is this at `(k + 1) / (n + 1)`, so the two agree to the bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::FadeLaw;
    ///
    /// let (out, incoming) = FadeLaw::EqualPower.gains_at::<f64>(0.5);
    /// assert!((out - incoming).abs() < 1e-15);
    /// assert!((out - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15);
    /// assert_eq!(FadeLaw::EqualPower.gains_at::<f64>(1.0), (0.0, 1.0));
    /// ```
    #[inline]
    #[must_use]
    pub fn gains_at<F: Real>(self, position: f64) -> (F, F) {
        // A comparison with NaN is false, so NaN takes the `0.0` arm.
        let x = if position > 0.0 {
            position.min(1.0)
        } else {
            0.0
        };
        // The cosine of a quarter turn is not exactly 0, so the ends are returned as they are.
        if x == 0.0 {
            return (F::ONE, F::ZERO);
        }
        if x == 1.0 {
            return (F::ZERO, F::ONE);
        }
        let x = F::from_design(x);
        let unit = |g: F| g.clamp(F::ZERO, F::ONE);
        match self {
            Self::EqualAmplitude => {
                let s = Law::Smootherstep.eval_in(x);
                (unit(F::ONE - s), unit(s))
            }
            Self::EqualPower => {
                let a = Law::Smootherstep.eval_in(x) * F::lit(core::f64::consts::FRAC_PI_2);
                (unit(a.cos()), unit(a.sin()))
            }
            Self::RaisedCosine => {
                let cos = (x * F::lit(core::f64::consts::PI)).cos();
                let incoming = unit((F::ONE - cos) * F::lit(0.5));
                (unit(F::ONE - incoming), incoming)
            }
        }
    }
}

#[cfg(test)]
mod tests;
