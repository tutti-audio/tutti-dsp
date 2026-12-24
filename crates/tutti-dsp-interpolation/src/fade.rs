use crate::Law;
use tutti_units::{Real, Samples};

/// The two gains of a crossfade: how the gains of an outgoing and an incoming signal change
/// during it.
///
/// [`EqualAmplitude`](Self::EqualAmplitude) and [`RaisedCosine`](Self::RaisedCosine) gains sum to
/// 1: use one when the two signals are the same sound (in phase). [`EqualPower`](Self::EqualPower)
/// gains have squares that sum to 1: use it when they are different sounds, or you do not know, so
/// the loudness stays constant.
///
/// The gains are a function of the fade's position `x = (k + 1) / (n + 1)` at frame `k` of an
/// `n`-frame fade: through a smootherstep curve ([`Law::Smootherstep`]) for `EqualAmplitude` and
/// `EqualPower`, and directly for `RaisedCosine`. `x` is strictly between 0 and 1: no frame of the fade is wholly the old signal or wholly the new one, and the outgoing and
/// incoming gains mirror each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FadeLaw {
    /// The gains are `(1 - s, s)`, where `s` is the smootherstep of the position, so they sum to
    /// one. Right for signals in phase (the same source before and after a change), which add
    /// in amplitude; an equal-power fade would raise the level by up to 3 dB mid-fade. A fade
    /// from or to silence uses one side of it.
    #[default]
    EqualAmplitude,
    /// The gains are `(cos(pi s / 2), sin(pi s / 2))`, so the squares of the gains sum to one.
    /// Right for signals not known to be in phase (a swap to another source, a sample's loop
    /// seam), which add in power.
    EqualPower,
    /// The gains are `((1 + cos(pi x)) / 2, (1 - cos(pi x)) / 2)` of the position `x` itself, so
    /// they sum to one: the Hann window's two halves. Right for signals in phase. Its gains leave
    /// the ends faster than [`EqualAmplitude`](Self::EqualAmplitude)'s, and its second derivative
    /// is not zero there.
    RaisedCosine,
}

impl FadeLaw {
    /// Returns `(out, in)`, the gains of the outgoing and the incoming signal at frame `k` of a
    /// fade `n` frames long, where `k` is below `n`, in the float `F` the signal runs in. Both
    /// are in `0..=1`.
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
    /// let (out, incoming) = FadeLaw::EqualAmplitude.gains::<f64>(Samples::new(1), Samples::new(3));
    /// // Halfway through a three-frame fade each side is at half.
    /// assert_eq!(out, 0.5);
    /// assert_eq!(incoming, 0.5);
    /// ```
    #[inline]
    #[must_use]
    pub fn gains<F: Real>(self, k: Samples, n: Samples) -> (F, F) {
        let (k, n) = (k.get(), n.get());
        debug_assert!(k < n, "frame {k} of a {n}-frame fade");
        self.gains_at((k + 1) as f64 / (n + 1) as f64)
    }

    /// Returns `(out, in)`, the gains of the outgoing and the incoming signal at `position` of a
    /// fade, in the float `F` the signal runs in. Both are in `0..=1`.
    ///
    /// `position` is `0` for the outgoing signal alone and `1` for the incoming one alone, and
    /// those two ends are exact: `(1, 0)` and `(0, 1)`. A position outside `0..=1` reads as the
    /// nearest end, and NaN as `0`. [`gains`](Self::gains) is this at `(k + 1) / (n + 1)`, so
    /// the two agree bit for bit.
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
