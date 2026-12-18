//! The two gains of a crossfade.

use tutti_curve::Law;
use tutti_units::{Real, Samples};

/// How the gains of an outgoing and an incoming signal change during a crossfade.
///
/// [`EqualAmplitude`](Self::EqualAmplitude) gains sum to 1: use it when the two signals are the
/// same sound (in phase). [`EqualPower`](Self::EqualPower) gains have squares that sum to 1: use
/// it when they are different sounds, or you do not know, so the loudness stays constant.
///
/// Both gains follow a smootherstep curve ([`Law::Smootherstep`]) of the fade's position
/// `x = (k + 1) / (n + 1)` at frame `k` of an `n`-frame fade, so `x` is strictly between 0 and
/// 1: no frame of the fade is wholly the old signal or wholly the new one, and the outgoing and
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
        let s = Law::Smootherstep.eval_in(F::from_design((k + 1) as f64 / (n + 1) as f64));
        let unit = |g: F| g.clamp(F::ZERO, F::ONE);
        match self {
            Self::EqualAmplitude => (unit(F::ONE - s), unit(s)),
            Self::EqualPower => {
                let a = s * F::lit(core::f64::consts::FRAC_PI_2);
                (unit(a.cos()), unit(a.sin()))
            }
        }
    }
}

#[cfg(test)]
mod tests;
