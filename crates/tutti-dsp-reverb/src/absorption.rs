//! [`Absorption`]: what a delay line of a feedback loop absorbs on each trip round it.

use core::num::NonZeroUsize;

use tutti_units::{PerTripDecay, SampleRate, Seconds};

/// The largest pole a design makes: `1 - 2^-24`, the largest `f32` below one.
const MAX_POLE: f64 = 1.0 - 1.0 / 16_777_216.0;

/// Why an [`Absorption`] cannot be designed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AbsorptionError {
    /// A decay time is zero, negative or NaN: a reverberation time is above zero (infinite is
    /// the loop that never decays).
    #[error("a decay time must be above zero, not {0:?}")]
    Decay(Seconds),
    /// The decay time at Nyquist is longer than at DC: the loop filter is a low-pass, so the highs
    /// die first.
    #[error("the decay at Nyquist ({high:?}) is longer than at DC ({low:?})")]
    HighLongerThanLow {
        /// The decay time at DC.
        low: Seconds,
        /// The decay time at Nyquist.
        high: Seconds,
    },
}

/// The filter that a feedback delay network puts after each of its delay lines
/// (Julius O. Smith, *Physical Audio Signal Processing*, "Feedback Delay Networks"; Jot and
/// Chaigne, "Digital Delay Networks for Designing Artificial Reverberators", 1991): a gain `g`
/// and a one-pole low-pass, `H(z) = g (1 - p) / (1 - p z^-1)`, whose gain is `g` at DC and
/// `g (1 - p) / (1 + p)` at Nyquist.
///
/// A signal that goes round a loop of `M` frames through `H` loses `20 log10 |H|` dB a trip, and
/// the reverberation time `T60` is the time to lose 60 dB, so at a frequency where the filter has
/// gain `h` the decay is `T60 = -3 M / (fs log10 h)` (PASP, "Feedback Delay Networks": `g_i =
/// 10^(-3 M_i T / T60(0))`). [`from_rt60`](Self::from_rt60) inverts that at the two ends of the
/// spectrum, the DC gain from the decay at DC and the pole from the decay at Nyquist. Jot's own
/// pole is the first-order expression of the same two conditions; this one solves
/// `(1 - p) / (1 + p) = g_nyquist / g` exactly, so both ends of the spectrum decay as asked.
///
/// A loop of lines, each absorbing for its own length `M_i` and the same decay times, decays at
/// one rate at every length: the time to fall 60 dB does not depend on which line a signal is in.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_reverb::Absorption;
/// use tutti_units::{SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let line = NonZeroUsize::new(1_000).unwrap();
/// let absorption =
///     Absorption::from_rt60(line, Seconds::new(2.0), Seconds::new(0.5), rate).unwrap();
/// let [dc, nyquist] = absorption.rt60(line, rate);
/// assert!((dc.get() - 2.0).abs() < 1e-9 && (nyquist.get() - 0.5).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Absorption {
    gain: PerTripDecay,
    pole: f64,
}

impl Absorption {
    /// The loop that loses nothing: a gain of just under one (`1 - 2^-53`, the closest a
    /// [`PerTripDecay`] gets) and no damping.
    pub const LOSSLESS: Self = Self {
        gain: PerTripDecay::LONGEST,
        pole: 0.0,
    };

    /// A gain `gain` at DC and a one-pole damping `pole` in `0..1`, the filter `gain (1 - pole) / (1 -
    /// pole z^-1)`. `None` for a pole outside `0..1` or NaN: a pole is a coefficient the
    /// recurrence runs and never clamps.
    #[must_use]
    pub fn new(gain: PerTripDecay, pole: f64) -> Option<Self> {
        (0.0..1.0).contains(&pole).then_some(Self { gain, pole })
    }

    /// The absorption that gives a loop of `delay` frames the decay times `low` at DC and `high` at
    /// Nyquist (the time to fall 60 dB): `g = 10^(-3 M / (T_low fs))` and the pole `p = (1 - r) / (1 +
    /// r)` of `r = 10^(-3 M / fs (1 / T_high - 1 / T_low))`. A `low` of infinity is the loop that
    /// never decays ([`LOSSLESS`](Self::LOSSLESS)'s gain).
    ///
    /// # Errors
    ///
    /// [`AbsorptionError::Decay`] for a time that is not above zero, and
    /// [`AbsorptionError::HighLongerThanLow`] for `high > low`.
    ///
    /// A decay at Nyquist so much shorter than at DC that the pole would pass `1 - 2^-24` (the
    /// loop then loses 150 dB a trip at Nyquist) gets that pole, which an `f32` still holds.
    pub fn from_rt60(
        delay: NonZeroUsize,
        low: Seconds,
        high: Seconds,
        rate: SampleRate,
    ) -> Result<Self, AbsorptionError> {
        for t in [low, high] {
            // `!(t > 0)` is also true for a NaN.
            if t.get().is_nan() || t.get() <= 0.0 {
                return Err(AbsorptionError::Decay(t));
            }
        }
        if high > low {
            return Err(AbsorptionError::HighLongerThanLow { low, high });
        }
        Ok(Self::from_decade_rates(
            delay,
            3.0 / low.get(),
            3.0 / high.get(),
            rate,
        ))
    }

    /// The absorption of a loop of `delay` frames that falls `low` decades (60 dB each) a second at DC
    /// and `high` at Nyquist, `high >= low >= 0`: what [`from_rt60`](Self::from_rt60) designs from
    /// (`3 / T60`), and what a reverb ramps, since a decay time that moves in a line passes through
    /// every rate between.
    pub(crate) fn from_decade_rates(
        delay: NonZeroUsize,
        low: f64,
        high: f64,
        rate: SampleRate,
    ) -> Self {
        // The decades the loop loses a trip at each end.
        let per_trip = |decades_a_second: f64| decades_a_second * delay.get() as f64 / rate.get();
        let (at_dc, at_nyquist) = (per_trip(low), per_trip(high));
        let gain = PerTripDecay::clamped(libm::pow(10.0, -at_dc));
        // `high` falls at least as fast as `low`, so `at_nyquist >= at_dc` and `r` is in `(0, 1]`.
        let r = libm::pow(10.0, at_dc - at_nyquist);
        // A pole closer to one than the largest `f32` below one is no pole an `f32` holds, so a
        // Nyquist decay that short is held to this pole: some 150 dB down a trip at Nyquist.
        let pole = ((1.0 - r) / (1.0 + r)).min(MAX_POLE);
        Self { gain, pole }
    }

    /// The gain at DC.
    #[must_use]
    pub fn gain(&self) -> PerTripDecay {
        self.gain
    }

    /// The pole of the low-pass, in `0..1`; 0 is none.
    #[must_use]
    pub fn pole(&self) -> f64 {
        self.pole
    }

    /// The magnitude `|H|` at `omega` radians a frame: `g (1 - p) / sqrt(1 - 2 p cos w + p^2)`.
    #[must_use]
    pub fn magnitude(&self, omega: f64) -> f64 {
        let p = self.pole;
        // `1 - 2 p cos w + p^2` as `(1 - p)^2 + 4 p sin^2(w / 2)`: no cancellation for a pole near one.
        let half = libm::sin(0.5 * omega);
        let norm = libm::sqrt((1.0 - p) * (1.0 - p) + 4.0 * p * half * half);
        self.gain.get() * (1.0 - p) / norm
    }

    /// The group delay of the low-pass at DC, `p / (1 - p)` frames: what each trip takes beyond the
    /// line, which the decay formula leaves out. At a pole of 0.9 on a line of 1000 frames it is
    /// 9 frames, a 0.9% longer decay than `T60` states.
    #[must_use]
    pub fn dc_group_delay(&self) -> f64 {
        self.pole / (1.0 - self.pole)
    }

    /// The decay times a loop of `delay` frames has with this absorption, at DC and at Nyquist:
    /// `-3 M / (fs log10 |H|)`. A frequency where the loop keeps all it carries never decays,
    /// which is infinity.
    #[must_use]
    pub fn rt60(&self, delay: NonZeroUsize, rate: SampleRate) -> [Seconds; 2] {
        [0.0, core::f64::consts::PI]
            .map(|omega| rt60_from_magnitude(self.magnitude(omega), delay, rate))
    }
}

/// The decay time of a loop of `delay` frames that keeps `magnitude` of what it carries each trip.
pub(crate) fn rt60_from_magnitude(
    magnitude: f64,
    delay: NonZeroUsize,
    rate: SampleRate,
) -> Seconds {
    // The loop that keeps all it carries, as far as a `PerTripDecay` can say, never falls.
    let decades = libm::log10(magnitude);
    Seconds::new(
        if magnitude >= PerTripDecay::LONGEST.get() || decades.is_nan() {
            f64::INFINITY
        } else {
            -3.0 * delay.get() as f64 / (rate.get() * decades)
        },
    )
}

#[cfg(test)]
mod tests;
