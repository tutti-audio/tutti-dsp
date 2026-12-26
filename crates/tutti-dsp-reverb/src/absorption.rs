use core::num::NonZeroUsize;

use crate::MaxDecay;
use tutti_dsp_delay_line::loop_gain;
use tutti_dsp_section::{FirstOrder, Pole};
use tutti_units::{Db, Hz, PerTripDecay, Real, SampleRate, SampleSpan, Seconds};

/// The largest pole a design makes: `1 - 2^-24`, the largest `f32` below one.
const MAX_POLE: f64 = 1.0 - 1.0 / 16_777_216.0;

/// Why an [`Absorption`] cannot be designed, or a decay time is refused.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AbsorptionError {
    /// A decay time is zero, negative, NaN or infinite.
    ///
    /// A reverberation time is finite and above zero; `None` means the echoes never die.
    #[error("a decay time must be above zero, not {0:?}")]
    Decay(Seconds),
    /// The high frequencies were asked to ring longer than the low ones.
    ///
    /// The loop filter is a low-pass, so the highs die first.
    #[error("the decay at Nyquist ({high:?}) is longer than at DC ({low:?})")]
    HighLongerThanLow {
        /// The decay time of the low frequencies, `None` for no limit.
        low: Option<Seconds>,
        /// The decay time at Nyquist (half the sample rate), `None` for no limit.
        high: Option<Seconds>,
    },
    /// The three decay times are not in falling order, `low >= mid >= high`.
    #[error("the decays ({low:?}, {mid:?}, {high:?}) are not in falling order: low >= mid >= high")]
    Bands {
        /// The decay time of the low band, `None` for no limit.
        low: Option<Seconds>,
        /// The decay time of the middle band, `None` for no limit.
        mid: Option<Seconds>,
        /// The decay time of the high band, `None` for no limit.
        high: Option<Seconds>,
    },
    /// The crossovers are not two frequencies between 0 Hz and Nyquist, the lower first.
    #[error(
        "the crossovers ({low:?}, {high:?}) are not two frequencies below Nyquist, the first below the second"
    )]
    Crossover {
        /// The frequency between the low and middle bands.
        low: Hz,
        /// The frequency between the middle and high bands.
        high: Hz,
    },
}

/// The decay rate of a decay time, in decades (60 dB over three) a second: `3 / T60`, and zero for
/// `None`, a loop that never decays. A longer time is a smaller rate, so the bands' order is the
/// rates' reverse.
pub(crate) fn decay_rate(time: Option<Seconds>) -> f64 {
    time.map_or(0.0, |t| 3.0 / t.get())
}

/// Refuses a decay time a design cannot take: `None` is taken, and a time is finite and above zero
/// (a NaN is not).
pub(crate) fn check_decay(time: Option<Seconds>) -> Result<(), AbsorptionError> {
    match time {
        Some(t) if !(t.get().is_finite() && t.get() > 0.0) => Err(AbsorptionError::Decay(t)),
        _ => Ok(()),
    }
}

/// A decay time in `MIN..=max` seconds: a time at or under the shortest, or `-inf`, is the
/// shortest, a time over `max`, or `+inf`, is `max`, and a NaN is the shortest.
pub(crate) fn clamp_decay(time: Seconds, max: Seconds) -> Seconds {
    if time.get().is_nan() {
        return MaxDecay::MIN;
    }
    Seconds::new(time.get().clamp(MaxDecay::MIN.get(), max.get()))
}

/// `value` in `low..=high`, a NaN read as `nan`.
pub(crate) fn clamp_or(value: f64, low: f64, high: f64, nan: f64) -> f64 {
    if value.is_nan() {
        nan
    } else {
        value.clamp(low, high)
    }
}

/// The decay time of a rate in decades a second, `3 / rate`; `None` for a rate of zero, a loop that
/// never decays.
pub(crate) fn decay_time(rate: f64) -> Option<Seconds> {
    (rate != 0.0).then(|| Seconds::new(3.0 / rate))
}

/// The longer of two decay times, where `None` (no limit) is longer than any time.
pub(crate) fn longer(a: Option<Seconds>, b: Option<Seconds>) -> Option<Seconds> {
    match (a, b) {
        (Some(a), Some(b)) => Some(if b > a { b } else { a }),
        _ => None,
    }
}

/// The most decades (20 dB each) a band's gain is clamped below the one under it, per trip: 40 dB.
/// A band that loses 40 dB more in a trip than the one under it is gone in two or three trips, and
/// the shelf that makes the step has a group delay of a few hundred frames at most.
pub(crate) const MAX_STEP: f64 = 2.0;

// After Julius O. Smith, *Physical Audio Signal Processing*, "Feedback Delay Networks", and Jot and
// Chaigne, "Digital Delay Networks for Designing Artificial Reverberators" (1991). A line of a
// feedback delay network puts one after it: a gain `g` and a one-pole low-pass, `H(z) = g (1 - p) /
// (1 - p z^-1)`, whose gain is `g` at DC and `g (1 - p) / (1 + p)` at Nyquist.
//
// A signal that goes round a loop of `M` frames through `H` loses `20 log10 |H|` dB a trip, and
// the reverberation time `T60` is the time to lose 60 dB, so at a frequency where the filter has
// gain `h` the decay is `T60 = -3 M / (fs log10 h)` (PASP, "Feedback Delay Networks": `g_i =
// 10^(-3 M_i T / T60(0))`). [`from_rt60`](Self::from_rt60) inverts that at the two ends of the
// spectrum, the DC gain from the decay at DC and the pole from the decay at Nyquist, solving
// `(1 - p) / (1 + p) = g_nyquist / g` exactly, so both ends of the spectrum decay as asked.
//
// A loop of lines, each absorbing for its own length `M_i` and the same decay times, decays at
// one rate at every length: the time to fall 60 dB does not depend on which line a signal is in.
/// What a delay line loses on each trip round a feedback loop, which decides how fast it dies away.
///
/// It is a gain and a low-pass filter. High frequencies can be made to die faster than low ones, as
/// they do in a room. Build one from the decay times you want, and it works out the gain for the
/// line's length.
///
/// # Examples
///
/// A line of 1,000 frames that rings 2 s in the lows and 0.5 s at the top:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_reverb::Absorption;
/// use tutti_units::{SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let line = NonZeroUsize::new(1_000).unwrap();
/// let absorption =
///     Absorption::from_rt60(line, Some(Seconds::new(2.0)), Some(Seconds::new(0.5)), rate).unwrap();
/// let [dc, nyquist] = absorption.rt60(line, rate).map(Option::unwrap);
/// assert!((dc.get() - 2.0).abs() < 1e-9 && (nyquist.get() - 0.5).abs() < 1e-9);
/// ```
///
/// # The formula
///
/// A loop of `M` frames whose filter has gain `h` at some frequency falls 60 dB in
/// `-3 M / (fs log10 h)` seconds, `fs` the sample rate (*PASP*, "Feedback Delay Networks").
///
/// Lines of different lengths given the same times all decay at one rate. This is Jot and Chaigne's
/// design (1991).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Absorption {
    /// The gain at DC.
    gain: PerTripDecay,
    kind: Kind,
}

/// The filter an [`Absorption`] realizes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// The gain and a one-pole low-pass of this pole.
    OnePole { pole: Pole },
    /// Jot's three bands: the gain of the mid band, a low shelf that raises it to the DC gain and a
    /// high shelf that lowers it to the Nyquist gain.
    Bands {
        mid: f64,
        low: FirstOrder<f64>,
        high: FirstOrder<f64>,
    },
}

impl Absorption {
    /// The loop that loses (almost) nothing: a gain just under one and no damping.
    pub const LOSSLESS: Self = Self {
        gain: PerTripDecay::LONGEST,
        kind: Kind::OnePole { pole: Pole::ZERO },
    };

    /// Creates the filter `gain (1 - pole) / (1 - pole z^-1)`: a gain and a one-pole damping.
    ///
    /// `gain` is the level at the lowest frequencies, and `pole` makes the highs lower still.
    ///
    /// See [`magnitude`](Self::magnitude) for an example.
    #[must_use]
    pub fn new(gain: PerTripDecay, pole: Pole) -> Self {
        Self {
            gain,
            kind: Kind::OnePole { pole },
        }
    }

    // The absorption that gives a loop of `delay` frames the decay times `low` at DC and `high` at
    // Nyquist (the time to fall 60 dB): `g = 10^(-3 M / (T_low fs))` and the pole `p = (1 - r) / (1 +
    // r)` of `r = 10^(-3 M / fs (1 / T_high - 1 / T_low))`. A time of `None` has no limit: a `low`
    // of `None` is the loop that never decays ([`LOSSLESS`](Self::LOSSLESS)'s gain), and so is a
    // `high` of `None`, which `low` must then match.
    //
    // If the decay at Nyquist is so much shorter than at DC that the pole would exceed `1 - 2^-24`,
    // the pole is limited to that value (the loop then loses about 150 dB per trip at Nyquist), which
    // an `f32` can hold.
    /// Creates the filter that gives a line of `delay` frames the decay times `low` and `high`.
    ///
    /// `low` is the time at the lowest frequencies and `high` at Nyquist (half the sample rate).
    /// `None` means never dies; a `high` of `None` needs a `low` of `None`.
    ///
    /// If `high` is very much shorter than `low`, the damping is limited, at about 150 dB of loss a
    /// trip.
    ///
    /// # Errors
    ///
    /// - [`AbsorptionError::Decay`] for a time that is not finite and above zero.
    /// - [`AbsorptionError::HighLongerThanLow`] if `high` is longer than `low`.
    ///
    /// See [`Absorption`](Self#examples) for an example.
    pub fn from_rt60(
        delay: NonZeroUsize,
        low: Option<Seconds>,
        high: Option<Seconds>,
        rate: SampleRate,
    ) -> Result<Self, AbsorptionError> {
        for t in [low, high] {
            check_decay(t)?;
        }
        let (low_rate, high_rate) = (decay_rate(low), decay_rate(high));
        if high_rate < low_rate {
            return Err(AbsorptionError::HighLongerThanLow { low, high });
        }
        Ok(Self::from_decade_rates(delay, low_rate, high_rate, rate))
    }

    /// The absorption of a loop of `delay` frames that falls `low` decades (60 dB each) a second at
    /// DC and `high` at Nyquist, `high >= low >= 0`: what [`from_rt60`](Self::from_rt60) designs
    /// from (`3 / T60`), and what a reverb ramps, since a decay time that moves in a line passes
    /// through every rate between.
    pub(crate) fn from_decade_rates(
        delay: NonZeroUsize,
        low: f64,
        high: f64,
        rate: SampleRate,
    ) -> Self {
        let trip = Seconds::new(delay.get() as f64 / rate.get());
        // A rate of `d` decades a second is the decay time `3 / d`; a rate of zero (`None` in the
        // public times) is no decay time, which `loop_gain` takes as the longest gain.
        let gain_at = |decades_a_second: f64| loop_gain(trip, decay_time(decades_a_second));
        let gain = gain_at(low);
        // `high` falls at least as fast as `low`, so the gain at Nyquist is at most the gain at DC and
        // `r` is in `[0, 1]`.
        let r = gain_at(high).get() / gain.get();
        // A pole closer to one than the largest `f32` below one is no pole an `f32` holds, so a
        // Nyquist decay that short is clamped to this pole: some 150 dB down a trip at Nyquist.
        // `r` is in `[0, 1]`, so the pole is in `[0, 1]` before the limit; a NaN is no damping.
        let pole = Pole::new(((1.0 - r) / (1.0 + r)).min(MAX_POLE)).unwrap_or(Pole::ZERO);
        Self {
            gain,
            kind: Kind::OnePole { pole },
        }
    }

    // The three-band absorption (Jot's design: Jean-Marc Jot and Antoine Chaigne, "Digital Delay
    // Networks for Designing Artificial Reverberators", 1991) that gives a loop of `delay` frames the
    // decay times `[low, mid, high]` (the time to fall 60 dB): the gain `g_mid = 10^(-3 M / (T_mid
    // fs))` of the mid band, a first-order low shelf at `crossover[0]` that raises it to the DC gain
    // `10^(-3 M / (T_low fs))` and a first-order high shelf at `crossover[1]` that lowers it to the
    // Nyquist gain `10^(-3 M / (T_high fs))`.
    //
    // The decays at DC and at Nyquist are `low` and `high` exactly. A shelf's gain is the
    // geometric mean of its two ends at its crossover, so at `crossover[0]` the decay is the one
    // whose per-trip loss is the mean of the low and mid losses; between the crossovers it is
    // near `mid` where they are an octave or more apart. The gain at no frequency passes the DC
    // gain, so the loop is stable and its tail is the low band's.
    //
    // A band that loses more than 40 dB (two decades) a trip more than the band below is clamped to
    // that: it is gone in a few trips, and the shelf that makes the step keeps a bounded group
    // delay. (A decay of 50 ms in the mid band of a line of 8000 frames at 48 kHz, a trip of 167 ms,
    // falls in 250 ms.)
    /// Creates the filter with a decay time for each of three bands, for a line of `delay` frames.
    ///
    /// The times are `[low, mid, high]`, and `crossover` holds the two frequencies between the
    /// bands. The ends of the spectrum decay exactly as asked; between the crossovers it is near
    /// `mid` if they are an octave or more apart.
    ///
    /// A band that loses more than 40 dB a trip over the one below it is limited to that.
    ///
    /// # Errors
    ///
    /// - [`AbsorptionError::Decay`] for a time that is not finite and above zero.
    /// - [`AbsorptionError::Bands`] unless `low >= mid >= high`, `None` being the longest.
    /// - [`AbsorptionError::Crossover`] unless `0 < crossover[0] < crossover[1] < Nyquist`.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_reverb::Absorption;
    /// use tutti_units::{Hz, SampleRate, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let line = NonZeroUsize::new(1_000).unwrap();
    /// let times = [3.0, 2.0, 0.5].map(|t| Some(Seconds::new(t)));
    /// let a = Absorption::from_band_rt60(line, times, [Hz::new(300.0), Hz::new(4_000.0)], rate)
    ///     .unwrap();
    /// let [dc, nyquist] = a.rt60(line, rate).map(Option::unwrap);
    /// assert!((dc.get() - 3.0).abs() < 1e-9 && (nyquist.get() - 0.5).abs() < 1e-9);
    /// ```
    pub fn from_band_rt60(
        delay: NonZeroUsize,
        rt60: [Option<Seconds>; 3],
        crossover: [Hz; 2],
        rate: SampleRate,
    ) -> Result<Self, AbsorptionError> {
        for t in rt60 {
            check_decay(t)?;
        }
        let [low, mid, high] = rt60;
        let [low_rate, mid_rate, high_rate] = rt60.map(decay_rate);
        if mid_rate < low_rate || high_rate < mid_rate {
            return Err(AbsorptionError::Bands { low, mid, high });
        }
        let per_trip = rt60.map(|t| decay_rate(t) * delay.get() as f64 / rate.get());
        Self::from_band_decades(per_trip, crossover, rate).ok_or(AbsorptionError::Crossover {
            low: crossover[0],
            high: crossover[1],
        })
    }

    /// The three-band absorption that loses `[low, mid, high]` decades a trip, `0 <= low <= mid <=
    /// high` (an order it holds them to), or `None` for crossovers that are not two frequencies
    /// below Nyquist in rising order.
    pub(crate) fn from_band_decades(
        decades: [f64; 3],
        crossover: [Hz; 2],
        rate: SampleRate,
    ) -> Option<Self> {
        let low = decades[0].max(0.0);
        let mid = decades[1].clamp(low, low + MAX_STEP);
        let high = decades[2].clamp(mid, mid + MAX_STEP);
        if !(crossover[0].get() > 0.0 && crossover[0] < crossover[1]) {
            return None;
        }
        // A decade is 20 dB: the low shelf raises the mid gain by the step up to the DC gain, the high
        // shelf lowers it by the step down to the Nyquist gain.
        let raise = Db::new(20.0 * (mid - low));
        let lower = Db::new(-20.0 * (high - mid));
        Some(Self {
            gain: PerTripDecay::clamped(<f64 as Real>::powf(10.0, -low)),
            kind: Kind::Bands {
                mid: <f64 as Real>::powf(10.0, -mid),
                low: FirstOrder::low_shelf(crossover[0], raise, rate).ok()?,
                high: FirstOrder::high_shelf(crossover[1], lower, rate).ok()?,
            },
        })
    }

    /// The mid gain and the two shelves of a three-band absorption, narrowed to `F` once; `None`
    /// for a one-pole.
    pub(crate) fn sections<F: Real>(&self) -> Option<(F, FirstOrder<F>, FirstOrder<F>)> {
        let narrow = |s: FirstOrder<f64>| FirstOrder {
            b0: F::from_design(s.b0),
            b1: F::from_design(s.b1),
            a1: F::from_design(s.a1),
        };
        match self.kind {
            Kind::OnePole { .. } => None,
            Kind::Bands { mid, low, high } => {
                Some((F::from_design(mid), narrow(low), narrow(high)))
            }
        }
    }

    /// Returns `true` if the filter loses nothing at any frequency.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        self.gain == PerTripDecay::LONGEST
            && match self.kind {
                Kind::OnePole { pole } => pole == Pole::ZERO,
                // The gain is never above the DC gain, so the bands lose nothing where the mid
                // gain and the Nyquist gain are one.
                Kind::Bands { mid, .. } => {
                    mid == 1.0
                        && self.magnitude(core::f64::consts::PI) >= PerTripDecay::LONGEST.get()
                }
            }
    }

    /// Returns the gain at the lowest frequency, the largest the filter has.
    #[must_use]
    pub fn gain(&self) -> PerTripDecay {
        self.gain
    }

    /// Returns the pole of the one-pole low-pass; 0 for none, or for a three-band filter.
    #[must_use]
    pub fn pole(&self) -> Pole {
        match self.kind {
            Kind::OnePole { pole } => pole,
            Kind::Bands { .. } => Pole::ZERO,
        }
    }

    /// Returns the filter's gain at a frequency of `omega` radians a frame.
    ///
    /// 0 is the lowest frequency and pi is Nyquist, half the sample rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::Absorption;
    /// use tutti_dsp_section::Pole;
    /// use tutti_units::PerTripDecay;
    ///
    /// let a = Absorption::new(PerTripDecay::new(0.9).unwrap(), Pole::new(0.5).unwrap());
    /// assert_eq!(a.pole().get(), 0.5);
    /// // The gain at 0 is `gain`, and at Nyquist `gain (1 - p) / (1 + p)`.
    /// assert!((a.magnitude(0.0) - 0.9).abs() < 1e-12);
    /// assert!((a.magnitude(core::f64::consts::PI) - 0.9 / 3.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn magnitude(&self, omega: f64) -> f64 {
        // `1 - 2 p cos w + p^2` as `(1 - p)^2 + 4 p sin^2(w / 2)`: no cancellation for a pole near one.
        let half = <f64 as Real>::sin(0.5 * omega);
        match self.kind {
            Kind::OnePole { pole } => {
                let p = pole.get();
                let norm = <f64 as Real>::sqrt((1.0 - p) * (1.0 - p) + 4.0 * p * half * half);
                self.gain.get() * (1.0 - p) / norm
            }
            Kind::Bands { mid, low, high } => {
                // `|c0 + c1 e^-jw|^2 = (c0 + c1)^2 - 4 c0 c1 sin^2(w / 2)`.
                let size = |c0: f64, c1: f64| {
                    <f64 as Real>::sqrt(
                        ((c0 + c1) * (c0 + c1) - 4.0 * c0 * c1 * half * half).max(0.0),
                    )
                };
                let section = |s: &FirstOrder<f64>| size(s.b0, s.b1) / size(1.0, s.a1);
                mid * section(&low) * section(&high)
            }
        }
    }

    /// Returns the delay the filter itself adds at the lowest frequency, in frames.
    ///
    /// The decay formula leaves it out. A pole of 0.9 adds 9 frames: on a 1,000-frame line, a decay
    /// 0.9% longer than asked.
    #[must_use]
    pub fn dc_group_delay(&self) -> SampleSpan {
        SampleSpan::clamped(match self.kind {
            Kind::OnePole { pole } => pole.get() / (1.0 - pole.get()),
            Kind::Bands { low, high, .. } => [low, high]
                .iter()
                .map(|s| {
                    let (p, z) = (-s.a1, -s.b1 / s.b0);
                    p / (1.0 - p) - z / (1.0 - z)
                })
                .sum(),
        })
    }

    /// Returns the most delay the filter adds at any frequency, in frames (an upper bound).
    ///
    /// For a one-pole it equals [`dc_group_delay`](Self::dc_group_delay).
    #[must_use]
    pub fn peak_group_delay(&self) -> SampleSpan {
        match self.kind {
            Kind::OnePole { .. } => self.dc_group_delay(),
            Kind::Bands { low, high, .. } => SampleSpan::clamped(
                [low, high]
                    .iter()
                    .map(|s| {
                        let (p, z) = (s.a1.abs(), (s.b1 / s.b0).abs());
                        p / (1.0 - p) + z / (1.0 + z)
                    })
                    .sum(),
            ),
        }
    }

    /// The most the filter's response reaches on the circle of radius `1 / s` (`s > 1`), or `None`
    /// for a pole on or outside the circle: the factor by which the filter can grow a signal that
    /// is weighted by `s^n` at frame `n`.
    ///
    /// A first-order section maps the circle to a circle that is symmetric about the real axis, so
    /// the point of it farthest from the origin is on the real axis, at `z^-1 = s` or `z^-1 = -s`:
    /// the supremum of a section is the larger of its two magnitudes there, and a cascade's is at
    /// most the product of its sections'. At `s = 1` it is the largest magnitude on the unit
    /// circle; a smaller circle lets the poles' ring-out add, and the supremum rises with it by the
    /// filter's group delay to first order in `ln s`.
    pub(crate) fn circle_gain(&self, s: f64) -> Option<f64> {
        let section = |b0: f64, b1: f64, a1: f64| -> Option<f64> {
            (a1.abs() * s < 1.0).then(|| {
                let magnitude = |u: f64| <f64 as Real>::abs((b0 + b1 * u) / (1.0 + a1 * u));
                magnitude(s).max(magnitude(-s))
            })
        };
        match self.kind {
            Kind::OnePole { pole } => {
                let p = pole.get();
                section(1.0 - p, 0.0, -p).map(|g| g * self.gain.get())
            }
            Kind::Bands { mid, low, high } => {
                let low = section(low.b0, low.b1, low.a1)?;
                let high = section(high.b0, high.b1, high.a1)?;
                Some(mid * low * high)
            }
        }
    }

    /// The gain of a filter that is no more than a gain (a one-pole of pole 0), or `None`.
    pub(crate) fn plain_gain(&self) -> Option<f64> {
        match self.kind {
            Kind::OnePole { pole } if pole == Pole::ZERO => Some(self.gain.get()),
            _ => None,
        }
    }

    /// The sum of the filter's impulse response in absolute value, weighted by `s^n` at frame `n`
    /// (`s > 1`), or `None` for a pole on or outside the circle of radius `1 / s`. A first-order
    /// section `(b0 + b1 u) / (1 + a1 u)` has `b0` at frame 0 and `(b1 - a1 b0) (-a1)^(n - 1)`
    /// after it, which sums to `|b0| + |b1 - a1 b0| s / (1 - |a1| s)`; the sum of a cascade is at
    /// most the product of its sections'. At `s = 1` it is the filter's absolute sum, which is its
    /// gain at DC when the response is not negative anywhere (the one-pole).
    pub(crate) fn weighted_sum(&self, s: f64) -> Option<f64> {
        let section = |b0: f64, b1: f64, a1: f64| -> Option<f64> {
            (a1.abs() * s < 1.0).then(|| {
                <f64 as Real>::abs(b0) + <f64 as Real>::abs(b1 - a1 * b0) * s / (1.0 - a1.abs() * s)
            })
        };
        match self.kind {
            Kind::OnePole { pole } => {
                let p = pole.get();
                section(1.0 - p, 0.0, -p).map(|g| g * self.gain.get())
            }
            Kind::Bands { mid, low, high } => {
                let low = section(low.b0, low.b1, low.a1)?;
                let high = section(high.b0, high.b1, high.a1)?;
                Some(mid * low * high)
            }
        }
    }

    /// Returns the decay times a line of `delay` frames has with this filter, low and at Nyquist.
    ///
    /// `None` means that frequency never dies.
    ///
    /// See [`Absorption`](Self#examples) for an example.
    #[must_use]
    pub fn rt60(&self, delay: NonZeroUsize, rate: SampleRate) -> [Option<Seconds>; 2] {
        [0.0, core::f64::consts::PI].map(|omega| self.rt60_at(omega, delay, rate))
    }

    /// Returns the decay time of a line of `delay` frames at `omega` radians a frame.
    ///
    /// `None` means it never dies.
    ///
    /// # Examples
    ///
    /// A plain gain of 0.5 a trip of 1 s (48,000 frames) falls 60 dB in about 10 s:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_reverb::Absorption;
    /// use tutti_dsp_section::Pole;
    /// use tutti_units::{PerTripDecay, SampleRate};
    ///
    /// let half = Absorption::new(PerTripDecay::new(0.5).unwrap(), Pole::ZERO);
    /// let line = NonZeroUsize::new(48_000).unwrap();
    /// let t = half.rt60_at(0.0, line, SampleRate::HZ_48000).unwrap();
    /// assert!((t.get() - (-3.0 / 0.5f64.log10())).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn rt60_at(&self, omega: f64, delay: NonZeroUsize, rate: SampleRate) -> Option<Seconds> {
        rt60_from_magnitude(self.magnitude(omega), delay, rate)
    }
}

/// The decay time of a loop of `delay` frames that keeps `magnitude` of what it carries each trip,
/// `None` for a loop that never falls.
pub(crate) fn rt60_from_magnitude(
    magnitude: f64,
    delay: NonZeroUsize,
    rate: SampleRate,
) -> Option<Seconds> {
    // The loop that keeps all it carries, as far as a `PerTripDecay` can say, never falls.
    let decades = <f64 as Real>::log10(magnitude);
    if magnitude >= PerTripDecay::LONGEST.get() || decades.is_nan() {
        None
    } else {
        Some(Seconds::new(
            -3.0 * delay.get() as f64 / (rate.get() * decades),
        ))
    }
}

#[cfg(test)]
mod tests;
