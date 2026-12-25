use crate::stored::{Chain, Section, Stage};
use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_dsp_delay_line::MAX_CAPACITY;
use tutti_dsp_section::FirstOrder;
use tutti_units::{AllPassCoefficient, Hz, Normalized, Real, SampleRate, SampleSpan, Unit};

// What the two strings share: the lowest pitch that sizes them and the tuning of a loop to its
// period.

/// The lowest pitch a string plays: finite and at least 1 Hz.
///
/// It sizes the string's delay lines (a loop of `rate / lowest` frames), so a zero, a negative or
/// a non-finite pitch cannot size one, and a sub-hertz pitch cannot ask for a line seconds long.
/// [`new`](Self::new) refuses anything else and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::LowestPitch;
/// use tutti_units::{Hz, SampleRate};
///
/// let lowest = LowestPitch::new(Hz::new(50.0)).unwrap();
/// // A loop of 48 000 / 50 = 960 frames.
/// assert_eq!(lowest.longest_period(SampleRate::HZ_48000).get(), 960.0);
/// assert_eq!(LowestPitch::new(Hz::new(0.5)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite and at least 1 Hz",
    valid = |raw| raw.get().is_finite() && raw.get() >= 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct LowestPitch(Hz);

impl LowestPitch {
    /// 20 Hz: the bottom of hearing.
    pub const DEFAULT: Self = Self(Hz::new(20.0));

    /// The longest loop a string of this lowest pitch holds at `rate`, in frames: `rate / lowest`,
    /// at most [`MAX_CAPACITY`], the longest line there is. A rate so high that the loop would not
    /// fit raises the string's lowest pitch to `rate / MAX_CAPACITY` and does not allocate more.
    #[must_use]
    pub fn longest_period(self, rate: SampleRate) -> SampleSpan {
        SampleSpan::clamped((rate.get() / self.0.get()).min(MAX_CAPACITY.get() as f64))
    }
}

impl Default for LowestPitch {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The highest pitch a [`BowedString`](crate::BowedString), a [`ConicalBore`](crate::ConicalBore) or
/// a [`Brass`](crate::Brass) is built for: finite and at least 1 Hz.
///
/// With the [`LowestPitch`] it is the instrument's pitch range. A pitch above it moves to it, and
/// it chooses how far the instrument is oversampled. [`new`](Self::new) refuses anything else and never
/// clamps. One below the lowest pitch leaves one pitch, the lowest.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::HighestPitch;
/// use tutti_units::Hz;
///
/// assert_eq!(HighestPitch::new(Hz::new(3_500.0)).map(|h| h.get().get()), Some(3_500.0));
/// assert_eq!(HighestPitch::new(Hz::new(f64::INFINITY)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite and at least 1 Hz",
    valid = |raw| raw.get().is_finite() && raw.get() >= 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HighestPitch(Hz);

/// How a string's loop length is divided between whole delay frames and a fractional all-pass delay.
///
/// Obtain one from [`KarplusStrong::tuning`](crate::KarplusStrong::tuning) or
/// [`WaveguideString::tuning`](crate::WaveguideString::tuning). The loop is split into whole frames
/// of delay line, the fixed delay of its loss filter and a first-order all-pass that supplies the
/// rest, after Jaffe and Smith, "Extensions of the Karplus-Strong Plucked-String Algorithm", which
/// tunes the loop with an all-pass.
///
/// The all-pass `H(z) = (z^-1 - g) / (1 - g z^-1)` has the phase delay
/// `d(w) = 1 + (2 / w) atan2(g sin w, 1 - g cos w)` frames, and
/// `g = -sin((1 - d) w / 2) / sin((1 + d) w / 2)` makes it exactly `d` at `w`. The loop is then
/// `whole + fixed + d = P` frames at the fundamental `w = 2 pi / P`, so the string sounds
/// `fs / P`. The delay `d` lies in `[1, 1 + step)`, `g` in `[0, 1)`, and the all-pass is stable.
///
/// # Examples
///
/// A 1 kHz string at 48 kHz has a loop of 48 frames, which is `46 + 1/2 + 3/2`:
///
/// ```
/// use tutti_dsp_waveguide::{
///     DecayStretch, KarplusStrong, KarplusStrongControls, LowestPitch, StringLoss,
/// };
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// s.retarget(&KarplusStrongControls {
///     frequency: Hz::new(1_000.0),
///     decay: Some(Seconds::new(1.0)),
///     loss: StringLoss::Average(DecayStretch::AVERAGE),
///     ..KarplusStrongControls::DEFAULT
/// });
/// let t = s.tuning();
/// assert_eq!(t.whole().get(), 46);
/// assert_eq!(t.allpass_delay().get(), 1.5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StringTuning {
    whole: NonZeroUsize,
    allpass_delay: SampleSpan,
    coefficient: AllPassCoefficient,
}

impl StringTuning {
    /// Returns the frames of delay line in the loop: 46 for a 1 kHz Karplus-Strong string at 48
    /// kHz. For a [`WaveguideString`](crate::WaveguideString) it is twice the length of one of its
    /// two delay lines.
    #[must_use]
    pub fn whole(&self) -> NonZeroUsize {
        self.whole
    }

    /// Returns the phase delay of the all-pass at the fundamental, in frames.
    #[must_use]
    pub fn allpass_delay(&self) -> SampleSpan {
        self.allpass_delay
    }

    /// Returns the all-pass's coefficient `g`, in `H(z) = (z^-1 - g) / (1 - g z^-1)`.
    #[must_use]
    pub fn coefficient(&self) -> AllPassCoefficient {
        self.coefficient
    }

    /// Splits `period` frames into a whole delay that is a multiple of `step` (the rails of a
    /// waveguide), the `fixed` delay of the loop's other parts, the `taken` delay of the stages
    /// that sit in the loop and an all-pass of delay `d` in `[1, 1 + step)`; `fixed` and `taken`
    /// are phase delays at the fundamental `2 pi / period`.
    pub(crate) fn design(period: f64, fixed: f64, step: usize, taken: f64) -> Self {
        Self::design_at(period, TAU / period, fixed, step, taken)
    }

    /// As [`design`](Self::design), with at most `most` frames of whole delay: a longer one is
    /// cut to it and the all-pass takes the rest, a delay of under 3 `step`s. For the rails of a
    /// string whose loss or stiffness leaves more of the loop to them than they were built for, at
    /// its lowest pitches, where `w` is small and the all-pass is stable at any such delay.
    pub(crate) fn design_within(
        period: f64,
        fixed: f64,
        step: usize,
        taken: f64,
        most: usize,
    ) -> Self {
        let design = Self::design(period, fixed, step, taken);
        if design.whole.get() <= most {
            return design;
        }
        let w = TAU / period;
        let d = period - fixed - taken - most as f64;
        let eta = <f64 as Real>::sin((1.0 - d) * w / 2.0) / <f64 as Real>::sin((1.0 + d) * w / 2.0);
        Self {
            whole: NonZeroUsize::new(most).unwrap_or(NonZeroUsize::MIN),
            allpass_delay: SampleSpan::clamped(d),
            coefficient: AllPassCoefficient::clamped(-eta),
        }
    }

    /// As [`design`](Self::design) for a loop of `frames` of delay at the angular frequency `w`,
    /// where the loop is `frames` long at `w` and not one period of it: a loop that inverts its
    /// signal once per trip sounds at half the rate of a trip and has `w = pi / frames`.
    pub(crate) fn design_at(frames: f64, w: f64, fixed: f64, step: usize, taken: f64) -> Self {
        let step_frames = step as f64;
        let remaining = frames - fixed - taken;
        let whole = step_frames * <f64 as Real>::floor((remaining - 1.0) / step_frames);
        let d = remaining - whole;
        let eta = <f64 as Real>::sin((1.0 - d) * w / 2.0) / <f64 as Real>::sin((1.0 + d) * w / 2.0);
        Self {
            // `whole` is at least 4 (Karplus-Strong) or 6 (waveguide), since `period` is at least
            // `shortest_period(step)`, so the fallback is never taken; it only keeps the type total.
            whole: NonZeroUsize::new(whole as usize).unwrap_or(NonZeroUsize::MIN),
            allpass_delay: SampleSpan::clamped(d),
            coefficient: AllPassCoefficient::clamped(-eta),
        }
    }
}

/// How the loop of a bowed string is divided between whole delay frames and a linear-interpolation
/// delay.
///
/// Obtain one from [`BowedString::tuning`](crate::BowedString::tuning). The bow's stick and slip
/// lock the period to every harmonic of the corner it sends round the string, so the fractional
/// part of the loop has to delay the harmonics as it delays the fundamental. A first-order all-pass
/// ([`StringTuning`]) is exact only at the fundamental; a linear interpolator
/// `H(z) = z^-k ((1 - a) + a z^-1)` delays every partial by nearly the same time (PASP,
/// "Delay-Line Interpolation", "Linear Interpolation").
///
/// The phase delay of `(1 - a) + a z^-1` at `w` is `atan2(a sin w, 1 - a + a cos w) / w`, and
///
/// ```text
/// a = sin(f w) / (sin(f w) + sin((1 - f) w))
/// ```
///
/// makes it exactly `f` at `w`. The loop is then `whole + fixed + k + f = P` frames at the
/// fundamental `w = 2 pi / P`, with `whole` even (two rails), `k` 0 or 1 and `f` in `[0, 1)`. The
/// weight lies in `[0, 1]`, so the interpolator never gains.
///
/// # Examples
///
/// A 1760 Hz string at 48 kHz has a loop of 27.27 frames: the two ends' averages are 1, the rails
/// hold 26, and the interpolator the rest.
///
/// ```
/// use tutti_dsp_waveguide::{BowedControls, BowedString, HighestPitch, LowestPitch};
/// use tutti_units::{Hz, SampleRate};
///
/// let highest = HighestPitch::new(Hz::new(2_000.0)).unwrap();
/// let mut s = BowedString::<f64>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
/// s.retarget(&BowedControls { frequency: Hz::new(1_760.0), ..BowedControls::DEFAULT });
/// let t = s.tuning();
/// assert_eq!(t.whole().get(), 26);
/// assert!((t.interpolator_delay().get() - (48_000.0 / 1_760.0 - 27.0)).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BowedTuning {
    whole: NonZeroUsize,
    interpolator_delay: SampleSpan,
    weight: Normalized,
}

impl BowedTuning {
    /// Returns the frames of delay line in the loop: twice the length of one of the two rails.
    #[must_use]
    pub fn whole(&self) -> NonZeroUsize {
        self.whole
    }

    /// Returns the phase delay of the interpolator at the fundamental, `k + f`, in `[0, 2)` frames.
    #[must_use]
    pub fn interpolator_delay(&self) -> SampleSpan {
        self.interpolator_delay
    }

    /// Returns the weight `a` of the older of the interpolator's two frames.
    #[must_use]
    pub fn weight(&self) -> Normalized {
        self.weight
    }

    /// Whether the interpolator carries a whole frame of delay, `k`, besides its fraction.
    pub(crate) fn carries_a_frame(&self) -> bool {
        self.interpolator_delay.get() >= 1.0
    }

    /// Splits `period` frames, whose loop holds `fixed` frames elsewhere, into a whole delay that is
    /// a multiple of `step` and an interpolator of delay in `[0, step)`, for `step` 2.
    pub(crate) fn design(period: f64, fixed: f64) -> Self {
        let w = TAU / period;
        let remaining = period - fixed;
        let whole = 2.0 * <f64 as Real>::floor(remaining / 2.0);
        let d = remaining - whole;
        let f = d - <f64 as Real>::floor(d);
        let a = linear_weight(f, w);
        Self {
            // `whole` is at least 6, since `period` is at least `shortest_period(2)`.
            whole: NonZeroUsize::new(whole as usize).unwrap_or(NonZeroUsize::MIN),
            interpolator_delay: SampleSpan::clamped(d),
            weight: Normalized::clamped(a),
        }
    }
}

/// The weight `a` that gives the linear interpolator `(1 - a) + a z^-1` the phase delay `f`, from 0
/// to 1, at the angular frequency `w` in `(0, pi)`: see [`BowedTuning`].
pub(crate) fn linear_weight(f: f64, w: f64) -> f64 {
    let late = <f64 as Real>::sin(f * w);
    late / (late + <f64 as Real>::sin((1.0 - f) * w))
}

/// The linear interpolator `z^-k ((1 - a) + a z^-1)` of a bowed string's and a flute's tuning.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Interpolator<F> {
    /// The weight `a`.
    pub(crate) weight: F,
    /// The whole frames `k`, 0 or 1.
    pub(crate) frames: usize,
    /// The last two inputs, the newer first.
    past: [F; 2],
}

impl<F: Real> Interpolator<F> {
    pub(crate) const SILENT: Self = Self {
        weight: F::ZERO,
        frames: 0,
        past: [F::ZERO; 2],
    };

    #[inline]
    pub(crate) fn tick(&mut self, x: F) -> F {
        let at = [x, self.past[0], self.past[1]];
        let (newer, older) = (at[self.frames], at[self.frames + 1]);
        self.past = [x, self.past[0]];
        newer + self.weight * (older - newer)
    }

    /// Adds the interpolator to a stored-energy chain, and returns the place of its state: for a
    /// delay `u^k ((1 - a) + a u)`, `k` frames and the section whose state is `a` times the input
    /// before.
    pub(crate) fn stages(&self, chain: &mut Chain<'_, F>) -> usize {
        let a: f64 = self.weight.into();
        if self.frames > 0 {
            chain.push(Stage::Frame(self.past[0].into()));
        }
        let before: f64 = self.past[self.frames].into();
        let section = Section {
            a: 0.0,
            b: a,
            d: 1.0 - a,
        };
        chain.push(Stage::One(section, a * before))
    }

    /// The input `age` frames before the last, 0 or 1.
    pub(crate) fn past(&self, age: usize) -> F {
        self.past[age]
    }

    pub(crate) fn reset(&mut self) {
        self.past = [F::ZERO; 2];
    }

    pub(crate) fn is_at_rest(&self) -> bool {
        self.past == [F::ZERO; 2]
    }
}

/// The shortest loop the tuning designs, `2 (2 + step)` frames: the argument `(1 + d) w / 2` of
/// the tuning stays at or under `pi / 2` while `P >= 2 (2 + step)`, which keeps `|g| < 1`.
pub(crate) fn shortest_period(step: usize) -> f64 {
    2.0 * (2.0 + step as f64)
}

/// The loop's period in frames at `frequency`, clamped between the longest the lowest pitch allows
/// and the shortest the tuning designs. A frequency that is not finite and above zero reads as
/// `lowest`.
pub(crate) fn period(frequency: Hz, lowest: LowestPitch, rate: SampleRate, step: usize) -> f64 {
    let f = if frequency.get().is_finite() && frequency.get() > 0.0 {
        frequency.get()
    } else {
        lowest.0.get()
    };
    (rate.get() / f)
        .min(lowest.longest_period(rate).get())
        .max(shortest_period(step))
}

/// The phase delay, in frames, of the first-order all-pass `H(z) = (z^-1 - g) / (1 - g z^-1)` at
/// the angular frequency `w` (in `(0, pi)`): `1 + (2 / w) atan2(g sin w, 1 - g cos w)`.
pub(crate) fn allpass_phase_delay(g: f64, w: f64) -> f64 {
    1.0 + 2.0 / w * <f64 as Real>::atan2(g * <f64 as Real>::sin(w), 1.0 - g * <f64 as Real>::cos(w))
}

/// The two-point average `(1 + z^-1) / 2`: the loss filter of Karplus and Strong, with the
/// magnitude `cos(w / 2)` and a phase delay of exactly half a frame at every frequency.
pub(crate) fn two_point_average<F: Real>() -> FirstOrder<F> {
    FirstOrder {
        b0: F::lit(0.5),
        b1: F::lit(0.5),
        a1: F::ZERO,
    }
}

/// The delay of the two-point average, in frames.
pub(crate) const AVERAGE_DELAY: f64 = 0.5;

#[cfg(test)]
mod tests;
