use core::f64::consts::TAU;

use tutti_dsp_delay_line::loop_gain;
use tutti_dsp_section::FirstOrder;
use tutti_units::{Hz, PerTripDecay, Real, SampleRate, Seconds};

use crate::clarinet::pole_phase_delay;
use crate::guitar_strings::GuitarStrings;
use crate::stretch::DecayStretch;

/// How long a string's partials near one frequency take to fall 60 dB: one of the points a loss
/// filter is designed through ([`StringLoss::Fitted`]).
///
/// ```
/// use tutti_dsp_waveguide::DecayPoint;
/// use tutti_units::{Hz, Seconds};
///
/// let point = DecayPoint { frequency: Hz::new(4_000.0), time: Seconds::new(2.0) };
/// assert!(point.time.get() > 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecayPoint {
    /// The frequency the time is of.
    pub frequency: Hz,
    /// The time to fall 60 dB (T60).
    pub time: Seconds,
}

/// What a plucked string loses beside its `decay`: a [`KarplusStrong`](crate::KarplusStrong)'s loop
/// or a [`WaveguideString`](crate::WaveguideString)'s ends.
///
/// Every variant but [`Average`](Self::Average) is stated in seconds and hertz, so the string
/// decays the same at any sample rate. In those a higher frequency loses more by one one-pole low-pass,
/// which is exact at the two frequencies it is designed through, and between and beyond them loses
/// a rate near `c1 + c3 f^2` a second.
///
/// # Examples
///
/// A string whose lowest modes fall 60 dB in 4 s and whose modes near 4 kHz in half a second, at
/// any sample rate:
///
/// ```
/// use tutti_dsp_waveguide::{StringLoss, WaveguideControls};
/// use tutti_units::Seconds;
///
/// let controls = WaveguideControls {
///     decay: Some(Seconds::new(4.0)),
///     loss: StringLoss::OnePole { high_decay: Some(Seconds::new(0.5)) },
///     ..WaveguideControls::DEFAULT
/// };
/// assert_ne!(controls.loss, StringLoss::default());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StringLoss {
    /// The loop filter of Karplus and Strong (1983), `(1 - S) + S z^-1`, the two-point average at
    /// `S = 1/2`, with Jaffe and Smith's weight ([`DecayStretch`]); a waveguide string has one at
    /// each end. The algorithm defines it per trip round the loop and in frames: what it takes from
    /// a partial is set by the partial's frequency over the sample rate, so **the string decays
    /// differently at another sample rate**, the upper partials longer at a higher one. The
    /// controls' `decay` is the T60 at 0 Hz.
    Average(DecayStretch),
    /// A guitar's string, plucked: the measured losses of [`GuitarStrings`], beside a `decay` the
    /// caller gives. It is not a law for a string in general, and not for a bowed or a struck one.
    ///
    /// The controls' `decay` is the T60 at the fundamental and carries everything the fundamental
    /// loses: the air, the string and above all the guitar's body and bridge, which no figure of a
    /// string holds. A partial above it dies faster by what the string's material adds: Valette's
    /// loss factor for the string, its rate at the partial less its rate at the fundamental
    /// ([`GuitarStrings`] has the figures). What the body takes at other frequencies is not
    /// modelled.
    ///
    /// The one-pole is designed through the fundamental and the higher of 4 kHz and twice the
    /// fundamental, or a quarter of the sample rate where that is lower (under a 16 kHz rate, or
    /// for a Karplus-Strong note above `fs / 8`). Where 0 Hz would have to lose less than half of
    /// what the fundamental does to reach the upper time (a high note with a long `decay`), the
    /// upper point rings longer than the measured string, as [`Fitted`](Self::Fitted) says.
    ///
    /// The one-pole's loss rises with the frequency squared, the string's has a part that rises
    /// with the frequency and one that rises near the cube. So between the two points it can lose
    /// more than the string or less: on the nylon low E, whose loss there is nearly all bending, a
    /// partial near 2 kHz falls in 0.76 of the string's time with a `decay` of 2 s, and in 0.6
    /// with one of 8 s; on the plain high E one near 1 kHz takes 1.13 times it with a `decay` of
    /// 2 s, and 1.4 times with one of 8 s. Far above the upper point it loses far less: at 8 kHz
    /// the low E rings twice as long as the string, with a `decay` of 2 s.
    ///
    /// A `decay` of `None` loses nothing at any frequency.
    ///
    /// [`GuitarStrings::upper_point`] gives the upper time, for an app that goes on from it with
    /// [`Fitted`](Self::Fitted).
    ///
    /// The notes of the six open strings, 82.4 to 329.6 Hz, take that string's figures; one between
    /// takes a mean of its neighbours' in the logarithm of its pitch, which is this crate's choice,
    /// not a measurement; one under the low E takes the low E's and one above the high E the high
    /// E's, which there is that string stopped.
    Guitar(GuitarStrings),
    /// A loop flat but for one one-pole low-pass (a waveguide string's at the bridge),
    /// `gain (1 - b) / (1 - b z^-1)`, fitted to two decay times (T60, the time to fall 60 dB): the
    /// controls' `decay` at 0 Hz and `high_decay` at 4 kHz, or at a quarter of the sample rate
    /// where that is lower. The two times hold at any sample rate.
    OnePole {
        /// The T60 at 4 kHz. `None`, or a time longer than `decay`, is taken as `decay`: a flat
        /// loss. A value that is not finite and above zero, or so short that the pole would pass
        /// its limit, gives the strongest low-pass there is: a pole of 0.9, or less on a loop too
        /// short to carry its delay.
        high_decay: Option<Seconds>,
    },
    /// As [`OnePole`](Self::OnePole), one one-pole low-pass at the bridge `k (1 - b) / (1 - b z^-1)`,
    /// with `k` and the pole `b` designed so that the string decays by two given times: the
    /// controls' `decay` is the T60 at the fundamental (`None` for no limit there) and `high` is the
    /// T60 at a higher frequency. The controls' `decay` is not the T60 at 0 Hz here.
    ///
    /// A partial at `f` loses `-ln |H(f)|` once a trip. B. Bank and V. Valimaki give the gain a
    /// decay time asks of the loop filter as `g = e^(-1 / (f0 tau))`, `tau` the time constant and
    /// `1 / f0` the trip ("Robust loss filter design for digital waveguide synthesis of string
    /// tones", IEEE Signal Processing Letters 10, 2003, section III). Here the trip is the group
    /// delay `tau_g(f)` of the loop with its dispersion and tuning all-passes, which is the period
    /// for an ideal string and shorter at a stiff string's upper partials, and the time is a T60:
    /// the filter is designed to the gain `10^(-3 tau_g(f) / (T60 fs))` at each of the two
    /// frequencies. For a one-pole `1 / |H(w)|^2 = (1 + p s) / k^2` with `s = 4 sin^2(w / 2)` and
    /// `p = b / (1 - b)^2`, which is linear in `1 / k^2` and `p / k^2`, so two gains give `p` and
    /// `k` in closed form. (The published one-pole designs fit the decay times of many partials by
    /// regression: B. Bank, "Physics-based sound synthesis of the piano", Helsinki University of
    /// Technology Report 54, 2000, section 6.3.3.) Between and beyond the two points the decay rate
    /// goes near `c1 + c3 w^2`, `c1 = f0 (1 - k)` and `c3 = f0 b / (2 (1 - b)^2)` for a `k` near 1
    /// and a small `b` (the same report, appendix A.1, equation A.6, whose `a1` is `-b`).
    ///
    /// The filter never gains, and 0 Hz loses a trip at least half of what the fundamental does: its
    /// `k` is at most the square root of the fundamental's gain. Where the two times would need
    /// more, the fundamental's is met and the higher frequency rings longer than asked (a piano's
    /// times ask that of the notes above some 2 kHz). A `high` at or under the fundamental, or
    /// that decays no faster, gives a flat loss. A `high.frequency` above a quarter of the sample
    /// rate is taken as that. A time that is not finite and above zero gives the strongest loss there
    /// is.
    Fitted {
        /// The T60 at a higher frequency.
        high: DecayPoint,
    },
}

/// The reference frequency of [`StringLoss::OnePole::high_decay`], in Hz.
const HIGH_REFERENCE: f64 = 4_000.0;

/// `ln 1000`, the nepers of the 60 dB a T60 is of.
const NEPERS: f64 = 3.0 * core::f64::consts::LN_10;

impl Default for StringLoss {
    /// A nylon guitar string.
    fn default() -> Self {
        Self::Guitar(GuitarStrings::Nylon)
    }
}

impl StringLoss {
    /// The two decay times a loop of `period` frames at `rate` is designed to, for the variants
    /// designed so: [`Guitar`](Self::Guitar) and [`Fitted`](Self::Fitted).
    pub(crate) fn targets(
        self,
        decay: Option<Seconds>,
        period: f64,
        rate: SampleRate,
    ) -> Option<Targets> {
        let high = match self {
            Self::Fitted { high } => high,
            // With no `decay` the fundamental keeps all, and the design is then flat whatever the
            // upper time: any finite one does.
            Self::Guitar(strings) => strings.point(rate.get() / period, decay, rate),
            Self::Average(_) | Self::OnePole { .. } => return None,
        };
        Some(Targets { decay, high })
    }
}

impl GuitarStrings {
    /// The upper of the two points [`StringLoss::Guitar`] designs the note at `note` through, at
    /// `rate`, beside a `decay` at the fundamental: its frequency, and the time a partial there
    /// takes to fall 60 dB by the string's figures. A string with the loss
    /// [`StringLoss::Fitted`] through this point and the same `decay` is the one with
    /// [`StringLoss::Guitar`], so an app that sets the upper time itself starts from here.
    ///
    /// A `note` above `fs / 8` is taken as `fs / 8`, and one that is not finite and above zero as
    /// the low E.
    ///
    /// ```
    /// use tutti_dsp_waveguide::{GuitarStrings, StringLoss, WaveguideControls};
    /// use tutti_units::{Hz, SampleRate, Seconds};
    ///
    /// let decay = Seconds::new(2.0);
    /// let high = GuitarStrings::Nylon.upper_point(Hz::new(220.0), decay, SampleRate::HZ_48000);
    /// assert!(high.time.get() < decay.get());
    /// let controls = WaveguideControls {
    ///     decay: Some(decay),
    ///     loss: StringLoss::Fitted { high },
    ///     ..WaveguideControls::DEFAULT
    /// };
    /// assert_ne!(controls.loss, StringLoss::default());
    /// ```
    #[must_use]
    pub fn upper_point(self, note: Hz, decay: Seconds, rate: SampleRate) -> DecayPoint {
        let note = note.get();
        let note = if note.is_finite() && note > 0.0 {
            note.min(0.125 * rate.get())
        } else {
            LOW_E
        };
        self.point(note, Some(decay), rate)
    }

    /// The upper point for a fundamental at `f0` Hz.
    fn point(self, f0: f64, decay: Option<Seconds>, rate: SampleRate) -> DecayPoint {
        let frequency = HIGH_REFERENCE.max(2.0 * f0).min(0.25 * rate.get());
        let more = self.decay_rate(f0, frequency) - self.decay_rate(f0, f0);
        let own = decay.map_or(0.0, |d| NEPERS / d.get());
        DecayPoint {
            frequency: Hz::new(frequency),
            time: Seconds::new(NEPERS / (own + more)),
        }
    }
}

/// The pitch of a guitar's low E, Hz.
const LOW_E: f64 = 82.4;

/// The largest pole of the one-pole loss.
const MOST_POLE: f64 = 0.9;

/// The frames of a loop its other parts take: the loss filter's delay is kept under the period less
/// these.
const KEPT_FRAMES: f64 = 6.0;

/// The two ends' two-point averages together hold a delay of one frame.
pub(crate) const ENDS_DELAY: f64 = 1.0;

/// The loss of a loop as it is designed for one period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LossDesign {
    Average(DecayStretch),
    /// The pole `b` of the one-pole, in `[0, 1)`.
    Pole(f64),
}

/// The pole `b` and gain `k` of `k (1 - b) / (1 - b z^-1)` with the magnitude `low.1` at the angle
/// `low.0` and `high.1` at `high.0`, `b` at most `most` and `k` at most `sqrt(low.1)`, as
/// [`StringLoss::Fitted`] says.
fn one_pole_through(low: (f64, f64), high: (f64, f64), most: f64) -> (f64, f64) {
    let s = |w: f64| {
        let half = <f64 as Real>::sin(0.5 * w);
        4.0 * half * half
    };
    // `p = b / (1 - b)^2`, solved without cancellation.
    let pole_of = |p: f64| 2.0 * p / (2.0 * p + 1.0 + <f64 as Real>::sqrt(4.0 * p + 1.0));
    let (s1, g1) = (s(low.0), low.1.clamp(0.0, 1.0));
    let (s2, g2) = (s(high.0), high.1.clamp(0.0, g1));
    if s2 <= s1 || g2 >= g1 {
        return (0.0, g1);
    }
    let r = (g1 / g2) * (g1 / g2);
    let b = if r.is_finite() && s2 > r * s1 {
        pole_of((r - 1.0) / (s2 - r * s1))
    } else {
        most
    };
    let b = b.min(most);
    let k = g1 * <f64 as Real>::sqrt(1.0 + b / ((1.0 - b) * (1.0 - b)) * s1);
    // 0 Hz loses at least half of what the fundamental does, so that it dies away too.
    let most_gain = <f64 as Real>::sqrt(g1);
    if k <= most_gain {
        (b, k)
    } else {
        // `k^2 = g1`, so `p s1 = 1 / g1 - 1`.
        (pole_of((1.0 / g1 - 1.0) / s1).min(most), most_gain)
    }
}

/// The group delay, in frames, of the first-order all-pass `(z^-1 - g) / (1 - g z^-1)` at `w`.
pub(crate) fn allpass_group_delay(g: f64, w: f64) -> f64 {
    (1.0 - g * g) / (1.0 - 2.0 * g * <f64 as Real>::cos(w) + g * g)
}

/// What a fitted loss asks of one loop.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Targets {
    /// The T60 at the fundamental.
    pub(crate) decay: Option<Seconds>,
    pub(crate) high: DecayPoint,
}

impl Targets {
    /// The design and the whole gain for a loop of `period` frames at `rate`, whose group delay is
    /// `delay` frames at an angle.
    pub(crate) fn design(
        self,
        period: f64,
        rate: SampleRate,
        delay: impl Fn(f64) -> f64,
    ) -> (LossDesign, PerTripDecay) {
        let low = TAU / period;
        // A frequency that is not a number reads as 0, which is a flat loss.
        let high = self.high.frequency.get().max(0.0).min(0.25 * rate.get());
        let high = TAU * high / rate.get();
        let gain = |w: f64, time: Option<Seconds>| {
            loop_gain(Seconds::new(delay(w) / rate.get()), time).get()
        };
        let (b, k) = one_pole_through(
            (low, gain(low, self.decay)),
            (high, gain(high, Some(self.high.time))),
            most_pole(period),
        );
        (LossDesign::Pole(b), PerTripDecay::clamped(k))
    }
}

/// The largest pole a loop of `period` frames carries.
fn most_pole(period: f64) -> f64 {
    let room = (period - KEPT_FRAMES).max(0.0);
    MOST_POLE.min(room / (room + 1.0))
}

impl LossDesign {
    /// The group delay of the loop's loss filters at `w` radians a frame.
    pub(crate) fn group_delay(self, w: f64) -> f64 {
        match self {
            // Both ends' `(1 - S) + S z^-1`.
            Self::Average(stretch) => {
                let (s, c) = (stretch.get(), <f64 as Real>::cos(w));
                2.0 * s * (s + (1.0 - s) * c) / (1.0 - 2.0 * s * (1.0 - s) * (1.0 - c))
            }
            Self::Pole(b) => {
                let c = <f64 as Real>::cos(w);
                b * (c - b) / (1.0 - 2.0 * b * c + b * b)
            }
        }
    }

    /// The design of `loss` for a loop of `period` frames at `rate` that keeps `rho` of itself a
    /// trip at 0 Hz.
    pub(crate) fn new(
        loss: StringLoss,
        decay: Option<Seconds>,
        rho: PerTripDecay,
        period: f64,
        rate: SampleRate,
    ) -> Self {
        let high_decay = match loss {
            StringLoss::Average(stretch) => return Self::Average(stretch),
            StringLoss::OnePole { high_decay } => high_decay,
            // These are designed through their `targets`.
            StringLoss::Guitar(_) | StringLoss::Fitted { .. } => return Self::Pole(0.0),
        };
        let high = loop_gain(Seconds::new(period / rate.get()), high_decay.or(decay));
        // The pole's gain at the reference, over the whole gain at 0 Hz.
        let h = if rho.get() > 0.0 {
            (high.get() / rho.get()).min(1.0)
        } else {
            1.0
        };
        let w = TAU * HIGH_REFERENCE.min(0.25 * rate.get()) / rate.get();
        // `b` solves `|(1 - b) / (1 - b e^-jw)| = h`, written so that `h = 1` gives 0 with no
        // cancellation.
        let drop = (1.0 - h) * (1.0 + h);
        let near = 1.0 - h * h * <f64 as Real>::cos(w);
        let b = drop / (near + <f64 as Real>::sqrt((near - drop) * (near + drop)).max(0.0));
        Self::Pole(b.min(most_pole(period)).max(0.0))
    }

    /// The phase delay of a waveguide string's loss filters at `w` radians a frame.
    pub(crate) fn phase_delay(self, w: f64) -> f64 {
        match self {
            Self::Average(stretch) => 2.0 * stretch.phase_delay(w),
            Self::Pole(b) => pole_phase_delay(-b, w),
        }
    }

    /// The filters at the nut and at the bridge, and the gains of the two ends, for a trip that
    /// keeps `rho`.
    pub(crate) fn ends<F: Real>(self, rho: PerTripDecay) -> Ends<F> {
        match self {
            Self::Average(stretch) => {
                let gain = F::from_design(<f64 as Real>::sqrt(rho.get()));
                Ends {
                    nut: stretch.filter(),
                    bridge: stretch.filter(),
                    nut_gain: gain,
                    bridge_gain: gain,
                }
            }
            Self::Pole(b) => Ends {
                nut: FirstOrder::IDENTITY,
                bridge: FirstOrder {
                    b0: F::from_design(1.0 - b),
                    b1: F::ZERO,
                    a1: F::from_design(-b),
                },
                nut_gain: F::ONE,
                bridge_gain: F::from_design(rho.get()),
            },
        }
    }
}

/// The two ends of a string: a filter and a gain each.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends<F> {
    pub(crate) nut: FirstOrder<F>,
    pub(crate) bridge: FirstOrder<F>,
    pub(crate) nut_gain: F,
    pub(crate) bridge_gain: F,
}

#[cfg(test)]
mod tests;
