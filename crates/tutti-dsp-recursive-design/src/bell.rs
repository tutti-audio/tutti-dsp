use tutti_dsp_section::{DesignError, MAX_Q, MIN_Q, SecondOrder, clamp_cutoff, prewarp};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Unit};

use crate::Sos;
use crate::stage::Stage;

/// A peaking (bell) equalizer whose gain at DC, at the centre and at Nyquist matches the analog
/// bell it models, so a centre near Nyquist keeps its shape.
///
/// The analog bell is `H(s) = (s^2 + s A / Q + 1) / (s^2 + s / (A Q) + 1)` in `s / w0`, for the
/// centre `w0`, the quality factor `Q` and `A = 10^(gain / 40)`: a gain of `A^2` at the centre and
/// 1 far from it. The bilinear bell of the Audio EQ Cookbook
/// ([`SecondOrder::peaking`](tutti_dsp_section::SecondOrder::peaking)) has the gain at the centre
/// and 0 dB at DC too, but its gain is squeezed toward Nyquist; this one keeps the analog gain
/// there. A cut is the exact inverse of the boost of the same gain, which matches the analog cut
/// at all three points because the analog bell is reciprocal under `A -> 1 / A`, so the two cancel
/// exactly.
///
/// The poles are the analog poles by impulse invariance, after M. Vicanek, "Matched Second Order
/// Digital Filters" (14 February 2016), whose peaking filter (his section 4.4) fixes its
/// numerator by unity gain at DC, the analog gain at the centre and a stationary point of the
/// magnitude there. This design instead matches the analog gain at DC, at the centre and at
/// Nyquist; the idea of matching the Nyquist gain is after Orfanidis, "Digital Parametric
/// Equalizer Design With Prescribed Nyquist-Frequency Gain" (JAES, 1997).
///
/// For the general mapping of an analog filter's poles and zeros by `z = e^{sT}`, see
/// [`AnalogFilter::matched_z`](crate::AnalogFilter::matched_z).
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{BellGain, MatchedBell};
/// use tutti_units::{Hz, Q, SampleRate};
///
/// let bell = MatchedBell::new(Q::BUTTERWORTH, BellGain::new(12.0).unwrap())
///     .design(Hz::new(8_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(bell.len(), 1);
/// assert!(bell.is_stable());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MatchedBell {
    q: Q,
    gain: BellGain,
}

/// The gain of a [`MatchedBell`] at its centre, in dB: `-120..=120`.
///
/// The squared amplitude gain `A^4` is 1e12 at the limit, which `f64` still places to a part in
/// 1e3 of the stated decibels; at 200 dB and a Q of 30 the centre is 14% off. [`new`](Self::new)
/// refuses a gain outside the range and one that is not a number, and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::BellGain;
///
/// assert_eq!(BellGain::new(-6.0).map(BellGain::get), Some(-6.0));
/// assert_eq!(BellGain::new(120.5), None);
/// assert_eq!(BellGain::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -120.0, max = 120.0, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct BellGain(f64);

impl BellGain {
    /// The gain as a [`Db`].
    #[must_use]
    pub const fn to_db(self) -> Db {
        Db::new(self.0)
    }
}

/// What [`MatchedBell::design`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BellError {
    /// The centre is not below Nyquist, or the section is not stable.
    #[error(transparent)]
    Design(#[from] DesignError),
    /// The poles are closer to the unit circle than [`MatchedBell::MIN_DECAY`]: the centre is too low
    /// for the quality factor and the gain together, and the coefficients of the section would no
    /// longer place the centre gain to a part in 1e3.
    #[error(
        "the poles decay {decay:e} per frame, under the {min:e} the matched design places accurately: raise the centre, lower the Q or lower the gain"
    )]
    Narrow {
        /// The poles' decay per frame, `-ln` of their radius: `w0 / (2 A Q)`.
        decay: f64,
        /// The least decay [`MatchedBell::design`] takes, [`MatchedBell::MIN_DECAY`].
        min: f64,
    },
}

impl MatchedBell {
    /// The least pole decay per frame [`design`](Self::design) takes: `1e-6`. The poles of the
    /// section sit at the radius `exp(-w0 / (2 A Q))` for the centre `w0` in radians per frame, `A =
    /// 10^(|gain| / 40)` and the quality factor; the rounding of `f64` in the coefficients grows as
    /// the square of the inverse of the distance of that radius to 1. Measured over centres from
    /// 1e-5 to 0.8 of Nyquist at 22.05, 48 and 192 kHz, Q 0.01 to 10 000 and gains of 3 to 120 dB
    /// either way, the match to the analog bell at DC, the centre and Nyquist is within 1e-3 of the
    /// decibels above this decay and loses all accuracy a decade or two below it.
    pub const MIN_DECAY: f64 = 1e-6;

    /// Creates a bell of quality factor `q` and `gain` at the centre: a boost for a positive
    /// gain, a cut for a negative one, the identity at 0 dB. The centre is checked by
    /// [`design`](Self::design), against the quality factor and the gain.
    #[must_use]
    pub const fn new(q: Q, gain: BellGain) -> Self {
        Self { q, gain }
    }

    /// The quality factor.
    #[must_use]
    pub const fn q(&self) -> Q {
        self.q
    }

    /// The gain at the centre.
    #[must_use]
    pub const fn gain(&self) -> BellGain {
        self.gain
    }

    /// Designs the bell at `centre` and `rate`: one section.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] (as [`BellError::Design`]) for a centre outside `(0, Nyquist)`,
    /// [`BellError::Narrow`] for a centre so low for the quality factor and the gain that the poles
    /// decay by less than [`MIN_DECAY`](Self::MIN_DECAY) per frame, and [`DesignError::Unstable`]
    /// if the arguments design a section that is not stable.
    /// [`design_clamped`](Self::design_clamped) lowers the gain until the decay is enough instead of
    /// refusing the bell.
    pub fn design(&self, centre: Hz, rate: SampleRate) -> Result<Sos, BellError> {
        prewarp(centre, rate)?;
        let magnitude = self.gain.get().abs();
        let decay = Self::decay(centre, self.q, magnitude, rate);
        if decay < Self::MIN_DECAY {
            return Err(BellError::Narrow {
                decay,
                min: Self::MIN_DECAY,
            });
        }
        Ok(Self::sos(
            Self::stage(centre, self.q, self.gain.get(), rate).ok_or(DesignError::Unstable)?,
            rate,
        ))
    }

    /// As [`design`](Self::design) with the centre moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the lower edge), the quality
    /// factor into [`MIN_Q`] up to [`MAX_Q`] and the gain toward 0 dB until the poles decay by at
    /// least [`MIN_DECAY`](Self::MIN_DECAY) per frame, so no bell is refused. The decay is `w0 / (2 A
    /// Q)`, so a centre too low for the quality factor leaves room for a gain of at most `40
    /// log10(w0 / (2 Q MIN_DECAY))` dB either way; the bell has that gain, and is the identity
    /// where that is not above 0 dB. Inside the ranges, and where the gain needs no move, it is the
    /// bell `design` returns, bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{BellGain, MatchedBell};
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// // 100 Hz at a Q of 100 and 100 dB is too narrow for the matched design; the clamped one
    /// // lowers the gain to what the decay allows.
    /// let bell = MatchedBell::new(Q::new(100.0).unwrap(), BellGain::new(100.0).unwrap());
    /// assert!(bell.design(Hz::new(100.0), rate).is_err());
    /// assert_eq!(bell.design_clamped(Hz::new(100.0), rate).len(), 1);
    /// ```
    #[must_use]
    pub fn design_clamped(&self, centre: Hz, rate: SampleRate) -> Sos {
        let centre = clamp_cutoff(centre, rate);
        let q = Q::clamped(self.q.get().clamp(MIN_Q.get(), MAX_Q.get()));
        let gain = self.gain.get();
        let decay = Self::decay(centre, q, gain.abs(), rate);
        // The most gain, in decibels, the decay leaves room for: the amplitude `A` at which
        // `decay` is `MIN_DECAY`.
        let room = 40.0
            * <f64 as Real>::log10(
                centre.to_radians_per_frame(rate).get() / (2.0 * q.get() * Self::MIN_DECAY),
            );
        let gain = if decay >= Self::MIN_DECAY {
            gain
        } else {
            gain.signum() * <f64 as Real>::max(room, 0.0)
        };
        let stage = if gain == 0.0 && decay < Self::MIN_DECAY {
            Some(Stage::IDENTITY)
        } else {
            Self::stage(centre, q, gain, rate)
        };
        Self::sos(stage.unwrap_or(Stage::IDENTITY), rate)
    }

    /// The poles' decay per frame of a bell of `magnitude` dB: `w0 / (2 A Q)`.
    fn decay(centre: Hz, q: Q, magnitude: f64, rate: SampleRate) -> f64 {
        let amplitude = Db::new(magnitude / 2.0).to_amplitude().get();
        centre.to_radians_per_frame(rate).get() / (2.0 * amplitude * q.get())
    }

    /// The stage of the bell of `gain` dB, `None` if it is not finite and stable.
    fn stage(centre: Hz, q: Q, gain: f64, rate: SampleRate) -> Option<Stage> {
        let boost = matched(centre, q, Db::new(gain.abs()), rate);
        let direct = if gain < 0.0 { inverse(boost) } else { boost };
        Stage::from_direct(direct)
    }

    /// The cascade of the one `stage`.
    fn sos(stage: Stage, rate: SampleRate) -> Sos {
        let mut sos = Sos::new(rate);
        sos.push(stage);
        sos
    }
}

/// The inverse of the minimum-phase section `b`: numerator and denominator swapped. The analog cut
/// is the reciprocal of the analog boost of the same gain, so the matched cut is the matched boost
/// inverted; a cut and a boost of the same magnitude cancel exactly.
fn inverse(b: SecondOrder<f64>) -> SecondOrder<f64> {
    SecondOrder {
        b0: 1.0 / b.b0,
        b1: b.a1 / b.b0,
        b2: b.a2 / b.b0,
        a1: b.b1 / b.b0,
        a2: b.b2 / b.b0,
    }
}

/// The matched boost section for the centre `fc`, quality factor `q` and `db >= 0` of gain at `fs`.
///
/// The denominator is the impulse-invariant image of the analog poles: damping `zeta = 1 / (2 A
/// q)`, radius `exp(-zeta w0)`, angle `w0 sqrt(1 - zeta^2)`, and two real poles for `zeta > 1`.
///
/// Let `p0 = cos^2(w/2)`, `p1 = sin^2(w/2)` and `p2 = 4 p0 p1`. The squared magnitude of `c0 + c1
/// z^-1 + c2 z^-2` is `C0 p0 + C1 p1 + C2 p2` with `C0 = (c0 + c1 + c2)^2`, `C1 = (c0 + c2 - c1)^2`
/// and `C2 = -4 c0 c2`. The numerator's `C` follow from three conditions: `C0` is the denominator's
/// `B0` (unit gain at DC), `C1` is the analog squared gain at Nyquist times `B1`, and `C2` makes the
/// response at `w0` the squared centre gain `A^4`. Then `c0 + c2` is half the sum of `sqrt(C0)` and
/// `sqrt(C1)`, `c1` is half their difference and `c0 c2 = -C2 / 4`; `c0` is the larger root, which
/// puts the zeros inside the circle.
fn matched(fc: Hz, q: Q, db: Db, rate: SampleRate) -> SecondOrder<f64> {
    let w0 = fc.to_radians_per_frame(rate).get();
    let (fc, q, fs) = (fc.get(), q.get(), rate.get());
    let a = Db::new(db.get() / 2.0).to_amplitude().get();
    let zeta = 1.0 / (2.0 * a * q);
    let decay = <f64 as Real>::exp(-zeta * w0);
    let shape = if zeta < 1.0 {
        <f64 as Real>::cos(w0 * <f64 as Real>::sqrt(1.0 - zeta * zeta))
    } else {
        Real::cosh(w0 * <f64 as Real>::sqrt(zeta * zeta - 1.0))
    };
    let (a1, a2) = (-2.0 * decay * shape, decay * decay);
    // The squared magnitudes `B` of the denominator and the analog ones to match.
    let (u, d) = (1.0 + a1 + a2, 1.0 - a1 + a2);
    let (b0, b1, b2) = (u * u, d * d, -4.0 * a2);
    let omega = fs / (2.0 * fc);
    let off = 1.0 - omega * omega;
    let nyquist = (off * off + <f64 as Real>::powf(a * omega / q, 2.0))
        / (off * off + <f64 as Real>::powf(omega / (a * q), 2.0));
    let centre = <f64 as Real>::powf(a, 4.0);
    let (p1, p0) = (
        <f64 as Real>::powf(<f64 as Real>::sin(w0 / 2.0), 2.0),
        <f64 as Real>::powf(<f64 as Real>::cos(w0 / 2.0), 2.0),
    );
    let p2 = 4.0 * p0 * p1;
    let c2 = (centre * (b0 * p0 + b1 * p1 + b2 * p2) - b0 * p0 - nyquist * b1 * p1) / p2;
    let v = <f64 as Real>::sqrt(nyquist) * d;
    let sum = (u + v) / 2.0;
    let product = -c2 / 4.0;
    let lead =
        (sum + <f64 as Real>::sqrt(<f64 as Real>::max(sum * sum - 4.0 * product, 0.0))) / 2.0;
    SecondOrder {
        b0: lead,
        b1: (u - v) / 2.0,
        b2: product / lead,
        a1,
        a2,
    }
}

#[cfg(test)]
mod tests;
