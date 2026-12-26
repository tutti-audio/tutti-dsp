use tutti_dsp_section::{DesignError, MAX_Q, MIN_Q, SecondOrder, clamp_cutoff, prewarp};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Unit};

use crate::Sos;
use crate::stage::Stage;

/// A boost or cut around one frequency that keeps its shape near the top of the range.
///
/// This is the *bell* (peaking) band of an equalizer. The usual design squeezes its gain toward the
/// Nyquist frequency (half the sample rate); this one matches the analog bell at 0 Hz, at the
/// centre and at Nyquist. A cut is the exact inverse of the boost of the same size, so the two
/// cancel.
///
/// The width is set by the quality factor `Q`: higher is narrower.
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
///
/// # Method
///
/// The analog bell is `H(s) = (s² + sA/Q + 1) / (s² + s/(AQ) + 1)` in `s / w0`, with
/// `A = 10^(gain / 40)`: a gain of `A²` at the centre and 1 far from it. The bilinear bell of the
/// Audio EQ Cookbook ([`SecondOrder::peaking`](tutti_dsp_section::SecondOrder::peaking)) has the
/// same gain at the centre and at 0 Hz, but is squeezed near Nyquist.
///
/// The poles are the analog ones by impulse invariance, after M. Vicanek, "Matched Second Order
/// Digital Filters", 2016. Matching the gain at Nyquist is the idea of S. J. Orfanidis, "Digital
/// Parametric Equalizer Design With Prescribed Nyquist-Frequency Gain", JAES, 1997.
///
/// For mapping any analog filter, see [`AnalogFilter::matched_z`](crate::AnalogFilter::matched_z).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MatchedBell {
    q: Q,
    gain: BellGain,
}

/// The gain of a [`MatchedBell`] at its centre, in decibels: from -120 to 120.
///
/// Past this `f64` cannot place the gain accurately. At 120 dB it is within a part in 1000 of the
/// figure; at 200 dB and a `Q` of 30 the centre is 14% off.
///
/// # Examples
///
/// [`new`](Self::new) refuses a value outside the range or not a number, and never clamps:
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

impl From<BellGain> for Db {
    fn from(gain: BellGain) -> Self {
        Self::new(gain.0)
    }
}

/// The error returned by [`MatchedBell::design`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BellError {
    /// The centre is not below the Nyquist frequency, or the section is not stable.
    #[error(transparent)]
    Design(#[from] DesignError),
    /// The band is too narrow for this centre, `Q` and gain to be placed accurately.
    ///
    /// The poles sit closer to the unit circle than [`MatchedBell::MIN_DECAY`] allows.
    #[error(
        "the poles decay {decay:e} per frame, under the {min:e} the matched design places accurately: raise the centre, lower the Q or lower the gain"
    )]
    Narrow {
        /// The poles' decay per frame: `w0 / (2AQ)`.
        decay: f64,
        /// The least decay accepted, [`MatchedBell::MIN_DECAY`].
        min: f64,
    },
}

impl MatchedBell {
    /// The least decay per frame of the poles that [`design`](Self::design) accepts: `1e-6`.
    ///
    /// The decay is `w0 / (2AQ)`, with `w0` the centre in radians per frame and
    /// `A = 10^(|gain| / 40)`. Above it, the match at 0 Hz, the centre and Nyquist is within a part
    /// in 1000 of the decibels. That was measured for centres from 1e-5 to 0.8 of Nyquist at 22.05,
    /// 48 and 192 kHz, `Q` from 0.01 to 10000 and gains of 3 to 120 dB. A decade or two below it,
    /// all accuracy is lost.
    pub const MIN_DECAY: f64 = 1e-6;

    /// Creates a bell of quality factor `q` and `gain` at the centre.
    ///
    /// A positive gain boosts, a negative one cuts, and 0 dB changes nothing. The centre comes
    /// later, in [`design`](Self::design). See [`MatchedBell`] for an example.
    #[must_use]
    pub const fn new(q: Q, gain: BellGain) -> Self {
        Self { q, gain }
    }

    /// Returns the quality factor.
    #[must_use]
    pub const fn q(&self) -> Q {
        self.q
    }

    /// Returns the gain at the centre.
    #[must_use]
    pub const fn gain(&self) -> BellGain {
        self.gain
    }

    /// Designs the bell at `centre`, for signals at `rate`, as one section.
    ///
    /// # Errors
    ///
    /// Returns [`BellError::Design`] for a centre that is not above 0 and below Nyquist, or a
    /// section that is not stable. Returns [`BellError::Narrow`] if the centre is too low for the
    /// `Q` and gain. [`design_clamped`](Self::design_clamped) lowers the gain instead of refusing.
    ///
    /// See [`MatchedBell`] for an example.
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

    /// Designs the bell, adjusting what is out of range instead of failing.
    ///
    /// The centre moves into [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the
    /// lower end), the `Q` into [`MIN_Q`] to [`MAX_Q`], and the gain toward 0 dB until the band can
    /// be placed. A centre too low for the `Q` leaves room for at most
    /// `40 log10(w0 / (2Q × MIN_DECAY))` dB; if that is not above 0 dB, nothing changes the signal.
    /// Inside the ranges, the result is bit for bit that of [`design`](Self::design).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{BellGain, MatchedBell};
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// // 100 Hz at a Q of 100 and 100 dB is too narrow; the clamped design lowers the gain.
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
fn inverse(b: SecondOrder) -> SecondOrder {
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
/// Let `p0 = cos^2(w/2)`, `p1 = sin^2(w/2)` and `p2 = 4 p0 p1`. The squared magnitude of
/// `c0 + c1 z^-1 + c2 z^-2` is `C0 p0 + C1 p1 + C2 p2` with `C0 = (c0 + c1 + c2)^2`,
/// `C1 = (c0 + c2 - c1)^2` and `C2 = -4 c0 c2`. The numerator's `C` follow from three conditions:
/// `C0` is the denominator's `B0` (unit gain at DC), `C1` is the analog squared gain at Nyquist
/// times `B1`, and `C2` makes the response at `w0` the squared centre gain `A^4`. Then `c0 + c2` is
/// half the sum of `sqrt(C0)` and `sqrt(C1)`, `c1` is half their difference and `c0 c2 = -C2 / 4`;
/// `c0` is the larger root, which puts the zeros inside the circle.
fn matched(fc: Hz, q: Q, db: Db, rate: SampleRate) -> SecondOrder {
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
