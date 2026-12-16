use tutti_dsp_section::{DesignError, SecondOrder};
use tutti_units::{Db, Hz, Q, Real, SampleRate};

use crate::Sos;
use crate::stage::Stage;
use tutti_dsp_section::prewarp;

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
/// Equalizer Design With Prescribed Nyquist-Frequency Gain" (JAES, 1997), which was not checked
/// against this numerator.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::MatchedBell;
/// use tutti_units::{Db, Hz, Q, SampleRate};
///
/// let bell = MatchedBell::new(Q::BUTTERWORTH, Db::new(12.0))
///     .design(Hz::new(8_000.0), SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(bell.len(), 1);
/// assert!(bell.is_stable());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchedBell {
    q: Q,
    gain: Db,
}

impl MatchedBell {
    /// The largest gain magnitude [`design`](Self::design) takes: 120 dB.
    // The squared amplitude gain `A^4` is then 1e12 at the centre, which `f64` still places to a
    // part in 1e3 of the stated decibels; at 200 dB and a Q of 30 the centre is 14% off.
    pub const MAX_GAIN: Db = Db::new(120.0);

    /// Creates a bell of quality factor `q` and `gain` at the centre: a boost for a positive
    /// gain, a cut for a negative one, the identity at 0 dB. The gain is checked by
    /// [`design`](Self::design).
    #[must_use]
    pub const fn new(q: Q, gain: Db) -> Self {
        Self { q, gain }
    }

    /// The quality factor.
    #[must_use]
    pub const fn q(&self) -> Q {
        self.q
    }

    /// The gain at the centre.
    #[must_use]
    pub const fn gain(&self) -> Db {
        self.gain
    }

    /// Designs the bell at `centre` and `rate`: one section.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a centre outside `(0, Nyquist)`, [`DesignError::Gain`] for a
    /// gain that is not finite or is past [`MAX_GAIN`](Self::MAX_GAIN) either way (not the
    /// `MAX_GAIN` of `tutti_dsp_section`, 200 dB), and [`DesignError::Unstable`] if the
    /// arguments design a section that is not stable.
    pub fn design(&self, centre: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        prewarp(centre, rate)?;
        if !(self.gain.get().is_finite() && self.gain.get().abs() <= Self::MAX_GAIN.get()) {
            return Err(DesignError::Gain(self.gain));
        }
        let boost = matched(centre, self.q, Db::new(self.gain.get().abs()), rate);
        let direct = if self.gain.get() < 0.0 {
            inverse(boost)
        } else {
            boost
        };
        let stage = Stage::of_direct(direct).ok_or(DesignError::Unstable)?;
        let mut sos = Sos::new(rate);
        sos.push(stage);
        Ok(sos)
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
        libm::cosh(w0 * <f64 as Real>::sqrt(zeta * zeta - 1.0))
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
