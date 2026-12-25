use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Tail};

use crate::Decay;
use crate::decay::quadratic_poles;
use crate::design::{DesignError, half_gain, omega, unit_delay};
use crate::{FirstOrder, Section, negligible};

/// The second-order section `H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`, in
/// transposed direct form II (after Julius O. Smith, *Introduction to Digital Filters*), with the
/// designs of Robert Bristow-Johnson's *Audio EQ Cookbook*: the lowpass, highpass, bandpass,
/// notch, allpass, peaking and shelving filters, and the two-pole resonator.
///
/// The coefficients are plain data: a response is a constructor, and every constructor returns
/// this type. A design's `a0` is divided out.
///
/// The coefficients and the state are `f64` whatever the audio is: the two poles of a low cutoff are
/// near `z = 1`, where the error grows as the square of `rate / frequency`, so that in `f32` a
/// 20 Hz high-pass at 48 kHz would be several percent off near DC. A [`Filter`](crate::Filter) takes `f32` or `f64` audio and
/// converts a frame on its way into a channel's sections and once on the way out.
///
/// Each response is the bilinear transform of the analog prototype with its corner prewarped to
/// the cutoff (after Zavalishin, *The Art of VA Filter Design*, section 3.8), so the figures the
/// Cookbook gives at the cutoff hold exactly.
///
/// Interpolating two designs ([`Lerp`]) gives sets that are each stable when fixed: the stable
/// `(a1, a2)` pairs are the points of a triangle, which is convex. That says nothing about a
/// recurrence whose coefficients change every few frames: a direct-form section retargeted every
/// 2 to 8 frames between far-apart designs can diverge (an `f64` lowpass at 500 and 2000 Hz, `Q`
/// 5, moved every 8 frames, overflows on noise). A modulated or high-`Q` filter uses
/// [`SvfCoefficients`](crate::SvfCoefficients).
///
/// # Examples
///
/// A lowpass peaks at its cutoff by `Q`:
///
/// ```
/// use tutti_dsp_section::SecondOrder;
/// use tutti_units::{Hz, Q, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let q = Q::new(4.0).unwrap();
/// let lowpass = SecondOrder::lowpass(Hz::new(1_000.0), q, rate).unwrap();
/// let h = lowpass.response(Hz::new(1_000.0), rate);
/// assert!((h.re.hypot(h.im) - 4.0).abs() < 1e-9);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecondOrder {
    /// The numerator at `z^0`.
    pub b0: f64,
    /// The numerator at `z^-1`.
    pub b1: f64,
    /// The numerator at `z^-2`.
    pub b2: f64,
    /// The denominator at `z^-1`.
    pub a1: f64,
    /// The denominator at `z^-2`.
    pub a2: f64,
}

/// The two stored values (state variables) of a [`SecondOrder`] section for one channel.
/// `Default` is the zero state: the filter has seen only zeros.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SecondOrderState([f64; 2]);

impl SecondOrderState {
    /// Returns the stored values `[s0, s1]`: the next output for input `x` is `b0 * x + s0`, and
    /// `s0` then becomes `b1 * x - a1 * y + s1`.
    #[must_use]
    pub fn get(&self) -> [f64; 2] {
        self.0
    }
}

/// The Cookbook's intermediate values at a cutoff and a `Q`.
struct Corner {
    cos: f64,
    sin: f64,
    alpha: f64,
}

impl Corner {
    fn new(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let w = omega(cutoff, rate)?;
        let sin = <f64 as Real>::sin(w);
        Ok(Self {
            cos: <f64 as Real>::cos(w),
            sin,
            alpha: sin / (2.0 * q.get()),
        })
    }
}

impl SecondOrder {
    /// The section that passes its input unchanged: `H(z) = 1`.
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// The section of Cookbook numerator `b` and denominator `a`, divided by `a[0]`.
    fn cookbook(b: [f64; 3], a: [f64; 3]) -> Self {
        let divided = |x: f64| x / a[0];
        Self {
            b0: divided(b[0]),
            b1: divided(b[1]),
            b2: divided(b[2]),
            a1: divided(a[1]),
            a2: divided(a[2]),
        }
    }

    /// Runs one frame: `y = b0 x + s0`, then `s0 = b1 x - a1 y + s1` and `s1 = b2 x - a2 y`.
    ///
    /// A frame that leaves both states under [`negligible()`] sets them to 0 (under the level of the
    /// audio's type through [`Section::tick_for`]). Under flush-to-zero a
    /// product under the smallest normal float is 0, and the ring of a pair of poles near the unit
    /// circle ends in a rotation of the two states near 1e-37 in `f32` and never at 0; with the
    /// states at 0 the section is at its fixed point for silence. The output of the frame is that
    /// of the states it started from, and a signal whose states do not both fall under the level
    /// has the bits it would have without this.
    #[inline]
    pub fn tick(&self, state: &mut SecondOrderState, x: f64) -> f64 {
        self.tick_to(state, x, negligible::<f64>())
    }

    /// [`tick`](Self::tick) with the state set to 0 once both its values are under `level`.
    #[inline]
    fn tick_to(&self, state: &mut SecondOrderState, x: f64, level: f64) -> f64 {
        let [s0, s1] = state.0;
        let y = self.b0 * x + s0;
        let next = [self.b1 * x - self.a1 * y + s1, self.b2 * x - self.a2 * y];
        state.0 = if next[0].abs() < level && next[1].abs() < level {
            [0.0; 2]
        } else {
            next
        };
        y
    }

    /// The lowpass `1 / (s^2 + s / Q + 1)` of corner `cutoff`. Its gain is 1 at DC, 0 at Nyquist
    /// and `Q` at the cutoff.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency.
    pub fn lowpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(cutoff, q, rate)?;
        let half = (1.0 - cos) / 2.0;
        Ok(Self::cookbook(
            [half, 1.0 - cos, half],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// The highpass `s^2 / (s^2 + s / Q + 1)`. Its gain is 0 at DC, 1 at Nyquist and `Q` at the
    /// cutoff.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn highpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(cutoff, q, rate)?;
        let half = (1.0 + cos) / 2.0;
        Ok(Self::cookbook(
            [half, -(1.0 + cos), half],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// The bandpass of constant 0 dB peak gain `(s / Q) / (s^2 + s / Q + 1)`, centred on
    /// `centre`. Its gain is 1 at the centre and 0 at DC and at Nyquist.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn bandpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [alpha, 0.0, -alpha],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// The bandpass of constant skirt gain `s / (s^2 + s / Q + 1)`: its peak gain at `centre` is
    /// `Q`, and its skirts are the same whatever `Q`.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn bandpass_constant_skirt_gain(
        centre: Hz,
        q: Q,
        rate: SampleRate,
    ) -> Result<Self, DesignError> {
        let Corner {
            cos, sin, alpha, ..
        } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [sin / 2.0, 0.0, -sin / 2.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// The notch `(s^2 + 1) / (s^2 + s / Q + 1)`: a zero on the unit circle at `centre`. Its gain
    /// is 1 at DC and at Nyquist and 0 at the centre.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn notch(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [1.0, -2.0 * cos, 1.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// The allpass `(s^2 - s / Q + 1) / (s^2 + s / Q + 1)`: gain 1 at every frequency and a half
    /// turn of phase at `centre`.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn allpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [1.0 - alpha, -2.0 * cos, 1.0 + alpha],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// The peaking equalizer `(s^2 + s A / Q + 1) / (s^2 + s / (A Q) + 1)` with `A = 10^(gain /
    /// 40)`, after the Audio EQ Cookbook (Smith's "Peaking Equalizers" is the same family with `B = 1 /
    /// (A Q)`): gain 1 at DC and at Nyquist and `gain` at `centre`.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass), and [`DesignError::Gain`] for a
    /// gain that is not finite or is beyond [`MAX_GAIN`](crate::MAX_GAIN) either way.
    pub fn peaking(centre: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        let a = half_gain(gain)?;
        Ok(Self::cookbook(
            [1.0 + alpha * a, -2.0 * cos, 1.0 - alpha * a],
            [1.0 + alpha / a, -2.0 * cos, 1.0 - alpha / a],
        ))
    }

    /// The low shelf `A (s^2 + (sqrt A / Q) s + A) / (A s^2 + (sqrt A / Q) s + 1)` with `A =
    /// 10^(gain / 40)`, after the Audio EQ Cookbook (Smith's shelf is first-order and so is another
    /// design): gain `gain` at DC, 1 at Nyquist and half the decibels at `cutoff`.
    ///
    /// # Errors
    ///
    /// The errors of [`peaking`](Self::peaking).
    pub fn low_shelf(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(cutoff, q, rate)?;
        let a = half_gain(gain)?;
        let edge = 2.0 * <f64 as Real>::sqrt(a) * alpha;
        Ok(Self::cookbook(
            [
                a * ((a + 1.0) - (a - 1.0) * cos + edge),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
                a * ((a + 1.0) - (a - 1.0) * cos - edge),
            ],
            [
                (a + 1.0) + (a - 1.0) * cos + edge,
                -2.0 * ((a - 1.0) + (a + 1.0) * cos),
                (a + 1.0) + (a - 1.0) * cos - edge,
            ],
        ))
    }

    /// The high shelf, the low shelf mirrored: gain 1 at DC, `gain` at Nyquist and half the
    /// decibels at `cutoff`.
    ///
    /// # Errors
    ///
    /// The errors of [`peaking`](Self::peaking).
    pub fn high_shelf(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(cutoff, q, rate)?;
        let a = half_gain(gain)?;
        let edge = 2.0 * <f64 as Real>::sqrt(a) * alpha;
        Ok(Self::cookbook(
            [
                a * ((a + 1.0) + (a - 1.0) * cos + edge),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                a * ((a + 1.0) + (a - 1.0) * cos - edge),
            ],
            [
                (a + 1.0) - (a - 1.0) * cos + edge,
                2.0 * ((a - 1.0) - (a + 1.0) * cos),
                (a + 1.0) - (a - 1.0) * cos - edge,
            ],
        ))
    }

    /// The two-pole resonator (after Smith, *Introduction to Digital Filters*): poles at `radius e^(+-jw)`
    /// for the frequency `frequency`, `1 / (1 - 2 R cos w z^-1 + R^2 z^-2)` scaled so that its
    /// gain at `frequency` is 1. The closer `radius` is to 1, the narrower the resonance and the
    /// longer it rings.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a frequency that is not above 0 Hz and below the Nyquist
    /// frequency, and [`DesignError::Radius`] for a radius outside `0..1`.
    pub fn resonator(frequency: Hz, radius: f64, rate: SampleRate) -> Result<Self, DesignError> {
        let w = omega(frequency, rate)?;
        if !(0.0..1.0).contains(&radius) {
            return Err(DesignError::Radius(radius));
        }
        let a1 = -2.0 * radius * <f64 as Real>::cos(w);
        let a2 = radius * radius;
        // The gain of `1 / D` at the resonance is `1 / ((1 - R) |1 - R e^(-2jw)|)`.
        let (c, s) = (<f64 as Real>::cos(2.0 * w), <f64 as Real>::sin(2.0 * w));
        let gain = (1.0 - radius)
            * <f64 as Real>::sqrt(
                (1.0 - radius * c) * (1.0 - radius * c) + radius * radius * s * s,
            );
        Ok(Self::cookbook([gain, 0.0, 0.0], [1.0, a1, a2]))
    }

    /// The bound of the impulse response, from the coefficients as the section runs them: see
    /// [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        Decay::second_order(self.b0, self.b1, self.b2, self.a1, self.a2)
    }

    /// The two poles, the roots of `z^2 + a1 z + a2`, in `f64`.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 2] {
        let (a1, a2) = (self.a1, self.a2);
        let disc = a1 * a1 - 4.0 * a2;
        if disc < 0.0 {
            let im = <f64 as Real>::sqrt(-disc) / 2.0;
            [
                Complex64::new(-a1 / 2.0, im),
                Complex64::new(-a1 / 2.0, -im),
            ]
        } else {
            // The root of larger modulus first, found without the cancellation of `-a1 +- sqrt`.
            let root = <f64 as Real>::sqrt(disc);
            let signed = if a1 >= 0.0 { root } else { -root };
            let big = -(a1 + signed) / 2.0;
            let small = if big == 0.0 { 0.0 } else { a2 / big };
            [Complex64::new(big, 0.0), Complex64::new(small, 0.0)]
        }
    }

    /// The larger pole modulus: the slowest decay per frame. The section is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let [p, q] = self.poles();
        let modulus = |z: Complex64| <f64 as Real>::sqrt(z.re * z.re + z.im * z.im);
        <f64 as Real>::max(modulus(p), modulus(q))
    }

    /// `H(e^jw)` at `frequency`, evaluated from the coefficients in `f64`. Poorly conditioned for
    /// a pole very near `z = 1` at a frequency near DC.
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let z1 = unit_delay(frequency, rate);
        let z2 = z1 * z1;
        (self.b0 + self.b1 * z1 + self.b2 * z2) / (1.0 + self.a1 * z1 + self.a2 * z2)
    }
}

impl<F: Real> From<FirstOrder<F>> for SecondOrder {
    /// The first-order section as a second-order one with a zero second numerator and
    /// denominator coefficient: the same transfer function.
    fn from(section: FirstOrder<F>) -> Self {
        Self {
            b0: section.b0.into(),
            b1: section.b1.into(),
            b2: 0.0,
            a1: section.a1.into(),
            a2: 0.0,
        }
    }
}

impl Lerp for SecondOrder {
    /// Each coefficient blended linearly. The pairs `(a1, a2)` of the stable sections are the
    /// points of a triangle, which is convex, so every blend of two stable sets is stable as a
    /// frozen filter. A section whose coefficients move every few frames is not guaranteed
    /// stable in the direct form: see [`SecondOrder`].
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            b0: lerp_step(self.b0, to.b0, k, n),
            b1: lerp_step(self.b1, to.b1, k, n),
            b2: lerp_step(self.b2, to.b2, k, n),
            a1: lerp_step(self.a1, to.a1, k, n),
            a2: lerp_step(self.a2, to.a2, k, n),
        }
    }

    /// The sum of the changes of the coefficients.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.b0, to.b0)
            + step_distance(self.b1, to.b1)
            + step_distance(self.b2, to.b2)
            + step_distance(self.a1, to.a1)
            + step_distance(self.a2, to.a2)
    }
}

impl SecondOrder {
    /// The bound of what the section gives from `state` with no input.
    fn zero_input(&self, state: &SecondOrderState) -> Decay {
        let mut state = *state;
        let y = [(); 2].map(|()| self.tick(&mut state, 0.0));
        Decay::zero_input(&quadratic_poles(self.a1, self.a2), &y)
    }
}

impl Section for SecondOrder {
    type Sample = f64;
    const IDENTITY: Self = Self::IDENTITY;
    type State = SecondOrderState;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: f64) -> f64 {
        SecondOrder::tick(self, state, x)
    }

    #[inline]
    fn tick_for<A: Real>(&self, state: &mut Self::State, x: f64) -> f64 {
        self.tick_to(state, x, negligible::<A>().into())
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(|s| s.is_finite())
    }

    fn tail(&self, floor: Db) -> Tail {
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.spectral_radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.decay().weight(s)
    }

    fn head(&self) -> f64 {
        self.decay().head()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        self.zero_input(state).peak_tail(level)
    }
}

#[cfg(test)]
mod tests;
