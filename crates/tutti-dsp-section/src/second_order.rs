use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Tail};

use crate::Decay;
use crate::decay::quadratic_poles;
use crate::design::{DesignError, half_gain, omega, unit_delay};
use crate::{FirstOrder, Section, negligible};

/// The everyday tone filter: low-pass, high-pass, band-pass, notch, all-pass, EQ bell and shelves.
///
/// This is a *biquad*, a second-order section. Each constructor designs one response; all return
/// this type. Put it in a [`Filter`](crate::Filter) to run it over audio.
///
/// `Q` says how narrow or sharp the response is around its frequency. [`Q::BUTTERWORTH`] is the
/// neutral choice.
///
/// For a cutoff that moves quickly, take [`Svf`](crate::Svf) instead.
///
/// # Examples
///
/// A low-pass with a high `Q` boosts its cutoff by exactly `Q`:
///
/// ```
/// use tutti_dsp_section::SecondOrder;
/// use tutti_units::{Hz, Q, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let q = Q::new(4.0).unwrap();
/// let lowpass = SecondOrder::lowpass(Hz::new(1_000.0), q, rate)?;
/// // `response` gives the gain and phase at a frequency, as a complex number.
/// let h = lowpass.response(Hz::new(1_000.0), rate);
/// assert!((h.re.hypot(h.im) - 4.0).abs() < 1e-9);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Moving the cutoff
///
/// Do not redesign this type every few samples. The output can grow without limit, even though each
/// design alone is stable.
///
/// For instance, an `f64` low-pass moved between 500 Hz and 2000 Hz at `Q` 5 every 8 samples
/// overflows on noise. Use [`SvfCoefficients`](crate::SvfCoefficients) there.
///
/// # Precision
///
/// The coefficients and the state are `f64`, whatever the audio is. In `f32`, a 20 Hz high-pass at
/// 48 kHz would be several percent off near 0 Hz.
///
/// A [`Filter`](crate::Filter) converts each sample on the way in and on the way out.
///
/// # Algorithm
///
/// `H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`, in transposed direct form II
/// (Julius O. Smith, *Introduction to Digital Filters*). `a0` is divided out.
///
/// The designs are those of Robert Bristow-Johnson's *Audio EQ Cookbook*. Each is the bilinear
/// transform of an analog filter, adjusted so the cutoff lands exactly (Zavalishin, section 3.8).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecondOrder {
    /// The coefficient of the current input.
    pub b0: f64,
    /// The coefficient of the input one sample back.
    pub b1: f64,
    /// The coefficient of the input two samples back.
    pub b2: f64,
    /// The feedback coefficient of the output one sample back.
    pub a1: f64,
    /// The feedback coefficient of the output two samples back.
    pub a2: f64,
}

/// What a [`SecondOrder`] remembers for one channel.
///
/// The default is silence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SecondOrderState([f64; 2]);

impl SecondOrderState {
    /// Returns the two stored values `[s0, s1]`.
    ///
    /// The next output for input `x` is `b0 * x + s0`. Then `s0` becomes `b1 * x - a1 * y + s1`.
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
    /// The section that passes its input unchanged.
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

    // Under flush-to-zero a product under the smallest normal float is 0, and the ring of a pair of
    // poles near the unit circle would end in a rotation of the two states near 1e-37 in `f32`, never
    // at 0. The output of the frame is that of the states it started from, and a signal whose states do
    // not both fall under the level has the bits it would have without the snap.
    /// Filters one sample: returns the output and updates `state`.
    ///
    /// A [`Filter`](crate::Filter) does this for whole blocks. Call it yourself to keep one state
    /// per voice.
    ///
    /// Once both stored values are under [`negligible()`], they are set to zero, so a fading filter
    /// ends at exactly zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{SecondOrder, SecondOrderState};
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let lowpass = SecondOrder::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, SampleRate::HZ_48000)?;
    /// let mut state = SecondOrderState::default();
    /// let last = (0..2_000).map(|_| lowpass.tick(&mut state, 1.0)).last().unwrap();
    /// // A constant passes a low-pass unchanged.
    /// assert!((last - 1.0).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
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

    /// Creates a low-pass: it keeps what is below `cutoff` and makes the rest darker.
    ///
    /// The gain is 1 at 0 Hz, `Q` at the cutoff and 0 at *Nyquist* (half the sample rate). It falls
    /// 12 dB per octave.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `cutoff` is above 0 Hz and below Nyquist.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let filter = SecondOrder::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate)?;
    /// let gain = |f: f64| {
    ///     let h = filter.response(Hz::new(f), rate);
    ///     h.re.hypot(h.im)
    /// };
    /// assert!((gain(0.0) - 1.0).abs() < 1e-9);
    /// assert!(gain(24_000.0) < 1e-9);
    /// // A cutoff above half the sample rate cannot be made.
    /// assert!(SecondOrder::lowpass(Hz::new(30_000.0), Q::BUTTERWORTH, rate).is_err());
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn lowpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(cutoff, q, rate)?;
        let half = (1.0 - cos) / 2.0;
        Ok(Self::cookbook(
            [half, 1.0 - cos, half],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// Creates a high-pass: it removes what is below `cutoff`, such as rumble.
    ///
    /// The gain is 0 at 0 Hz, `Q` at the cutoff and 1 at Nyquist.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let filter = SecondOrder::highpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate)?;
    /// let gain = |f: f64| {
    ///     let h = filter.response(Hz::new(f), rate);
    ///     h.re.hypot(h.im)
    /// };
    /// assert!(gain(0.0) < 1e-9);
    /// assert!((gain(24_000.0) - 1.0).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn highpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(cutoff, q, rate)?;
        let half = (1.0 + cos) / 2.0;
        Ok(Self::cookbook(
            [half, -(1.0 + cos), half],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// Creates a band-pass: it keeps a band around `centre` and removes the rest.
    ///
    /// The gain is 1 at the centre and 0 at 0 Hz and at Nyquist. A higher `Q` keeps a narrower
    /// band.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let q = Q::new(4.0).unwrap();
    /// let filter = SecondOrder::bandpass(Hz::new(1_000.0), q, rate)?;
    /// // The same band with its peak at `Q` in place of 1:
    /// let skirt = SecondOrder::bandpass_constant_skirt_gain(Hz::new(1_000.0), q, rate)?;
    /// let gain = |filter: &SecondOrder| {
    ///     let h = filter.response(Hz::new(1_000.0), rate);
    ///     h.re.hypot(h.im)
    /// };
    /// assert!((gain(&filter) - 1.0).abs() < 1e-9);
    /// assert!((gain(&skirt) - 4.0).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn bandpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [alpha, 0.0, -alpha],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// Creates a band-pass whose peak gain is `Q`, so its far sides stay put as `Q` changes.
    ///
    /// Take [`bandpass`](Self::bandpass) to keep the peak at 1.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`bandpass`](Self::bandpass) for an example of both.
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

    /// Creates a notch: it removes a narrow band around `centre`, such as mains hum.
    ///
    /// The gain is 0 at the centre and 1 at 0 Hz and at Nyquist.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let filter = SecondOrder::notch(Hz::new(50.0), Q::BUTTERWORTH, rate)?;
    /// let h = filter.response(Hz::new(50.0), rate);
    /// assert!(h.re.hypot(h.im) < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn notch(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [1.0, -2.0 * cos, 1.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// Creates an all-pass: every frequency keeps its level, and only the timing (phase) changes.
    ///
    /// At `centre` the output is half a cycle behind the input. Phasers and reverbs are built from
    /// all-passes.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let filter = SecondOrder::allpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate)?;
    /// // Half a cycle behind: the gain is -1.
    /// let h = filter.response(Hz::new(1_000.0), rate);
    /// assert!((h.re + 1.0).abs() < 1e-9 && h.im.abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn allpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        Ok(Self::cookbook(
            [1.0 - alpha, -2.0 * cos, 1.0 + alpha],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        ))
    }

    /// Creates an EQ bell: it boosts or cuts a band around `centre` by `gain`.
    ///
    /// The gain is `gain` at the centre and 1 at 0 Hz and at Nyquist. A higher `Q` gives a narrower
    /// bell; [`q_from_bandwidth`](crate::q_from_bandwidth) gives the `Q` for a width in octaves.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass), and [`DesignError::Gain`]
    /// if `gain` is not finite or is beyond [`MAX_GAIN`](crate::MAX_GAIN) either way.
    ///
    /// # Examples
    ///
    /// A boost of 12 dB at 1 kHz:
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Db, Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let bell = SecondOrder::peaking(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(12.0), rate)?;
    /// let h = bell.response(Hz::new(1_000.0), rate);
    /// // 12 dB is about four times the amplitude.
    /// assert!((h.re.hypot(h.im) - 10f64.powf(12.0 / 20.0)).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn peaking(centre: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let Corner { cos, alpha, .. } = Corner::new(centre, q, rate)?;
        let a = half_gain(gain)?;
        Ok(Self::cookbook(
            [1.0 + alpha * a, -2.0 * cos, 1.0 - alpha * a],
            [1.0 + alpha / a, -2.0 * cos, 1.0 - alpha / a],
        ))
    }

    /// Creates a bass control: it boosts or cuts everything below `cutoff` by `gain`.
    ///
    /// The gain is `gain` at 0 Hz, 1 at Nyquist, and half of `gain` in decibels at the cutoff.
    ///
    /// This is the Cookbook's second-order shelf. The gentler first-order one is
    /// [`FirstOrder::low_shelf`].
    ///
    /// # Errors
    ///
    /// As for [`peaking`](Self::peaking).
    ///
    /// # Examples
    ///
    /// A fuller bass, and a brighter treble with [`high_shelf`](Self::high_shelf):
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Db, Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let (q, boost) = (Q::BUTTERWORTH, Db::new(6.0));
    /// let bass = SecondOrder::low_shelf(Hz::new(200.0), q, boost, rate)?;
    /// let treble = SecondOrder::high_shelf(Hz::new(4_000.0), q, boost, rate)?;
    /// let gain = |filter: &SecondOrder, f: f64| {
    ///     let h = filter.response(Hz::new(f), rate);
    ///     h.re.hypot(h.im)
    /// };
    /// let six_db = 10f64.powf(6.0 / 20.0);
    /// assert!((gain(&bass, 0.0) - six_db).abs() < 1e-9);
    /// assert!((gain(&bass, 24_000.0) - 1.0).abs() < 1e-9);
    /// assert!((gain(&treble, 24_000.0) - six_db).abs() < 1e-9);
    /// assert!((gain(&treble, 0.0) - 1.0).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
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

    /// Creates a treble control: it boosts or cuts everything above `cutoff` by `gain`.
    ///
    /// The gain is 1 at 0 Hz, `gain` at Nyquist, and half of `gain` in decibels at the cutoff.
    ///
    /// # Errors
    ///
    /// As for [`peaking`](Self::peaking).
    ///
    /// See [`low_shelf`](Self::low_shelf) for an example of both.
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

    /// Creates a resonator: a filter that rings at `frequency`, like a struck object.
    ///
    /// The gain at `frequency` is 1. The closer `radius` is to 1, the narrower the resonance and
    /// the longer it rings.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `frequency` is above 0 Hz and below Nyquist, and
    /// [`DesignError::Radius`] for a radius outside `0..1`.
    ///
    /// # Algorithm
    ///
    /// Two poles at `radius e^(±jw)` (Smith, *Introduction to Digital Filters*), scaled to a gain
    /// of 1 at `frequency`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let ping = SecondOrder::resonator(Hz::new(440.0), 0.999, rate)?;
    /// let h = ping.response(Hz::new(440.0), rate);
    /// assert!((h.re.hypot(h.im) - 1.0).abs() < 1e-9);
    /// assert!((ping.spectral_radius() - 0.999).abs() < 1e-9);
    /// // A radius of 1 would never stop.
    /// assert!(SecondOrder::resonator(Hz::new(440.0), 1.0, rate).is_err());
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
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

    /// Returns a bound on how the response to a click dies away: see [`Decay`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    /// use tutti_units::{Db, Tail};
    ///
    /// assert_eq!(SecondOrder::IDENTITY.decay().tail(Db::new(-60.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn decay(&self) -> Decay {
        Decay::second_order(self.b0, self.b1, self.b2, self.a1, self.a2)
    }

    /// Returns the two poles, the roots of `z^2 + a1 z + a2`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    ///
    /// let [p, q] = SecondOrder { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: -0.25 }.poles();
    /// assert_eq!((p.re, q.re), (-0.5, 0.5));
    /// ```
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

    /// Returns the larger pole magnitude: how slowly the filter forgets.
    ///
    /// The filter is stable below 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::SecondOrder;
    ///
    /// let filter = SecondOrder { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: -0.25 };
    /// assert_eq!(filter.spectral_radius(), 0.5);
    /// ```
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let [p, q] = self.poles();
        let modulus = |z: Complex64| <f64 as Real>::sqrt(z.re * z.re + z.im * z.im);
        <f64 as Real>::max(modulus(p), modulus(q))
    }

    /// Returns the gain and phase of the filter at `frequency`, as the complex number `H(e^jw)`.
    ///
    /// It loses accuracy near 0 Hz when the cutoff is very low.
    /// [`Svf::response`](crate::Svf::response) does not.
    ///
    /// See [`SecondOrder`] for an example.
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let z1 = unit_delay(frequency, rate);
        let z2 = z1 * z1;
        (self.b0 + self.b1 * z1 + self.b2 * z2) / (1.0 + self.a1 * z1 + self.a2 * z2)
    }
}

/// The same filter as a second-order section.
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

/// Blends each coefficient. A blend of two stable designs is stable while it holds still; see
/// [moving the cutoff](SecondOrder#moving-the-cutoff).
impl Lerp for SecondOrder {
    /// Blends each coefficient.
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
