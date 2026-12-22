use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Tail, Unit};

use crate::Decay;
use crate::design::{DesignError, clamp_gain, half_gain, prewarp, prewarp_clamped};
use crate::negligible;
use crate::{SecondOrder, Section};

/// The second-order state-variable filter (SVF) as a design: the integrator gain `g`, the damping
/// `k` and the mix of the three signals the filter has (the input, its band-pass state and its
/// low-pass state), from which every response is a weighted sum.
///
/// This is the filter of Vadim Zavalishin, *The Art of VA Filter Design*, chapter 4 (the
/// trapezoidal integrator of section 3.6, the zero-delay feedback of section 3.9 and the
/// "further filter types" of section 4.7) in the form Andrew Simper gives it. A response is a
/// constructor, and each one is the bilinear transform of the analog prototype `1 / (s^2 + k s +
/// 1)` with its corner prewarped to the cutoff, so the section has the transfer function of the
/// [`SecondOrder`] of the same name and `Q`: [`From<Svf>`](SecondOrder#impl-From%3CSvf%3CF%3E%3E-for-SecondOrder%3CF%3E)
/// converts one into the other. What the SVF has that the direct form lacks is its realization:
/// two integrator states that keep their precision at a low cutoff, and a recurrence that stays
/// bounded under fast modulation of the cutoff in the cases tested. It is the section for a low cutoff at a high rate.
///
/// `Svf` is the design; [`SvfCoefficients`] is what a [`Filter`](crate::Filter) runs.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{Filter, Svf, SvfCoefficients};
/// use tutti_buffers::ChannelCount;
/// use tutti_units::{Hz, Q, SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let design = Svf::<f32>::lowpass(Hz::new(80.0), Q::BUTTERWORTH, rate).unwrap();
/// let _runner = Filter::new(ChannelCount::STEREO, SvfCoefficients::from(design), Samples::new(16));
/// ```
///
/// # Serde
///
/// With the `serde` feature a filter saves as its [`SvfParts`] and is read back through
/// [`from_parts`](Self::from_parts), so a gain or damping that is not finite and above 0, or a
/// weight that is not finite, is refused with its error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Svf<F> {
    g: F,
    k: F,
    m0: F,
    m1: F,
    m2: F,
}

/// The integrator gain `g` of a state-variable filter: finite and above 0, so the poles of a filter
/// built on it are inside the unit circle. For a cutoff it is `tan(pi * cutoff / rate)`
/// ([`from_cutoff`](Self::from_cutoff), the [`prewarp`] of Zavalishin, section 3.8). A table or an
/// approximation of that `tan` holds `IntegratorGain` values, so a per-sample retarget checks
/// nothing: see [`Svf::with_integrator_gain`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::IntegratorGain;
/// use tutti_units::{Hz, SampleRate};
///
/// // A quarter of the rate is the digital frequency pi / 2: `tan(pi / 4) = 1`.
/// let g = IntegratorGain::from_cutoff(Hz::new(12_000.0), SampleRate::HZ_48000).unwrap();
/// assert!((g.get() - 1.0).abs() < 1e-15);
/// assert!(IntegratorGain::new(0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = f64::MIN_POSITIVE, max = f64::MAX))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct IntegratorGain(f64);

impl IntegratorGain {
    /// `tan(pi * cutoff / rate)`, the gain of the integrator tuned at `cutoff`.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency, as [`prewarp`].
    pub fn from_cutoff(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        // A cutoff inside the open range puts `tan` strictly between 0 and infinity, except where
        // rounding takes it to 0 or beyond the range: that cutoff cannot be placed either.
        Self::new(g).ok_or(DesignError::Cutoff {
            cutoff,
            nyquist: Hz::new(rate.get() / 2.0),
        })
    }
}

/// The two integrator states of an [`SvfCoefficients`] section for one channel. `Default` is the
/// zero state: the filter has seen only zeros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvfState<F> {
    ic1eq: F,
    ic2eq: F,
}

impl<F: Real> Default for SvfState<F> {
    fn default() -> Self {
        Self {
            ic1eq: F::ZERO,
            ic2eq: F::ZERO,
        }
    }
}

impl<F: Real> SvfState<F> {
    /// Returns the values stored in the two integrators, `[ic1eq, ic2eq]`: the band-pass and the
    /// low-pass integrator (the names Andrew Simper's derivation of the trapezoidal state-variable
    /// filter uses).
    #[must_use]
    pub fn get(&self) -> [F; 2] {
        [self.ic1eq, self.ic2eq]
    }
}

/// The coefficients a state-variable filter runs on, stored in the form that stays accurate at a
/// low cutoff: with `a1 = 1 / (1 + g (g + k))`, the filter holds `d = 1 - a1 = g (g + k) / (1 + g
/// (g + k))`, which is within `g (g + k)` of zero where `a1` is within it of one, and `a2 = g
/// a1`, `a3 = g a2`, and the mix.
///
/// The fields are public: a set with no relation between them still runs, and an app that gives
/// each of its voices a cutoff of its own builds the sets by hand. A set built by [`Svf`] is
/// stable; a set made of positive `d`, `a2` and `a3` of a stable one stays stable.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvfCoefficients<F> {
    /// `1 - a1`, computed without the cancellation.
    pub d: F,
    /// `g a1`.
    pub a2: F,
    /// `g^2 a1`.
    pub a3: F,
    /// The weight of the input in the output.
    pub m0: F,
    /// The weight of the band-pass state in the output.
    pub m1: F,
    /// The weight of the low-pass state in the output.
    pub m2: F,
}

/// The parameters of a state-variable filter: the prewarped integrator gain `g`, the damping `k`
/// and the weights of the three signals the output mixes.
///
/// The fields are named so that the three weights cannot be transposed. They are in `f64`, the
/// precision a design is solved in; [`Svf::from_parts`] narrows them to the filter's `F`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvfParts {
    /// The integrator gain `g = tan(pi * cutoff / rate)`, as [`prewarp`] returns it.
    pub g: f64,
    /// The damping `k = 1 / Q`.
    pub k: f64,
    /// The weight of the input in the output.
    pub m0: f64,
    /// The weight of the band-pass state in the output.
    pub m1: f64,
    /// The weight of the low-pass state in the output.
    pub m2: f64,
}

#[cfg(feature = "serde")]
impl<F: Real> serde::Serialize for Svf<F> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        SvfParts {
            g: self.g.into(),
            k: self.k.into(),
            m0: self.m0.into(),
            m1: self.m1.into(),
            m2: self.m2.into(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Real> serde::Deserialize<'de> for Svf<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let parts = <SvfParts as serde::Deserialize>::deserialize(deserializer)?;
        Self::from_parts(parts).map_err(serde::de::Error::custom)
    }
}

/// The design of one response: the prewarped gain `g`, the damping `k` and the mix, in `f64`.
struct Solved {
    g: f64,
    k: f64,
    mix: [f64; 3],
}

/// The roots of `s^2 + k s + 1`, mapped through `z = (1 + g s) / (1 - g s)`.
fn poles(g: f64, k: f64) -> [Complex64; 2] {
    let map = |s: Complex64| {
        let one = Complex64::new(1.0, 0.0);
        (one + s * g) / (one - s * g)
    };
    let disc = k * k - 4.0;
    if disc < 0.0 {
        let s = Complex64::new(-k / 2.0, <f64 as Real>::sqrt(-disc) / 2.0);
        [map(s), map(Complex64::new(s.re, -s.im))]
    } else {
        // The two real roots, `fast * slow = 1`, found without cancelling.
        let fast = -(k + <f64 as Real>::sqrt(disc)) / 2.0;
        [
            map(Complex64::new(fast, 0.0)),
            map(Complex64::new(1.0 / fast, 0.0)),
        ]
    }
}

fn modulus(z: Complex64) -> f64 {
    <f64 as Real>::sqrt(z.re * z.re + z.im * z.im)
}

impl<F: Real> Svf<F> {
    /// The lowest cutoff the clamped designs reach: [`MIN_CUTOFF`](crate::MIN_CUTOFF), 1 Hz.
    pub const MIN_CUTOFF: Hz = crate::MIN_CUTOFF;

    /// The highest cutoff the clamped designs reach, as a fraction of the sample rate:
    /// [`MAX_CUTOFF_OF_RATE`](crate::MAX_CUTOFF_OF_RATE), 0.499.
    pub const MAX_CUTOFF_OF_RATE: f64 = crate::MAX_CUTOFF_OF_RATE;

    /// The lowest `Q` the clamped designs reach: [`MIN_Q`](crate::MIN_Q), 0.01.
    pub const MIN_Q: Q = crate::MIN_Q;

    /// The highest `Q` the clamped designs reach: [`MAX_Q`](crate::MAX_Q), 1000.
    pub const MAX_Q: Q = crate::MAX_Q;

    fn new(solved: Solved) -> Self {
        let [m0, m1, m2] = solved.mix;
        Self {
            g: F::from_design(solved.g),
            k: F::from_design(solved.k),
            m0: F::from_design(m0),
            m1: F::from_design(m1),
            m2: F::from_design(m2),
        }
    }

    /// Creates a state-variable filter from its internal parameters, narrowed to `F` once.
    ///
    /// The transfer function is `m0 + (m1 s + m2) / (s^2 + k s + 1)` under
    /// `s = (z - 1) / (g (z + 1))`, with the values of [`SvfParts`]. Use this when none of the
    /// named constructors ([`lowpass`](Self::lowpass), ...) places the poles or zeros needed.
    ///
    /// # Errors
    ///
    /// [`DesignError::Integrator`] if `g` or `k` is not finite and above 0 (the poles would not be
    /// inside the unit circle), and [`DesignError::Mix`] if a mix weight is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{DesignError, Svf, SvfParts};
    /// use tutti_units::{Hz, SampleRate, Tail};
    ///
    /// // The lowpass of the named constructor: the weights (0, 0, 1).
    /// let g = tutti_dsp_section::prewarp(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
    /// let parts = SvfParts { g, k: core::f64::consts::SQRT_2, m0: 0.0, m1: 0.0, m2: 1.0 };
    /// let svf = Svf::<f64>::from_parts(parts).unwrap();
    /// // It is 1 at DC, whatever the cutoff.
    /// let dc = svf.response(Hz::new(1e-3), SampleRate::HZ_48000);
    /// assert!((dc.re - 1.0).abs() < 1e-9);
    /// // A damping of 0 would put the poles on the unit circle.
    /// let undamped = SvfParts { k: 0.0, ..parts };
    /// assert!(matches!(Svf::<f64>::from_parts(undamped), Err(DesignError::Integrator { .. })));
    /// ```
    pub fn from_parts(parts: SvfParts) -> Result<Self, DesignError> {
        let SvfParts { g, k, m0, m1, m2 } = parts;
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !(positive(g) && positive(k)) {
            return Err(DesignError::Integrator { g, k });
        }
        if ![m0, m1, m2].iter().all(|m| m.is_finite()) {
            return Err(DesignError::Mix);
        }
        Ok(Self::new(Solved {
            g,
            k,
            mix: [m0, m1, m2],
        }))
    }

    /// The same filter with the integrator gain `g` in place of its own: the damping and the mix
    /// are kept. This is the cutoff of a lowpass, highpass, bandpass, notch or allpass moved
    /// without redesigning it, and the path of a cutoff that changes every sample.
    ///
    /// A cutoff modulated at audio rate costs, per sample, one [`IntegratorGain`] (a `tan` through
    /// [`IntegratorGain::from_cutoff`], or a table or an approximation of it that holds
    /// `IntegratorGain` values, which nothing checks again), this method, the conversion to
    /// [`SvfCoefficients`] (one division) and [`SvfCoefficients::tick`]. No
    /// [`Filter`](crate::Filter) and no ramp take part: the state is the caller's [`SvfState`], and
    /// the recurrence stays bounded under a `g` that moves every sample in the cases the tests
    /// measure (see [`Lerp`] on [`SvfCoefficients`]). At a constant
    /// `g` the result is the filter [`Svf::lowpass`] and the others design, bit for bit. On a
    /// shelf or a peaking filter `g` also carries the shelf's `sqrt(A)` tuning, so `g` there is
    /// not the cutoff's prewarp.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{IntegratorGain, Svf, SvfCoefficients, SvfState};
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let lowpass = Svf::<f32>::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate).unwrap();
    /// let mut state = SvfState::default();
    /// let mut last = 0.0;
    /// for n in 0..64 {
    ///     // The cutoff alternates every sample.
    ///     let cutoff = if n % 2 == 0 { 200.0 } else { 8_000.0 };
    ///     let g = IntegratorGain::from_cutoff(Hz::new(cutoff), rate).unwrap();
    ///     let coefficients = SvfCoefficients::from(lowpass.with_integrator_gain(g));
    ///     last = coefficients.tick(&mut state, 1.0);
    /// }
    /// assert!(last.is_finite());
    /// ```
    #[must_use]
    pub fn with_integrator_gain(self, g: IntegratorGain) -> Self {
        Self {
            g: F::from_design(g.get()),
            ..self
        }
    }

    /// The prototype tuned at `cutoff` with the damping `1 / q` and `mix`.
    fn tuned(
        cutoff: Hz,
        q: Q,
        rate: SampleRate,
        mix: impl FnOnce(f64) -> [f64; 3],
    ) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let k = 1.0 / q.get();
        Ok(Self::new(Solved { g, k, mix: mix(k) }))
    }

    /// The cutoffs the clamped designs ([`lowpass_clamped`](Self::lowpass_clamped) and the others)
    /// reach at `rate`: from [`MIN_CUTOFF`](Self::MIN_CUTOFF) up to
    /// [`MAX_CUTOFF_OF_RATE`](Self::MAX_CUTOFF_OF_RATE) of the rate, or from that upper edge alone
    /// where the rate is so low that 1 Hz is above it. Every cutoff in the band is above 0 Hz and
    /// below the Nyquist frequency, so the fallible designs accept it too.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::Svf;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let band = Svf::<f32>::cutoff_range(SampleRate::HZ_48000);
    /// assert_eq!(*band.start(), Hz::new(1.0));
    /// assert_eq!(*band.end(), Hz::new(0.499 * 48_000.0));
    /// ```
    #[must_use]
    pub fn cutoff_range(rate: SampleRate) -> core::ops::RangeInclusive<Hz> {
        crate::cutoff_range(rate)
    }

    /// `cutoff` moved into [`cutoff_range`](Self::cutoff_range) (NaN gives the lower edge) and the
    /// prewarped gain of it.
    fn clamped_gain(cutoff: Hz, rate: SampleRate) -> f64 {
        prewarp_clamped(cutoff, rate)
    }

    /// `q` moved into [`MIN_Q`](Self::MIN_Q) up to [`MAX_Q`](Self::MAX_Q), and the damping `1 / Q`
    /// of it.
    fn clamped_damping(q: Q) -> f64 {
        1.0 / <f64 as Real>::min(
            <f64 as Real>::max(q.get(), Self::MIN_Q.get()),
            Self::MAX_Q.get(),
        )
    }

    /// `q` moved into [`MIN_Q`](Self::MIN_Q) up to [`MAX_Q`](Self::MAX_Q).
    fn clamped_q(q: Q) -> f64 {
        <f64 as Real>::min(
            <f64 as Real>::max(q.get(), Self::MIN_Q.get()),
            Self::MAX_Q.get(),
        )
    }

    /// The amplitude `A = 10^(gain / 40)` of `gain` moved into [`MAX_GAIN`](crate::MAX_GAIN) either way (NaN reads as
    /// 0 dB).
    fn clamped_half_gain(gain: Db) -> f64 {
        Db::new(0.5 * clamp_gain(gain).get()).to_amplitude().get()
    }

    /// The prototype tuned at the clamped `cutoff` with the clamped `q` and `mix`.
    fn tuned_clamped(
        cutoff: Hz,
        q: Q,
        rate: SampleRate,
        mix: impl FnOnce(f64) -> [f64; 3],
    ) -> Self {
        let k = Self::clamped_damping(q);
        Self::new(Solved {
            g: Self::clamped_gain(cutoff, rate),
            k,
            mix: mix(k),
        })
    }

    /// As [`lowpass`](Self::lowpass) with `cutoff` moved into [`cutoff_range`](Self::cutoff_range)
    /// and `q` into [`MIN_Q`](Self::MIN_Q) up to [`MAX_Q`](Self::MAX_Q), so no value is refused. A
    /// cutoff that is NaN reads as the lower edge of the band. Inside the ranges it is the filter
    /// `lowpass` designs, bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::Svf;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// // A cutoff above Nyquist reads as the top of the band.
    /// let top = *Svf::<f64>::cutoff_range(rate).end();
    /// assert_eq!(
    ///     Svf::<f64>::lowpass_clamped(Hz::new(1e9), Q::BUTTERWORTH, rate),
    ///     Svf::<f64>::lowpass(top, Q::BUTTERWORTH, rate).unwrap(),
    /// );
    /// assert!(Svf::<f64>::lowpass(Hz::new(1e9), Q::BUTTERWORTH, rate).is_err());
    /// ```
    #[must_use]
    pub fn lowpass_clamped(cutoff: Hz, q: Q, rate: SampleRate) -> Self {
        Self::tuned_clamped(cutoff, q, rate, |_| [0.0, 0.0, 1.0])
    }

    /// As [`highpass`](Self::highpass), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    #[must_use]
    pub fn highpass_clamped(cutoff: Hz, q: Q, rate: SampleRate) -> Self {
        Self::tuned_clamped(cutoff, q, rate, |k| [1.0, -k, -1.0])
    }

    /// As [`bandpass`](Self::bandpass), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    #[must_use]
    pub fn bandpass_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::tuned_clamped(centre, q, rate, |k| [0.0, k, 0.0])
    }

    /// As [`bandpass_constant_skirt_gain`](Self::bandpass_constant_skirt_gain), clamped as
    /// [`lowpass_clamped`](Self::lowpass_clamped).
    #[must_use]
    pub fn bandpass_constant_skirt_gain_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::tuned_clamped(centre, q, rate, |_| [0.0, 1.0, 0.0])
    }

    /// As [`notch`](Self::notch), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    #[must_use]
    pub fn notch_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::tuned_clamped(centre, q, rate, |k| [1.0, -k, 0.0])
    }

    /// As [`allpass`](Self::allpass), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    #[must_use]
    pub fn allpass_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::tuned_clamped(centre, q, rate, |k| [1.0, -2.0 * k, 0.0])
    }

    /// As [`peaking`](Self::peaking) with `centre` moved into [`cutoff_range`](Self::cutoff_range),
    /// `q` into [`MIN_Q`](Self::MIN_Q) up to [`MAX_Q`](Self::MAX_Q), `gain` into
    /// [`MAX_GAIN`](crate::MAX_GAIN) either way and the damping `1 / (Q A)` into `1 / MAX_Q` up to
    /// `1 / MIN_Q` (a deep boost with a high `Q` would otherwise leave `f32`), so no value is
    /// refused. A centre that is NaN reads as the lower edge of the band and a gain that is NaN as
    /// 0 dB. Where the damping needs no move it is the filter `peaking` designs, bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{MAX_GAIN, Svf};
    /// use tutti_units::{Db, Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let (centre, q) = (Hz::new(1_000.0), Q::new(2.0).unwrap());
    /// let boost = Svf::<f64>::peaking_clamped(centre, q, Db::new(1e9), rate);
    /// // A gain past MAX_GAIN, which `peaking` refuses, reads as MAX_GAIN.
    /// assert!(Svf::<f64>::peaking(centre, q, Db::new(1e9), rate).is_err());
    /// assert_eq!(boost, Svf::<f64>::peaking_clamped(centre, q, MAX_GAIN, rate));
    /// ```
    #[must_use]
    pub fn peaking_clamped(centre: Hz, q: Q, gain: Db, rate: SampleRate) -> Self {
        let a = Self::clamped_half_gain(gain);
        let k = <f64 as Real>::min(
            <f64 as Real>::max(1.0 / (Self::clamped_q(q) * a), 1.0 / Self::MAX_Q.get()),
            1.0 / Self::MIN_Q.get(),
        );
        Self::new(Solved {
            g: Self::clamped_gain(centre, rate),
            k,
            mix: [1.0, k * (a * a - 1.0), 0.0],
        })
    }

    /// As [`low_shelf`](Self::low_shelf), clamped as [`peaking_clamped`](Self::peaking_clamped)
    /// (the damping `1 / Q` is in its range once `q` is). Inside the ranges it is the filter
    /// `low_shelf` designs, bit for bit.
    #[must_use]
    pub fn low_shelf_clamped(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Self {
        let a = Self::clamped_half_gain(gain);
        let k = Self::clamped_damping(q);
        Self::new(Solved {
            g: Self::clamped_gain(cutoff, rate) / <f64 as Real>::sqrt(a),
            k,
            mix: [1.0, k * (a - 1.0), a * a - 1.0],
        })
    }

    /// As [`high_shelf`](Self::high_shelf), clamped as [`low_shelf_clamped`](Self::low_shelf_clamped).
    #[must_use]
    pub fn high_shelf_clamped(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Self {
        let a = Self::clamped_half_gain(gain);
        let k = Self::clamped_damping(q);
        Self::new(Solved {
            g: Self::clamped_gain(cutoff, rate) * <f64 as Real>::sqrt(a),
            k,
            mix: [a * a, k * (1.0 - a) * a, 1.0 - a * a],
        })
    }

    /// The lowpass `1 / (s^2 + k s + 1)`, `k = 1 / Q`: the low-pass state. Its gain is 1 at DC,
    /// 0 at Nyquist and `Q` at the cutoff.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency.
    pub fn lowpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(cutoff, q, rate, |_| [0.0, 0.0, 1.0])
    }

    /// The highpass `s^2 / (s^2 + k s + 1)`: the input less the band-pass and low-pass states. Its
    /// gain is 0 at DC, 1 at Nyquist and `Q` at the cutoff.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn highpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(cutoff, q, rate, |k| [1.0, -k, -1.0])
    }

    /// The bandpass of constant 0 dB peak gain `k s / (s^2 + k s + 1)`: gain 1 at the centre.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn bandpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |k| [0.0, k, 0.0])
    }

    /// The bandpass of constant skirt gain `s / (s^2 + k s + 1)`, the band-pass state itself: its
    /// gain at the centre is `Q`.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn bandpass_constant_skirt_gain(
        centre: Hz,
        q: Q,
        rate: SampleRate,
    ) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |_| [0.0, 1.0, 0.0])
    }

    /// The notch `(s^2 + 1) / (s^2 + k s + 1)`: the input less the band-pass state.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn notch(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |k| [1.0, -k, 0.0])
    }

    /// The allpass `(s^2 - k s + 1) / (s^2 + k s + 1)`: the input less twice the band-pass state.
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn allpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |k| [1.0, -2.0 * k, 0.0])
    }

    /// The peaking equalizer of `gain` at `centre` (after the Audio EQ Cookbook): with `A = 10^(gain
    /// / 40)`, the damping is `1 / (A Q)` and the band-pass state is added to the input with
    /// weight `k (A^2 - 1)`.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass), and [`DesignError::Gain`] for a
    /// gain that is not finite or is beyond [`MAX_GAIN`](crate::MAX_GAIN) either way.
    pub fn peaking(centre: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(centre, rate)?;
        let a = half_gain(gain)?;
        let k = 1.0 / (q.get() * a);
        Ok(Self::new(Solved {
            g,
            k,
            mix: [1.0, k * (a * a - 1.0), 0.0],
        }))
    }

    /// The low shelf of `gain` below `cutoff` (after the Audio EQ Cookbook): the prototype
    /// is tuned `sqrt(A)` below the cutoff, so that the gain at the cutoff is half the decibels.
    ///
    /// # Errors
    ///
    /// The errors of [`peaking`](Self::peaking).
    pub fn low_shelf(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        let k = 1.0 / q.get();
        Ok(Self::new(Solved {
            g: g / <f64 as Real>::sqrt(a),
            k,
            mix: [1.0, k * (a - 1.0), a * a - 1.0],
        }))
    }

    /// The high shelf of `gain` above `cutoff`: tuned `sqrt(A)` above it.
    ///
    /// # Errors
    ///
    /// The errors of [`peaking`](Self::peaking).
    pub fn high_shelf(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        let k = 1.0 / q.get();
        Ok(Self::new(Solved {
            g: g * <f64 as Real>::sqrt(a),
            k,
            mix: [a * a, k * (1.0 - a) * a, 1.0 - a * a],
        }))
    }

    /// The two poles, from the prototype's roots of `s^2 + k s + 1` through `z = (1 + g s) / (1 -
    /// g s)`, in `f64`.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 2] {
        poles(self.g.into(), self.k.into())
    }

    /// The larger pole modulus: the slowest decay per frame. The section is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let [p, q] = self.poles();
        <f64 as Real>::max(modulus(p), modulus(q))
    }

    /// `H(e^jw)` at `frequency`, read from the trapezoidal form: with `t = tan(w / 2) / g` the
    /// frequency in units of the prototype's corner, `H = m0 + (m2 + j m1 t) / (1 - t^2 + j k t)`.
    /// Well conditioned at a low cutoff, where the direct form's coefficients are not.
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let [g, k, m0, m1, m2]: [f64; 5] = [
            self.g.into(),
            self.k.into(),
            self.m0.into(),
            self.m1.into(),
            self.m2.into(),
        ];
        let w = frequency.to_radians_per_frame(rate).get();
        let t = <f64 as Real>::tan(w / 2.0) / g;
        let denominator = Complex64::new(1.0 - t * t, k * t);
        m0 + Complex64::new(m2, m1 * t) / denominator
    }
}

impl<F: Real> From<Svf<F>> for SvfCoefficients<F> {
    /// The recurrence's set of a design: `d`, `a2` and `a3` solved in `f64` from `g` and `k` and
    /// narrowed once.
    fn from(svf: Svf<F>) -> Self {
        let (g, k): (f64, f64) = (svf.g.into(), svf.k.into());
        let h = g * (g + k);
        let a1 = 1.0 / (1.0 + h);
        let a2 = g * a1;
        Self {
            d: F::from_design(h * a1),
            a2: F::from_design(a2),
            a3: F::from_design(g * a2),
            m0: svf.m0,
            m1: svf.m1,
            m2: svf.m2,
        }
    }
}

impl<F: Real> From<Svf<F>> for SecondOrder<F> {
    /// The same transfer function as direct-form coefficients, what a transposed direct form II
    /// realizes.
    ///
    /// Under `s = (z - 1) / (g (z + 1))` the denominator `s^2 + k s + 1`, times `g^2 (z + 1)^2`,
    /// is `d0 z^2 + d1 z + d2` with `d0 = 1 + g (g + k)`, `d1 = 2 g^2 - 2` and `d2 = 1 - g k +
    /// g^2`. The numerator `m0 + (m1 s + m2) / (s^2 + k s + 1)` is `m0` times that polynomial,
    /// with `m1 g (z^2 - 1)` and `m2 g^2 (z + 1)^2` added. Both are divided by `d0`. For a pole
    /// near `z = 1` the coefficients cannot hold what the integrators do.
    fn from(svf: Svf<F>) -> Self {
        let [g, k, m0, m1, m2]: [f64; 5] = [
            svf.g.into(),
            svf.k.into(),
            svf.m0.into(),
            svf.m1.into(),
            svf.m2.into(),
        ];
        let d0 = 1.0 + g * (g + k);
        let d1 = 2.0 * g * g - 2.0;
        let d2 = 1.0 - g * k + g * g;
        Self {
            b0: F::from_design((m0 * d0 + m1 * g + m2 * g * g) / d0),
            b1: F::from_design((m0 * d1 + 2.0 * m2 * g * g) / d0),
            b2: F::from_design((m0 * d2 - m1 * g + m2 * g * g) / d0),
            a1: F::from_design(d1 / d0),
            a2: F::from_design(d2 / d0),
        }
    }
}

impl<F: Real> SvfCoefficients<F> {
    /// The set that passes its input unchanged.
    pub const IDENTITY: Self = Self {
        d: F::ZERO,
        a2: F::ZERO,
        a3: F::ZERO,
        m0: F::ONE,
        m1: F::ZERO,
        m2: F::ZERO,
    };

    /// Runs one frame: Simper's trapezoidal integrator step over the state `[ic1eq, ic2eq]`
    /// (Zavalishin, section 4.4), then the mix.
    ///
    /// Each tap is its state plus a sum of small terms, and the sum is formed first: `v1 = ic1 +
    /// (a2 v3 - d ic1)` is Simper's `a1 ic1 + a2 v3` with `a1 = 1 - d`, and `v2 = ic2 + (a2 ic1 +
    /// a3 v3)`. At a low cutoff `d`, `a2` and `a3` are within `g (g + k)`, `g` and `g^2` of zero,
    /// so a term added to the state one at a time is lost whenever it is under half the state's
    /// ulp, while the sum of the terms keeps its relative precision and rounds into the state
    /// once.
    ///
    /// # The end of a ring
    ///
    /// A state is its previous value plus a step, and under flush-to-zero (the renderer runs in
    /// `flush_denormals::with_no_denormals`) a step under the smallest normal float is 0: the term
    /// `d ic1` of a state under `MIN_POSITIVE / d` is a subnormal and vanishes, and the state stops
    /// shrinking while it is still normal. Without it the ring ends in a fixed value or a slow
    /// rotation of the two states between 1e-38 and 1e-29 in `f32` (and `MIN_POSITIVE / d` in
    /// general), where no decay is left to carry it down to 0. A frame that leaves both states
    /// under [`negligible()`] sets them to 0, so a ring ends at exactly 0 and the
    /// state is at its fixed point for silence. The output of the frame is that of the states it started
    /// from, and any signal whose states do not both fall under the level has the bits it would
    /// have without this.
    #[inline]
    pub fn tick(&self, state: &mut SvfState<F>, x: F) -> F {
        let SvfState { ic1eq, ic2eq } = *state;
        let v3 = x - ic2eq;
        let v1 = ic1eq + (self.a2 * v3 - self.d * ic1eq);
        let v2 = ic2eq + (self.a2 * ic1eq + self.a3 * v3);
        let (ic1eq, ic2eq) = (v1 + v1 - ic1eq, v2 + v2 - ic2eq);
        // Both integrators under the level: the ring has ended, and the state is 0 (see above).
        let level = negligible::<F>();
        let ended = ic1eq.abs() < level && ic2eq.abs() < level;
        *state = if ended {
            SvfState::default()
        } else {
            SvfState { ic1eq, ic2eq }
        };
        self.m0 * x + self.m1 * v1 + self.m2 * v2
    }

    /// The prewarped gain and the damping of the set, recovered in `f64`: `g = a2 / (1 - d)` and
    /// `k = d / ((1 - d) g) - g`.
    #[cfg(test)]
    fn prototype(&self) -> (f64, f64) {
        let (d, a2): (f64, f64) = (self.d.into(), self.a2.into());
        let g = a2 / (1.0 - d);
        (g, d / ((1.0 - d) * g) - g)
    }

    /// The bound of the impulse response of the recurrence the coefficients run, in `f64` from
    /// their stored values: see [`Decay`].
    ///
    /// The frame's step is the matrix `A = [[1 - 2 d, -2 a2], [2 a2, 1 - 2 a3]]` on the two
    /// integrators with the input `B = [2 a2, 2 a3]`, and the output is `C s + D x` with `C = [m1 (1 - d) + m2
    /// a2, m2 (1 - a3) - m1 a2]` and `D = m0 + m1 a2 + m2 a3`. The poles are the eigenvalues of `A`,
    /// `1 - d - a3 +- sqrt((a3 - d)^2 - 4 a2^2)`, and the response is `h[0] = D`, `h[n] = C A^(n-1)
    /// B`, which gives the numerator `beta1 = C B`, `beta2 = C (A - tr A) B`. A set that mixes in neither
    /// integrator has `C = 0` and no tail.
    #[must_use]
    pub fn decay(&self) -> Decay {
        let [d, a2, a3, m0, m1, m2]: [f64; 6] = [
            self.d.into(),
            self.a2.into(),
            self.a3.into(),
            self.m0.into(),
            self.m1.into(),
            self.m2.into(),
        ];
        let c = [m1 * (1.0 - d) + m2 * a2, m2 * (1.0 - a3) - m1 * a2];
        let b = [2.0 * a2, 2.0 * a3];
        // `A - tr(A) I` applied to `B`.
        let shifted = [
            (-1.0 + 2.0 * a3) * b[0] - 2.0 * a2 * b[1],
            2.0 * a2 * b[0] + (-1.0 + 2.0 * d) * b[1],
        ];
        let beta1 = c[0] * b[0] + c[1] * b[1];
        let beta2 = c[0] * shifted[0] + c[1] * shifted[1];
        let re = 1.0 - d - a3;
        let q = (a3 - d) * (a3 - d) - 4.0 * a2 * a2;
        let poles = if q < 0.0 {
            let im = <f64 as Real>::sqrt(-q);
            [Complex64::new(re, im), Complex64::new(re, -im)]
        } else {
            let root = <f64 as Real>::sqrt(q);
            [
                Complex64::new(re + root, 0.0),
                Complex64::new(re - root, 0.0),
            ]
        };
        Decay::biquad(m0 + m1 * a2 + m2 * a3, [beta1, beta2], poles)
    }
}

impl<F: Real> Lerp for SvfCoefficients<F> {
    /// Each coefficient blended linearly. `d`, `a2` and `a3` of a stable set are positive, and a
    /// blend of positive values is positive: every blend of two stable sets is stable as a frozen
    /// filter. A set that moves every few frames is bounded in the cases measured (a `Filter`
    /// retargeted every 2, 4 and 8 frames between far-apart designs at `Q` up to 100, output
    /// under 4 on noise in `-1..1`), which is a test and not a proof.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            d: lerp_step(self.d, to.d, k, n),
            a2: lerp_step(self.a2, to.a2, k, n),
            a3: lerp_step(self.a3, to.a3, k, n),
            m0: lerp_step(self.m0, to.m0, k, n),
            m1: lerp_step(self.m1, to.m1, k, n),
            m2: lerp_step(self.m2, to.m2, k, n),
        }
    }

    /// The sum of the changes of the coefficients.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.d, to.d)
            + step_distance(self.a2, to.a2)
            + step_distance(self.a3, to.a3)
            + step_distance(self.m0, to.m0)
            + step_distance(self.m1, to.m1)
            + step_distance(self.m2, to.m2)
    }
}

impl<F: Real> Section for SvfCoefficients<F> {
    type Sample = F;
    type State = SvfState<F>;
    const IDENTITY: Self = Self::IDENTITY;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        SvfCoefficients::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.ic1eq.is_finite() && state.ic2eq.is_finite()
    }

    fn tail(&self, floor: Db) -> Tail {
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.decay().radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.decay().weight(s)
    }

    fn head(&self) -> f64 {
        self.decay().head()
    }
}

#[cfg(test)]
mod tests;
