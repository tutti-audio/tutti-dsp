use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Tail, Unit};

use crate::Decay;
use crate::design::{DesignError, half_gain, prewarp};
use crate::negligible;
use crate::{SecondOrder, Section};

mod controls;

pub(crate) use controls::Tone;
pub use controls::{SvfControls, SvfShape};

/// A filter design for a cutoff that moves, with the responses of [`SecondOrder`].
///
/// This is the *state-variable filter* (SVF). Compared with [`SecondOrder`], it stays accurate at a
/// very low cutoff, and it stayed bounded under fast changes of the cutoff in the cases tested. It
/// is the one to sweep.
///
/// `Svf` is the design. To run it over audio, convert it to [`SvfCoefficients`] and give those to a
/// [`Filter`](crate::Filter). To drive its cutoff from a signal, use
/// [`ModulatedSvf`](crate::ModulatedSvf).
///
/// # Examples
///
/// Sweeping a low-pass from dark to bright:
///
/// ```
/// use tutti_buffers::{ChannelCount, PlanesMut};
/// use tutti_dsp_section::{Filter, Svf, SvfCoefficients};
/// use tutti_units::{Hz, Q, SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let dark = Svf::<f32>::lowpass(Hz::new(80.0), Q::BUTTERWORTH, rate)?;
/// let bright = Svf::<f32>::lowpass(Hz::new(8_000.0), Q::BUTTERWORTH, rate)?;
/// // The sweep takes a tenth of a second.
/// let mut filter = Filter::new(ChannelCount::MONO, dark.into(), Samples::new(4_800));
/// filter.retarget(SvfCoefficients::from(bright));
///
/// let mut audio = vec![1.0f32; 9_600];
/// filter.process_in_place(&mut PlanesMut::mono(&mut audio))?;
/// // A constant passes a low-pass, whatever its cutoff.
/// assert!((audio[9_599] - 1.0).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Serde
///
/// With the `serde` feature a design saves as its [`SvfParts`]. Loading goes through
/// [`from_parts`](Self::from_parts), so values it refuses are refused.
///
/// # Algorithm
///
/// The form of Andrew Simper, after Vadim Zavalishin, *The Art of VA Filter Design*, chapter 4
/// (with the integrator of section 3.6, the zero-delay feedback of section 3.9 and the further
/// filter types of section 4.7).
///
/// Each response is the bilinear transform of `1 / (s^2 + k s + 1)`, adjusted so the cutoff lands
/// exactly. It therefore has the transfer function of the [`SecondOrder`] of the same name, and
/// `SecondOrder::from` converts one into the other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Svf<F> {
    g: F,
    k: F,
    m0: F,
    m1: F,
    m2: F,
}

/// The cutoff of an [`Svf`] as the filter uses it: `tan(pi * cutoff / rate)`.
///
/// You need this to move a cutoff at every sample with [`Svf::with_integrator_gain`]. The value is
/// finite and above 0, so the filter stays stable.
///
/// A table or an approximation of the `tan` can produce these ahead of time.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::IntegratorGain;
/// use tutti_units::{Hz, SampleRate};
///
/// // A quarter of the sample rate: `tan(pi / 4) = 1`.
/// let g = IntegratorGain::from_cutoff(Hz::new(12_000.0), SampleRate::HZ_48000)?;
/// assert!((g.get() - 1.0).abs() < 1e-15);
/// assert!(IntegratorGain::new(0.0).is_none());
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = f64::MIN_POSITIVE, max = f64::MAX))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct IntegratorGain(f64);

impl IntegratorGain {
    /// Returns the gain for a filter tuned at `cutoff`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `cutoff` is above 0 Hz and below *Nyquist*, half the
    /// sample rate.
    ///
    /// See [`IntegratorGain`] for an example.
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

/// What an [`SvfCoefficients`] filter remembers for one channel.
///
/// The default is silence.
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
    /// Returns the two stored values, `[ic1eq, ic2eq]`, of the band-pass and the low-pass
    /// integrator.
    ///
    /// The names are those of Andrew Simper's derivation.
    #[must_use]
    pub fn get(&self) -> [F; 2] {
        [self.ic1eq, self.ic2eq]
    }
}

/// The numbers an [`Svf`] runs on. This is what you filter audio with.
///
/// Make it with `SvfCoefficients::from(design)`. Then give it to a [`Filter`](crate::Filter), or
/// call [`tick`](Self::tick) yourself.
///
/// The fields are public, so a set can be built by hand. A set from [`Svf`] is stable, and one that
/// keeps its `d`, `a2` and `a3` positive stays stable.
///
/// # Examples
///
/// One filter per voice:
///
/// ```
/// use tutti_dsp_section::{Svf, SvfCoefficients, SvfState};
/// use tutti_units::{Hz, Q, SampleRate};
///
/// let design = Svf::<f64>::lowpass(Hz::new(500.0), Q::BUTTERWORTH, SampleRate::HZ_48000)?;
/// let coefficients = SvfCoefficients::from(design);
/// let mut voices = [SvfState::default(); 8];
/// let y = coefficients.tick(&mut voices[0], 1.0);
/// // The other voices are untouched.
/// assert!(y > 0.0 && voices[1] == SvfState::default());
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # While a filter retargets
///
/// A blend of two stable sets is stable while it holds still. Moving every few samples, it stayed
/// bounded in the cases measured: a [`Filter`](crate::Filter) retargeted every 2, 4 and 8 samples
/// between far-apart designs, at `Q` up to 100, stayed under 4 on noise in `-1..1`. That is a test
/// and not a proof.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvfCoefficients<F> {
    /// `1 - a1`, where `a1 = 1 / (1 + g (g + k))`. Stored this way it stays accurate at a low
    /// cutoff.
    pub d: F,
    /// `g a1`.
    pub a2: F,
    /// `g^2 a1`.
    pub a3: F,
    /// The weight of the input in the output.
    pub m0: F,
    /// The weight of the band-pass signal in the output.
    pub m1: F,
    /// The weight of the low-pass signal in the output.
    pub m2: F,
}

/// The raw parameters of an [`Svf`], for [`Svf::from_parts`].
///
/// They are `f64`, the precision a design is solved in.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvfParts {
    /// The integrator gain `tan(pi * cutoff / rate)`, as [`prewarp`] returns it.
    pub g: f64,
    /// The damping, `1 / Q`.
    pub k: f64,
    /// The weight of the input in the output.
    pub m0: f64,
    /// The weight of the band-pass signal in the output.
    pub m1: f64,
    /// The weight of the low-pass signal in the output.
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
    /// The lowest cutoff of the clamped designs: [`MIN_CUTOFF`](crate::MIN_CUTOFF), 1 Hz.
    pub const MIN_CUTOFF: Hz = crate::MIN_CUTOFF;

    /// The highest cutoff of the clamped designs, as a fraction of the sample rate: 0.499.
    pub const MAX_CUTOFF_OF_RATE: f64 = crate::MAX_CUTOFF_OF_RATE;

    /// The lowest `Q` of the clamped designs: 0.01.
    pub const MIN_Q: Q = crate::MIN_Q;

    /// The highest `Q` of the clamped designs: 1000.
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

    /// Creates a design from raw parameters, for a response no named constructor gives.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Integrator`] if `g` or `k` is not finite and above 0, and
    /// [`DesignError::Mix`] if a weight is not finite.
    ///
    /// # Algorithm
    ///
    /// The transfer function is `m0 + (m1 s + m2) / (s^2 + k s + 1)` under
    /// `s = (z - 1) / (g (z + 1))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{DesignError, Svf, SvfParts, prewarp};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let g = prewarp(Hz::new(1_000.0), rate)?;
    /// // Weights (0, 0, 1) make a low-pass: 1 at 0 Hz.
    /// let parts = SvfParts { g, k: core::f64::consts::SQRT_2, m0: 0.0, m1: 0.0, m2: 1.0 };
    /// let svf = Svf::<f64>::from_parts(parts)?;
    /// assert!((svf.response(Hz::new(0.0), rate).re - 1.0).abs() < 1e-9);
    /// // With no damping the filter would never stop.
    /// let undamped = SvfParts { k: 0.0, ..parts };
    /// assert!(matches!(Svf::<f64>::from_parts(undamped), Err(DesignError::Integrator { .. })));
    /// # Ok::<(), DesignError>(())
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

    /// Returns the same filter with a new cutoff, without designing it again.
    ///
    /// This is the way to move the cutoff of a low-pass, high-pass, band-pass, notch or all-pass at
    /// every sample. On a shelf or a peaking filter `g` also carries the gain's tuning, so it is
    /// not simply the cutoff.
    ///
    /// Each sample then costs one [`IntegratorGain`], this call, a conversion to
    /// [`SvfCoefficients`] and one [`tick`](SvfCoefficients::tick). No [`Filter`](crate::Filter) or
    /// ramp takes part.
    ///
    /// At a constant `g` the output is that of the designed filter.
    ///
    /// # Examples
    ///
    /// A cutoff that jumps at every sample:
    ///
    /// ```
    /// use tutti_dsp_section::{IntegratorGain, Svf, SvfCoefficients, SvfState};
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let lowpass = Svf::<f32>::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate)?;
    /// let mut state = SvfState::default();
    /// for n in 0..64 {
    ///     let cutoff = if n % 2 == 0 { 200.0 } else { 8_000.0 };
    ///     let g = IntegratorGain::from_cutoff(Hz::new(cutoff), rate)?;
    ///     let y = SvfCoefficients::from(lowpass.with_integrator_gain(g)).tick(&mut state, 1.0);
    ///     assert!(y.is_finite());
    /// }
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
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

    /// Returns the cutoffs the clamped designs use at `rate`.
    ///
    /// It is [`cutoff_range`](crate::cutoff_range).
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

    /// The clamped design of `shape` at `cutoff` and `q`.
    fn clamped(shape: SvfShape, cutoff: Hz, q: Q, rate: SampleRate) -> Self {
        SvfControls { shape, cutoff, q }.design(rate)
    }

    /// As [`lowpass`](Self::lowpass), but never fails: out-of-range values are moved into range.
    ///
    /// Use it for values from a knob or an envelope. The cutoff goes into
    /// [`cutoff_range`](Self::cutoff_range) (NaN reads as its lower edge), and `q` into
    /// [`MIN_Q`](Self::MIN_Q) up to [`MAX_Q`](Self::MAX_Q).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::Svf;
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let top = *Svf::<f64>::cutoff_range(rate).end();
    /// assert_eq!(
    ///     Svf::<f64>::lowpass_clamped(Hz::new(1e9), Q::BUTTERWORTH, rate),
    ///     Svf::<f64>::lowpass(top, Q::BUTTERWORTH, rate)?,
    /// );
    /// assert!(Svf::<f64>::lowpass(Hz::new(1e9), Q::BUTTERWORTH, rate).is_err());
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    #[must_use]
    pub fn lowpass_clamped(cutoff: Hz, q: Q, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::LowPass, cutoff, q, rate)
    }

    /// As [`highpass`](Self::highpass), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    ///
    /// See [`lowpass_clamped`](Self::lowpass_clamped) for an example.
    #[must_use]
    pub fn highpass_clamped(cutoff: Hz, q: Q, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::HighPass, cutoff, q, rate)
    }

    /// As [`bandpass`](Self::bandpass), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    ///
    /// See [`lowpass_clamped`](Self::lowpass_clamped) for an example.
    #[must_use]
    pub fn bandpass_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::BandPass, centre, q, rate)
    }

    /// As [`bandpass_constant_skirt_gain`](Self::bandpass_constant_skirt_gain), clamped as
    /// [`lowpass_clamped`](Self::lowpass_clamped).
    ///
    /// See [`lowpass_clamped`](Self::lowpass_clamped) for an example.
    #[must_use]
    pub fn bandpass_constant_skirt_gain_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::BandPassConstantSkirtGain, centre, q, rate)
    }

    /// As [`notch`](Self::notch), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    ///
    /// See [`lowpass_clamped`](Self::lowpass_clamped) for an example.
    #[must_use]
    pub fn notch_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::Notch, centre, q, rate)
    }

    /// As [`allpass`](Self::allpass), clamped as [`lowpass_clamped`](Self::lowpass_clamped).
    ///
    /// See [`lowpass_clamped`](Self::lowpass_clamped) for an example.
    #[must_use]
    pub fn allpass_clamped(centre: Hz, q: Q, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::AllPass, centre, q, rate)
    }

    /// As [`peaking`](Self::peaking), but never fails: out-of-range values are moved into range.
    ///
    /// The centre and `q` move as in [`lowpass_clamped`](Self::lowpass_clamped). `gain` moves into
    /// [`MAX_GAIN`](crate::MAX_GAIN) either way, and NaN reads as 0 dB.
    ///
    /// The damping `1 / (Q A)`, with `A = 10^(gain / 40)`, is also kept within `1 / MAX_Q` up to
    /// `1 / MIN_Q`, so a deep boost at a high `Q` stays usable in `f32`. Where it needs no move,
    /// the result is that of `peaking`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{MAX_GAIN, Svf};
    /// use tutti_units::{Db, Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let (centre, q) = (Hz::new(1_000.0), Q::new(2.0).unwrap());
    /// assert!(Svf::<f64>::peaking(centre, q, Db::new(1e9), rate).is_err());
    /// assert_eq!(
    ///     Svf::<f64>::peaking_clamped(centre, q, Db::new(1e9), rate),
    ///     Svf::<f64>::peaking_clamped(centre, q, MAX_GAIN, rate),
    /// );
    /// ```
    #[must_use]
    pub fn peaking_clamped(centre: Hz, q: Q, gain: Db, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::Peaking { gain }, centre, q, rate)
    }

    /// As [`low_shelf`](Self::low_shelf), clamped as [`peaking_clamped`](Self::peaking_clamped).
    ///
    /// See [`peaking_clamped`](Self::peaking_clamped) for an example.
    #[must_use]
    pub fn low_shelf_clamped(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::LowShelf { gain }, cutoff, q, rate)
    }

    /// As [`high_shelf`](Self::high_shelf), clamped as [`peaking_clamped`](Self::peaking_clamped).
    ///
    /// See [`peaking_clamped`](Self::peaking_clamped) for an example.
    #[must_use]
    pub fn high_shelf_clamped(cutoff: Hz, q: Q, gain: Db, rate: SampleRate) -> Self {
        Self::clamped(SvfShape::HighShelf { gain }, cutoff, q, rate)
    }

    /// Creates a low-pass. The gain is 1 at 0 Hz, `Q` at the cutoff and 0 at Nyquist.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `cutoff` is above 0 Hz and below *Nyquist*, half the
    /// sample rate.
    ///
    /// See [`Svf`] for an example, and [`SecondOrder::lowpass`] for the gains.
    pub fn lowpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(cutoff, q, rate, |_| [0.0, 0.0, 1.0])
    }

    /// Creates a high-pass. The gain is 0 at 0 Hz, `Q` at the cutoff and 1 at Nyquist.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`SecondOrder::highpass`] for an example of the response.
    pub fn highpass(cutoff: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(cutoff, q, rate, |k| [1.0, -k, -1.0])
    }

    /// Creates a band-pass with a gain of 1 at `centre`.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`SecondOrder::bandpass`] for an example of the response.
    pub fn bandpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |k| [0.0, k, 0.0])
    }

    /// Creates a band-pass with a gain of `Q` at `centre`.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`SecondOrder::bandpass`] for an example of the response.
    pub fn bandpass_constant_skirt_gain(
        centre: Hz,
        q: Q,
        rate: SampleRate,
    ) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |_| [0.0, 1.0, 0.0])
    }

    /// Creates a notch, which removes a narrow band around `centre`.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`SecondOrder::notch`] for an example of the response.
    pub fn notch(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |k| [1.0, -k, 0.0])
    }

    /// Creates an all-pass: only the phase changes, half a cycle behind at `centre`.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`SecondOrder::allpass`] for an example of the response.
    pub fn allpass(centre: Hz, q: Q, rate: SampleRate) -> Result<Self, DesignError> {
        Self::tuned(centre, q, rate, |k| [1.0, -2.0 * k, 0.0])
    }

    /// Creates an EQ bell that boosts or cuts a band around `centre` by `gain`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass), and [`DesignError::Gain`]
    /// if `gain` is not finite or is beyond [`MAX_GAIN`](crate::MAX_GAIN) either way.
    ///
    /// See [`SecondOrder::peaking`] for an example of the response.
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

    /// Creates a bass control: it boosts or cuts everything below `cutoff` by `gain`.
    ///
    /// The gain at the cutoff is half of `gain` in decibels.
    ///
    /// # Errors
    ///
    /// As for [`peaking`](Self::peaking).
    ///
    /// See [`SecondOrder::low_shelf`] for an example of the response.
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

    /// Creates a treble control: it boosts or cuts everything above `cutoff` by `gain`.
    ///
    /// The gain at the cutoff is half of `gain` in decibels.
    ///
    /// # Errors
    ///
    /// As for [`peaking`](Self::peaking).
    ///
    /// See [`SecondOrder::low_shelf`] for an example of both shelves.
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

    /// Returns the two poles.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 2] {
        poles(self.g.into(), self.k.into())
    }

    /// Returns the larger pole magnitude. The filter is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let [p, q] = self.poles();
        <f64 as Real>::max(modulus(p), modulus(q))
    }

    /// Returns the gain and phase at `frequency`, as the complex number `H(e^jw)`.
    ///
    /// It stays accurate at a low cutoff.
    ///
    /// See [`from_parts`](Self::from_parts) for an example.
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

/// The numbers to run a design with.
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

// Under `s = (z - 1) / (g (z + 1))` the denominator `s^2 + k s + 1`, times `g^2 (z + 1)^2`, is
// `d0 z^2 + d1 z + d2` with `d0 = 1 + g (g + k)`, `d1 = 2 g^2 - 2`, `d2 = 1 - g k + g^2`. The
// numerator is `m0` times that polynomial with `m1 g (z^2 - 1)` and `m2 g^2 (z + 1)^2` added.
/// The same transfer function in [`SecondOrder`]'s form, which loses accuracy at a low cutoff.
impl<F: Real> From<Svf<F>> for SecondOrder {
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
            b0: (m0 * d0 + m1 * g + m2 * g * g) / d0,
            b1: (m0 * d1 + 2.0 * m2 * g * g) / d0,
            b2: (m0 * d2 - m1 * g + m2 * g * g) / d0,
            a1: d1 / d0,
            a2: d2 / d0,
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

    // Simper's trapezoidal integrator step (Zavalishin, section 4.4), then the mix. Each tap is its
    // state plus a sum of small terms, and the sum is formed first: `v1 = ic1 + (a2 v3 - d ic1)` is
    // `a1 ic1 + a2 v3` with `a1 = 1 - d`, and `v2 = ic2 + (a2 ic1 + a3 v3)`. At a low cutoff `d`, `a2`
    // and `a3` are near zero, so a term added to the state on its own is lost when under half its ulp,
    // while the sum keeps its relative precision and rounds into the state once.
    // Under flush-to-zero `d ic1` of a state under `MIN_POSITIVE / d` vanishes, and the ring would end
    // in a fixed value or slow rotation (1e-38 to 1e-29 in `f32`); the snap ends it at 0.
    /// Filters one sample: returns the output and updates `state`.
    ///
    /// Once both stored values are under [`negligible()`], they are set to zero. So with
    /// flush-to-zero on, a fading filter ends at exactly zero.
    ///
    /// See [`SvfCoefficients`] for an example.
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

    /// The two poles, from `d`, `a2` and `a3` in `f64`.
    fn pole_pair(&self) -> [Complex64; 2] {
        let [d, a2, a3]: [f64; 3] = [self.d.into(), self.a2.into(), self.a3.into()];
        let re = 1.0 - d - a3;
        let q = (a3 - d) * (a3 - d) - 4.0 * a2 * a2;
        if q < 0.0 {
            let im = <f64 as Real>::sqrt(-q);
            [Complex64::new(re, im), Complex64::new(re, -im)]
        } else {
            let root = <f64 as Real>::sqrt(q);
            [
                Complex64::new(re + root, 0.0),
                Complex64::new(re - root, 0.0),
            ]
        }
    }

    /// Returns a bound on how the response to a click dies away: see [`Decay`].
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
        let poles = self.pole_pair();
        Decay::biquad(m0 + m1 * a2 + m2 * a3, [beta1, beta2], poles)
    }
}

/// Blends each coefficient. See
/// [while a filter retargets](SvfCoefficients#while-a-filter-retargets).
impl<F: Real> Lerp for SvfCoefficients<F> {
    /// Blends each coefficient.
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

impl<F: Real> SvfCoefficients<F> {
    /// The bound of what the section gives from `state` with no input.
    fn zero_input(&self, state: &SvfState<F>) -> Decay {
        let mut state = *state;
        let y = [(); 2].map(|()| self.tick(&mut state, F::ZERO).into());
        Decay::zero_input(&self.pole_pair(), &y)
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

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        self.zero_input(state).peak_tail(level)
    }
}

#[cfg(test)]
mod tests;
