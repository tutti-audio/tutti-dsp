//! [`NoiseShaping`]: an error-feedback filter that gives the quantization error the spectrum of a
//! chosen noise transfer function.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thiserror::Error;
use tutti_units::{Amplitude, Hz, Real, SampleRate, Unit};

/// Below this frequency the weighting stays at its value at this frequency, in Hz.
const WEIGHTING_FLOOR: f64 = 100.0;
/// Above this frequency the weighting stays at its value at this frequency, in Hz.
const WEIGHTING_CEILING: f64 = 12_000.0;
/// The frame length of the cepstral design, a power of two far longer than the weighting's
/// features need.
const DESIGN_SIZE: usize = 4096;

/// The order `L` of a [`NoiseShaping::sigma_delta`] preset: `1..=4`.
///
/// `new` refuses an order outside the range and never clamps.
///
/// ```
/// use tutti_dsp_quantization::SigmaDeltaOrder;
///
/// assert_eq!(SigmaDeltaOrder::new(2).unwrap().get(), 2);
/// assert!(SigmaDeltaOrder::new(0).is_none() && SigmaDeltaOrder::new(5).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 4))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SigmaDeltaOrder(u8);

/// The taps `c_1..=c_L` of `(1 - z^-1)^L` for `L = 1..=4`, row `L - 1`, padded with zeros: the
/// binomial coefficients `(-1)^k C(L, k)`.
const SIGMA_DELTA_TAPS: [[f64; 4]; 4] = [
    [-1.0, 0.0, 0.0, 0.0],
    [-2.0, 1.0, 0.0, 0.0],
    [-3.0, 3.0, -1.0, 0.0],
    [-4.0, 6.0, -4.0, 1.0],
];

/// A noise transfer function that cannot be an error-feedback filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum NoiseShapingError {
    /// The list of taps is empty: `NTF(z) = 1` shapes nothing.
    #[error("a noise transfer function needs at least one tap")]
    NoTaps,
    /// A tap is NaN or an infinity.
    #[error("tap {index} of the noise transfer function is not finite")]
    NotFinite {
        /// The index `k - 1` of the tap `c_k`.
        index: usize,
    },
    /// The corner frequency of [`NoiseShaping::highpass`] is not above 0 Hz and below half the
    /// sample rate (or is NaN).
    #[error("the corner frequency must be above 0 Hz and below half the sample rate")]
    Corner,
}

/// The magnitude `|NTF|` the psychoacoustic design follows, as the natural log of an amplitude, at
/// `hz`: the approximation of the absolute threshold of hearing after Terhardt (1979),
/// `T(f) = 3.64 f^-0.8 - 6.5 e^(-0.6 (f - 3.3)^2) + 10^-3 f^4` dB with `f` in kHz. The noise is
/// allowed where the ear's threshold is high.
fn weighting_ln(hz: f64) -> f64 {
    let khz = hz.clamp(WEIGHTING_FLOOR, WEIGHTING_CEILING) / 1000.0;
    let db = 3.64 * <f64 as Real>::powf(khz, -0.8)
        - 6.5 * <f64 as Real>::exp(-0.6 * (khz - 3.3) * (khz - 3.3))
        + 1e-3 * <f64 as Real>::powf(khz, 4.0);
    // `10^(db / 20)` as a natural log: `db ln(10) / 20`.
    db * core::f64::consts::LN_10 / 20.0
}

/// The number of taps at `rate`: 32 at 44.1 kHz, and in proportion to the rate, so the filter
/// spans the same time (about 0.73 ms) and its response is the same in Hz at any rate. At most
/// `DESIGN_SIZE / 2 - 1`.
fn tap_count(rate: SampleRate) -> usize {
    let taps = <f64 as Real>::round(rate.get() * 32.0 / SampleRate::HZ_44100.get()) as usize;
    taps.clamp(1, DESIGN_SIZE / 2 - 1)
}

/// A filter that moves the quantization noise of a [`Quantizer`](crate::Quantizer) from the
/// frequencies where it is audible to those where it is not.
///
/// The filter is the noise transfer function `NTF(z) = 1 + Σ c_k z^-k`, `k = 1..=n`, described by
/// its taps `c_1..=c_n`. The [`Quantizer`](crate::Quantizer) runs it as error feedback: it
/// quantizes `x + d + Σ c_k e[n-k]` and records `e[n] = y[n] - (x[n] + Σ c_k e[n-k])`, the whole
/// error including the dither `d`. So `y - x = e * NTF`, and `e` is white at the unshaped error's
/// variance whatever the signal is.
///
/// The taps act on past errors only, so the loop cannot become unstable: the quantizer clamps every
/// error it feeds back to within two steps, so the shaped error is within
/// `(1 + feedback_gain()) · 2` steps.
///
/// # Theory
///
/// A filter whose zeros are all inside the unit circle (minimum phase) has the least noise power
/// for its shape: `∫ ln |NTF| dω = 0` over `[0, π]`, the Gerzon-Craven theorem (after Gerzon and
/// Craven, 1989). The
/// noise a monic filter removes in one band is paid for, in log terms, in another.
///
/// # Examples
///
/// The first-order filter `1 - z^-1` moves the noise to high frequencies (`|NTF|² = 4 sin²(ω/2)`):
///
/// ```
/// use tutti_dsp_quantization::NoiseShaping;
///
/// let highpass = NoiseShaping::from_taps(&[-1.0]).unwrap();
/// assert_eq!(highpass.taps(), &[-1.0]);
/// ```
///
/// # Serde
///
/// With the `serde` feature a filter saves as its `taps` and is read back through
/// [`from_taps`](Self::from_taps), so an empty list or a NaN or infinite tap is refused with that
/// error.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseShaping {
    taps: Box<[f64]>,
}

impl NoiseShaping {
    /// Builds the filter with the taps `c_1..=c_n` of `NTF(z) = 1 + Σ c_k z^-k`.
    ///
    /// The taps are not bounded and the filter is not checked to be minimum phase: a filter with a
    /// zero outside the unit circle has more noise power than its shape needs, and
    /// [`feedback_gain`](Self::feedback_gain) saturates for taps that sum past its range. The
    /// quantizer stays stable either way, because it clamps every recorded error to within two
    /// steps.
    ///
    /// # Errors
    ///
    /// [`NoiseShapingError::NoTaps`] for an empty list and [`NoiseShapingError::NotFinite`] for a
    /// NaN or an infinity.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_quantization::{NoiseShaping, NoiseShapingError};
    ///
    /// assert_eq!(NoiseShaping::from_taps(&[]), Err(NoiseShapingError::NoTaps));
    /// assert_eq!(
    ///     NoiseShaping::from_taps(&[0.5, f64::NAN]),
    ///     Err(NoiseShapingError::NotFinite { index: 1 })
    /// );
    /// ```
    ///
    /// # Real-time
    ///
    /// Allocates the taps: call it on the control side.
    pub fn from_taps(taps: &[f64]) -> Result<Self, NoiseShapingError> {
        if taps.is_empty() {
            return Err(NoiseShapingError::NoTaps);
        }
        if let Some(index) = taps.iter().position(|c| !c.is_finite()) {
            return Err(NoiseShapingError::NotFinite { index });
        }
        Ok(Self { taps: taps.into() })
    }

    /// Builds the first-order high-pass error filter `NTF(z) = 1 - a z^-1` whose zero sits at the
    /// matched-z image of the analog zero `s = -ω_c` of `s + ω_c`, `ω_c = 2π corner`: `a =
    /// e^(-2π corner / rate)`, so the same `corner` in Hz gives the same shape at every `rate`.
    ///
    /// The matched z transformation replaces each first-order factor `s + a` by `1 - e^(-a T) z^-1`
    /// (Smith, *Physical Audio Signal Processing*, "Matched Z Transformation"). The noise power at DC
    /// is `(1 - a)²`, and for frequencies far below the rate the response follows the analog
    /// `|jω + ω_c|² / ω_c²`, which is twice the DC power at `corner`. The single tap is `-a`, which is
    /// within `(-1, 0)`, so the zero is inside the unit circle and `∫ ln |NTF| dω` is zero.
    ///
    /// # Errors
    ///
    /// [`NoiseShapingError::Corner`] unless `0 < corner < rate / 2`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_quantization::NoiseShaping;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let shaping = NoiseShaping::highpass(Hz::new(1000.0), SampleRate::HZ_48000).unwrap();
    /// let a = (-2.0 * std::f64::consts::PI * 1000.0 / 48_000.0_f64).exp();
    /// assert!((shaping.taps()[0] + a).abs() < 1e-15);
    /// ```
    ///
    /// # Real-time
    ///
    /// Allocates the tap: call it on the control side.
    pub fn highpass(corner: Hz, rate: SampleRate) -> Result<Self, NoiseShapingError> {
        // `0 < corner < rate / 2` also refuses NaN, since every comparison with it is false.
        if !(corner > Hz::ZERO && corner.get() < rate.get() / 2.0) {
            return Err(NoiseShapingError::Corner);
        }
        let a = <f64 as Real>::exp(-corner.to_radians_per_frame(rate).get());
        Self::from_taps(&[-a])
    }

    /// Builds the sigma-delta noise transfer function of order `L`, `NTF(z) = (1 - z^-1)^L`: its
    /// taps are the binomial coefficients with alternating sign, `(-1)^k C(L, k)` for `k = 1..=L`
    /// (`-1`; `-2, 1`; `-3, 3, -1`; `-4, 6, -4, 1`), and `|NTF(ω)| = |2 sin(ω/2)|^L`. All `L` zeros
    /// are at DC, on the unit circle, so `∫ ln |NTF| dω` over `[0, π]` is zero.
    ///
    /// Run by a [`Quantizer`](crate::Quantizer), the filter is the error-feedback form of a
    /// multi-bit sigma-delta modulator whose word length is the target format's (there is no 1-bit
    /// modulator). With the error white at variance `σ²`, the noise in the band `0..π/OSR` of an
    /// oversampling ratio `OSR ≫ 1` is `σ² π^(2L) / ((2L + 1) OSR^(2L+1))` (Schreier and Temes,
    /// *Understanding Delta-Sigma Data Converters*, as given in Schreier, "Second and Higher-Order
    /// Delta-Sigma Modulators", MEAD 2008, and in the tutorial chapter "Higher-order Delta-Sigma
    /// Modulators and ABCD Matrix Modeling", Eq. 1.8): the in-band noise falls by `2^(2L+1)` for each
    /// doubling of the oversampling ratio. The white-noise model is an approximation of the
    /// quantizer's error.
    ///
    /// # Stability
    ///
    /// The loop cannot run away: the quantizer clamps each recorded error to two steps. While the
    /// value stays inside the format's range nothing clamps, and the error is at most
    /// `0.5` step plus the dither's [`peak`](crate::DitherShape::peak), so the output differs from the
    /// input by at most `(1 + feedback_gain()) ·` that. The input range for which the loop does not
    /// clip is therefore `|x| <= 1 - (1 + feedback_gain()) · (0.5 + peak) · step`, with the gain
    /// 1, 3, 7 and 15 for orders 1 to 4: a gain of 15 costs 24 steps of headroom with TPDF dither.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_quantization::{NoiseShaping, SigmaDeltaOrder};
    ///
    /// let third = NoiseShaping::sigma_delta(SigmaDeltaOrder::new(3).unwrap());
    /// assert_eq!(third.taps(), &[-3.0, 3.0, -1.0]);
    /// ```
    ///
    /// # Real-time
    ///
    /// Allocates the taps: call it on the control side.
    #[must_use]
    pub fn sigma_delta(order: SigmaDeltaOrder) -> Self {
        let l = usize::from(order.get());
        Self {
            taps: SIGMA_DELTA_TAPS[l - 1][..l].into(),
        }
    }

    /// Designs the minimum-phase filter whose magnitude follows the absolute threshold of hearing
    /// (Terhardt's approximation, as a function of frequency in Hz, kept at its 100 Hz value below
    /// 100 Hz and at its 12 kHz value above 12 kHz), for blocks at `rate`. The noise is allowed
    /// where the ear is least sensitive (after Wannamaker, 1992).
    ///
    /// The design is meant for rates of 32 kHz and up. At lower rates the filter has few taps and
    /// follows the threshold crudely.
    ///
    /// There are 32 taps at 44.1 kHz and the count scales with the rate, so the filter spans about
    /// 0.73 ms at every rate. That follows the threshold within 2.5 dB from 2 kHz to 16 kHz (the
    /// worst deviation measured is 2.1 dB). Below 2 kHz the filter is too short for the threshold's
    /// slope and its response is flatter than the threshold's: the noise there is shaped less, not
    /// more.
    ///
    /// Every zero of the designed filter is inside the unit circle at every rate tested (8 kHz to
    /// 192 kHz), so `∫ ln |NTF| dω` is zero.
    ///
    /// # Real-time
    ///
    /// Allocates, and runs a loop of `order * 2048` steps for a filter of `order` taps, at most
    /// 2047: call it on the control side.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_quantization::NoiseShaping;
    /// use tutti_units::SampleRate;
    ///
    /// assert_eq!(NoiseShaping::psychoacoustic(SampleRate::HZ_44100).order(), 32);
    /// ```
    #[must_use]
    pub fn psychoacoustic(rate: SampleRate) -> Self {
        // The real cepstrum of the weighting's log magnitude on a dense grid, folded onto the causal
        // side (the zeroth term, the mean of the log magnitude, is dropped, which makes the response
        // monic), then exponentiated as a series: the minimum-phase response with that magnitude
        // (after Smith, *Spectral Audio Signal Processing*, on minimum-phase and causal cepstra).
        // The first `n` terms are the taps; truncating there leaves the zero count unchanged.
        let order = tap_count(rate);
        let half = DESIGN_SIZE / 2;
        let step = rate.get() / DESIGN_SIZE as f64;
        // The log magnitude on the bins `0..=N/2` of the frame.
        let ln: Vec<f64> = (0..=half).map(|k| weighting_ln(step * k as f64)).collect();
        // `cos(2 pi m / N)` for `m` in `0..N`, so a cepstrum term is a sum of table reads.
        let cos: Vec<f64> = (0..DESIGN_SIZE)
            .map(|m| <f64 as Real>::cos(core::f64::consts::TAU * m as f64 / DESIGN_SIZE as f64))
            .collect();
        // The causal side of the real cepstrum: `2/N` times the inverse DFT of the (even) log
        // magnitude, `X_0 + X_{N/2} (-1)^n + 2 Σ_{k=1..N/2-1} X_k cos(2 pi k n / N)`.
        let scale = 2.0 / DESIGN_SIZE as f64;
        let folded: Vec<f64> = (0..=order)
            .map(|n| {
                if n == 0 {
                    return 0.0;
                }
                let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                let inner: f64 = (1..half).map(|k| ln[k] * cos[(k * n) % DESIGN_SIZE]).sum();
                scale * (ln[0] + ln[half] * sign + 2.0 * inner)
            })
            .collect();
        // h[n] = sum_{k=1..n} (k / n) folded[k] h[n - k]: the series of exp(folded(z)).
        let mut h = alloc::vec![0.0; order + 1];
        h[0] = 1.0;
        for n in 1..=order {
            h[n] = (1..=n)
                .map(|k| k as f64 / n as f64 * folded[k] * h[n - k])
                .sum();
        }
        Self {
            taps: h[1..].into(),
        }
    }

    /// Returns the number of taps `n` of `NTF(z) = 1 + Σ c_k z^-k`.
    #[must_use]
    pub fn order(&self) -> usize {
        self.taps.len()
    }

    /// Returns the taps `c_1..=c_n`.
    #[must_use]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// Returns `Σ |c_k|`: the most the filtered past errors can add to one value, in units of the largest
    /// error. The quantizer's output differs from its input by `e[n] + Σ c_k e[n-k]`, so with every
    /// `|e| <= E` it stays within `(1 + feedback_gain()) * E`, which a caller that must keep a shaped
    /// signal clear of full scale sizes its headroom by.
    #[must_use]
    pub fn feedback_gain(&self) -> Amplitude {
        Amplitude::clamped(self.taps.iter().map(|c| c.abs()).sum())
    }
}

impl TryFrom<&[f64]> for NoiseShaping {
    type Error = NoiseShapingError;

    /// The filter of [`from_taps`](Self::from_taps).
    fn try_from(taps: &[f64]) -> Result<Self, NoiseShapingError> {
        Self::from_taps(taps)
    }
}

/// The saved form of a [`NoiseShaping`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "NoiseShaping")]
struct NoiseShapingForm {
    taps: Vec<f64>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for NoiseShaping {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // The form owns its taps, so the copy is the price of a private owned shape.
        NoiseShapingForm {
            taps: self.taps.to_vec(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NoiseShaping {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let NoiseShapingForm { taps } = NoiseShapingForm::deserialize(deserializer)?;
        Self::from_taps(&taps).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests;
