//! [`NoiseShaping`]: an error-feedback filter that gives the quantization error the spectrum of a
//! chosen noise transfer function.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thiserror::Error;
use tutti_units::{Amplitude, Real, SampleRate};

/// Below this frequency the weighting stays at its value at this frequency, in Hz.
const WEIGHTING_FLOOR: f64 = 100.0;
/// Above this frequency the weighting stays at its value at this frequency, in Hz.
const WEIGHTING_CEILING: f64 = 12_000.0;
/// The frame length of the cepstral design, a power of two far longer than the weighting's
/// features need.
const DESIGN_SIZE: usize = 4096;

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

#[cfg(test)]
mod tests;
