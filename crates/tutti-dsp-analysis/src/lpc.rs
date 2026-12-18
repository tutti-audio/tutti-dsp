//! Linear prediction of one frame by the autocorrelation method, and the all-pole spectral
//! envelope it gives.
//!
//! A frame is modelled as the output of the all-pole filter `1 / A(z)`, with
//! `A(z) = 1 + a_1 z^-1 + ... + a_p z^-p`, driven by white noise: the predictor of the next
//! sample is `-(a_1 x[n-1] + ... + a_p x[n-p])` and `A(z)` is the prediction-error filter, which
//! whitens a signal the model fits (Makhoul, "Linear prediction: a tutorial review", *Proc. IEEE*
//! 63(4), 1975). The coefficients minimise the energy of the error over the frame and solve the
//! normal equations, a Toeplitz system of the frame's autocorrelation `r[0..=p]`, which the
//! Levinson-Durbin recursion solves in `O(p^2)` and which, as a by-product, gives the
//! **reflection coefficients** `k_1..k_p` and the **prediction error** `E_p` (Rabiner and Schafer,
//! *Digital Processing of Speech Signals*, chapter 8).
//!
//! # Conventions
//!
//! - `coefficients()` is `[1, a_1, .., a_p]`. An AR(1) process `x[n] = a x[n-1] + e[n]` has
//!   coefficients `[1, -a]`.
//! - `k_i` is the last coefficient of the order-`i` solution, `k_i = a_i^(i)`, as Makhoul writes
//!   it. The filter `1 / A(z)` is stable exactly when every `|k_i| < 1`, which an autocorrelation
//!   of a real signal gives.
//! - The prediction error is the energy of the error, in the units of `r[0]`: for an AR process
//!   whose autocorrelation is the sequence given, the variance of its driving noise, and
//!   `E_p = r[0] * prod (1 - k_i^2)`.
//!
//! # The autocorrelation method
//!
//! [`Lpc::from_frame`] uses the biased autocorrelation of the frame as it is, so a frame is
//! windowed first (a Hann window, say) to keep its edges from counting as a discontinuity. An
//! autocorrelation that a caller builds some other way goes through
//! [`Lpc::from_autocorrelation`].
//!
//! # The envelope
//!
//! The model's spectrum is `E_p / |A(e^{jw})|^2` (the power spectral density of the AR process
//! when `r` is its own autocorrelation); [`Lpc::envelope`] writes its square root, a magnitude
//! per bin, comparable with a magnitude spectrum. It fits the peaks of a spectrum more closely
//! than its valleys, so its order sets how many resonances it follows (about two per formant or
//! partial).
//!
//! # Real-time
//!
//! The order is at most [`LpcOrder::MAX`] and every loop is bounded by it (and by the frame's
//! length, for the autocorrelation); a fit holds its arrays inline and allocates nothing.
//!
//! # Non-finite input
//!
//! A silent frame, or one with a NaN or an infinity, has no model: it reads the neutral fit,
//! `A(z) = 1` with zero reflection coefficients and zero error, whose envelope is zero. The fit
//! has no state, so nothing carries into the next frame.

use tutti_spectrum::{Bin, SpectrumMut};
use tutti_units::Real;

/// The prediction order `p` of a fit: a count of `1..=`[`MAX`](Self::MAX). The order bounds every
/// loop of a fit.
///
/// ```
/// use tutti_dsp_analysis::LpcOrder;
///
/// assert_eq!(LpcOrder::new(16).map(LpcOrder::get), Some(16));
/// assert_eq!(LpcOrder::new(0), None);
/// assert_eq!(LpcOrder::new(LpcOrder::MAX + 1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LpcOrder(usize);

impl LpcOrder {
    /// The largest order, 64.
    pub const MAX: usize = 64;

    /// The order `order`, or `None` when it is 0 or above [`MAX`](Self::MAX).
    #[must_use]
    pub const fn new(order: usize) -> Option<Self> {
        if matches!(order, 1..=Self::MAX) {
            Some(Self(order))
        } else {
            None
        }
    }

    /// The order as a count.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for LpcOrder {
    type Error = usize;

    /// The order `order`; the count itself when it is out of range.
    fn try_from(order: usize) -> Result<Self, usize> {
        Self::new(order).ok_or(order)
    }
}

impl From<LpcOrder> for usize {
    fn from(order: LpcOrder) -> usize {
        order.0
    }
}

/// Saves as the count, and reads it back through [`new`](Self::new): an order of 0 or above [`MAX`](Self::MAX) is refused.
#[cfg(feature = "serde")]
impl serde::Serialize for LpcOrder {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LpcOrder {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = usize::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| {
            serde::de::Error::custom(format_args!(
                "{raw} is not an LPC order, a count from 1 to {}",
                Self::MAX
            ))
        })
    }
}

/// The size of the fixed arrays of a fit.
const MAX_LPC_ORDER: usize = LpcOrder::MAX;

/// The error floor, relative to `r[0]`, under which the recursion stops: the frame is predicted
/// perfectly (a sum of fewer than `order / 2` sinusoids) and a further coefficient would divide
/// by rounding noise.
const RELATIVE_ERROR_FLOOR: f64 = 1e-12;

/// How far past 1 a reflection coefficient may round before the autocorrelation is refused.
const REFLECTION_TOLERANCE: f64 = 1e-6;

/// The floor of `|A(e^{jw})|^2` in the envelope, under which the model has a pole on the circle.
const ENVELOPE_FLOOR: f64 = 1e-24;

/// What an LPC fit or its envelope refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LpcError {
    /// An autocorrelation with no lag `order`.
    #[error("an autocorrelation of {lags} lags has none for order {order}")]
    TooFewLags {
        /// The lags given, `r[0]` included.
        lags: usize,
        /// The order asked for.
        order: usize,
    },
    /// A frame no longer than the order, which has no lag `order` to correlate.
    #[error("a frame of {len} samples is no longer than order {order}")]
    FrameTooShort {
        /// The frame's length.
        len: usize,
        /// The order asked for.
        order: usize,
    },
    /// An autocorrelation that no signal has: a negative `r[0]`, or a reflection coefficient of
    /// magnitude above 1 at this order.
    #[error("the autocorrelation is not positive definite at order {order}")]
    NotPositiveDefinite {
        /// The order at which the recursion found it.
        order: usize,
    },
    /// An envelope of fewer than two bins, which has no DC to Nyquist span.
    #[error("an envelope needs at least two bins, not {0}")]
    TooFewBins(usize),
}

/// A linear-prediction fit of one frame: the prediction-error filter, the reflection
/// coefficients and the prediction error, from the autocorrelation by the Levinson-Durbin
/// recursion (Makhoul, 1975).
///
/// # Examples
///
/// An AR(1) process `x[n] = 0.9 x[n-1] + e[n]` of unit noise has autocorrelation
/// `r[k] = 0.9^k / (1 - 0.81)`; its fit is `A(z) = 1 - 0.9 z^-1` with the noise's variance as error:
///
/// ```
/// use tutti_dsp_analysis::{Lpc, LpcOrder};
///
/// let r: Vec<f64> = (0..3).map(|k| 0.9f64.powi(k) / (1.0 - 0.81)).collect();
/// let fit = Lpc::from_autocorrelation(&r, LpcOrder::new(2).unwrap()).unwrap();
/// assert!((fit.coefficients()[1] + 0.9).abs() < 1e-12);
/// assert!(fit.coefficients()[2].abs() < 1e-12);
/// assert!((fit.error() - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lpc<F: Real> {
    order: usize,
    coefficients: [F; MAX_LPC_ORDER + 1],
    reflection: [F; MAX_LPC_ORDER],
    error: F,
}

impl<F: Real> Lpc<F> {
    /// The neutral fit of `order`: `A(z) = 1`, no reflection, no error.
    fn neutral(order: usize) -> Self {
        let mut coefficients = [F::ZERO; MAX_LPC_ORDER + 1];
        coefficients[0] = F::ONE;
        Self {
            order,
            coefficients,
            reflection: [F::ZERO; MAX_LPC_ORDER],
            error: F::ZERO,
        }
    }

    /// The fit of order `order` to the autocorrelation `r` (`r[k]` the correlation at lag `k`,
    /// `r[0]` the energy), by the Levinson-Durbin recursion. Only `r[..=order]` is read.
    ///
    /// A silent autocorrelation (`r[0] == 0`) or a non-finite one reads the neutral fit. When the
    /// error falls to `1e-12` of `r[0]` the frame is predicted perfectly, and the coefficients of
    /// the higher orders are zero.
    ///
    /// # Errors
    ///
    /// [`LpcError::TooFewLags`] when `r` has no lag `order`, and
    /// [`LpcError::NotPositiveDefinite`] when `r[0]` is negative or a reflection coefficient is
    /// above 1 in magnitude (a sequence that is not the autocorrelation of any signal).
    pub fn from_autocorrelation(r: &[F], order: LpcOrder) -> Result<Self, LpcError> {
        let order = order.get();
        if r.len() <= order {
            return Err(LpcError::TooFewLags {
                lags: r.len(),
                order,
            });
        }
        let mut lags = [0.0f64; MAX_LPC_ORDER + 1];
        for (lag, &value) in lags.iter_mut().zip(&r[..=order]) {
            *lag = value.into();
        }
        Self::levinson(&lags[..=order], order)
    }

    /// The fit of order `order` to `frame`, by its biased autocorrelation
    /// `r[k] = sum_n frame[n] frame[n + k]`, summed in `f64`. Window the frame first (a Hann
    /// window, say) so its edges do not count as a discontinuity.
    ///
    /// A silent frame, or one with a non-finite sample, reads the neutral fit.
    ///
    /// # Errors
    ///
    /// [`LpcError::FrameTooShort`] when `frame` is no longer than `order`.
    pub fn from_frame(frame: &[F], order: LpcOrder) -> Result<Self, LpcError> {
        let order = order.get();
        if frame.len() <= order {
            return Err(LpcError::FrameTooShort {
                len: frame.len(),
                order,
            });
        }
        let mut lags = [0.0f64; MAX_LPC_ORDER + 1];
        for (k, lag) in lags[..=order].iter_mut().enumerate() {
            *lag = frame
                .iter()
                .zip(&frame[k..])
                .map(|(&a, &b)| Into::<f64>::into(a) * Into::<f64>::into(b))
                .sum();
        }
        // A frame of finite samples can still overflow the sum; the result is not a model.
        Self::levinson(&lags[..=order], order)
    }

    /// The Levinson-Durbin recursion over `lags = r[0..=order]`.
    fn levinson(lags: &[f64], order: usize) -> Result<Self, LpcError> {
        if !lags.iter().all(|r| r.is_finite()) {
            return Ok(Self::neutral(order));
        }
        let energy = lags[0];
        if energy < 0.0 {
            return Err(LpcError::NotPositiveDefinite { order: 0 });
        }
        if energy == 0.0 {
            return Ok(Self::neutral(order));
        }
        let floor = energy * RELATIVE_ERROR_FLOOR;
        let mut a = [0.0f64; MAX_LPC_ORDER + 1];
        let mut reflection = [0.0f64; MAX_LPC_ORDER];
        a[0] = 1.0;
        let mut error = energy;
        for i in 1..=order {
            if error <= floor {
                break;
            }
            let correlation: f64 = (0..i).map(|j| a[j] * lags[i - j]).sum();
            let k = -correlation / error;
            if k.abs() > 1.0 + REFLECTION_TOLERANCE {
                return Err(LpcError::NotPositiveDefinite { order: i });
            }
            let k = k.clamp(-1.0, 1.0);
            // The order-`i` coefficients from the order-`i - 1` ones: a_j += k a_{i-j}, in place
            // over the pairs (j, i - j).
            for j in 1..=i / 2 {
                let (front, back) = (a[j], a[i - j]);
                a[j] = front + k * back;
                a[i - j] = back + k * front;
            }
            a[i] = k;
            reflection[i - 1] = k;
            error *= 1.0 - k * k;
        }
        let mut fit = Self::neutral(order);
        for (out, &value) in fit.coefficients.iter_mut().zip(&a[..=order]) {
            *out = F::from_design(value);
        }
        for (out, &value) in fit.reflection.iter_mut().zip(&reflection[..order]) {
            *out = F::from_design(value);
        }
        fit.error = F::from_design(error.max(0.0));
        Ok(fit)
    }

    /// The prediction order `p`.
    #[must_use]
    pub fn order(&self) -> LpcOrder {
        LpcOrder(self.order)
    }

    /// The prediction-error filter `[1, a_1, .., a_p]`, `order() + 1` values.
    #[must_use]
    pub fn coefficients(&self) -> &[F] {
        &self.coefficients[..=self.order]
    }

    /// The reflection coefficients `k_1..k_p`, `order()` values, each the last coefficient of the
    /// fit of its order. Those past the order at which the recursion stopped are zero.
    #[must_use]
    pub fn reflection(&self) -> &[F] {
        &self.reflection[..self.order]
    }

    /// The prediction error `E_p`: the energy of the error of the fit, in the units of `r[0]`.
    #[must_use]
    pub fn error(&self) -> F {
        self.error
    }

    /// Writes the spectral envelope `sqrt(E_p) / |A(e^{jw})|` into `out`, one magnitude per bin,
    /// bin `k` at `w = pi k / (bins - 1)` from DC to Nyquist. Evaluated in `f64`; allocates
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`LpcError::TooFewBins`] when `out` has fewer than two bins.
    pub fn envelope(&self, mut out: SpectrumMut<'_, F, Bin>) -> Result<(), LpcError> {
        let bins = out.len().get();
        if bins < 2 {
            return Err(LpcError::TooFewBins(bins));
        }
        let gain = Real::sqrt(Into::<f64>::into(self.error));
        let mut a = [0.0f64; MAX_LPC_ORDER + 1];
        for (value, &coefficient) in a.iter_mut().zip(self.coefficients()) {
            *value = coefficient.into();
        }
        let a = &a[..=self.order];
        for (k, magnitude) in out.iter_mut().enumerate() {
            let w = core::f64::consts::PI * k as f64 / (bins - 1) as f64;
            // Horner in `z^-1 = e^{-jw}`.
            let (c, s) = (Real::cos(w), -Real::sin(w));
            let (mut re, mut im) = (a[self.order], 0.0);
            for &coefficient in a[..self.order].iter().rev() {
                (re, im) = (re * c - im * s + coefficient, re * s + im * c);
            }
            let power = (re * re + im * im).max(ENVELOPE_FLOOR);
            *magnitude = F::from_design(gain / Real::sqrt(power));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
