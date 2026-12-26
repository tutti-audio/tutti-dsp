use tutti_spectrum::{Bin, SpectrumMut};
use tutti_units::{Real, Unit};

/// How many past samples a linear prediction looks at, from 1 to 64.
///
/// About two are needed for each resonance to follow.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::LpcOrder;
///
/// assert_eq!(LpcOrder::new(16).map(LpcOrder::get), Some(16));
/// assert_eq!(LpcOrder::new(0), None);
/// assert_eq!(LpcOrder::new(LpcOrder::MAX.get() + 1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 64))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct LpcOrder(usize);

/// The size of the fixed arrays of a fit.
const MAX_LPC_ORDER: usize = LpcOrder::MAX.get();

/// The error floor, relative to `r[0]`, under which the recursion stops: the frame is predicted
/// perfectly (a sum of fewer than `order / 2` sinusoids) and a further coefficient would divide
/// by rounding noise.
const RELATIVE_ERROR_FLOOR: f64 = 1e-12;

/// How far past 1 a reflection coefficient may round before the autocorrelation is refused.
const REFLECTION_TOLERANCE: f64 = 1e-6;

/// The floor of `|A(e^{jw})|^2` in the envelope, under which the model has a pole on the circle.
const ENVELOPE_FLOOR: f64 = 1e-24;

/// The reason a fit or its envelope failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum LpcError {
    /// The autocorrelation is too short for the order.
    #[error("an autocorrelation of {lags} lags has none for order {order}")]
    TooFewLags {
        /// The lags given, `r[0]` included.
        lags: usize,
        /// The order asked for.
        order: usize,
    },
    /// The frame is not longer than the order.
    #[error("a frame of {len} samples is no longer than order {order}")]
    FrameTooShort {
        /// The frame's length.
        len: usize,
        /// The order asked for.
        order: usize,
    },
    /// The numbers given are not the autocorrelation of any signal.
    #[error("the autocorrelation is not positive definite at order {order}")]
    NotPositiveDefinite {
        /// The order at which that showed.
        order: usize,
    },
    /// An envelope needs at least two bins.
    #[error("an envelope needs at least two bins, not {0}")]
    TooFewBins(usize),
}

/// Finds the resonances of a sound, such as those of a voice, by *linear prediction* (LPC).
///
/// It asks how well each sample can be predicted from the few before it. The answer is a filter,
/// and the shape of that filter is the smooth outline of the spectrum, the *envelope*. In speech
/// its peaks are the vowel's *formants*.
///
/// # Examples
///
/// A signal that keeps 0.9 of its last sample and adds noise. Its autocorrelation at lag `k` is
/// `0.9^k / (1 - 0.81)`, and the fit finds the 0.9:
///
/// ```
/// use tutti_dsp_analysis::{Lpc, LpcOrder};
///
/// let r: Vec<f64> = (0..3).map(|k| 0.9f64.powi(k) / (1.0 - 0.81)).collect();
/// let fit = Lpc::from_autocorrelation(&r, LpcOrder::new(2).unwrap()).unwrap();
/// assert!((fit.coefficients()[1] + 0.9).abs() < 1e-12);
/// assert!(fit.coefficients()[2].abs() < 1e-12);
/// assert!((fit.error() - 1.0).abs() < 1e-12); // the noise's variance
/// ```
///
/// # Conventions
///
/// - The model is the all-pole filter `1 / A(z)` driven by white noise, with
///   `A(z) = 1 + a_1 z^-1 + ... + a_p z^-p`.
/// - [`coefficients`](Self::coefficients) is `[1, a_1, .., a_p]`, and the prediction of the next
///   sample is `-(a_1 x[n-1] + ... + a_p x[n-p])`. So the signal `x[n] = a x[n-1] + e[n]` has
///   `[1, -a]`.
/// - The *reflection coefficient* `k_i` is the last coefficient of the fit of order `i`, `a_i^(i)`,
///   as Makhoul writes it. The filter is stable exactly when every `|k_i| < 1`.
/// - The *prediction error* is the energy left over, in the units of `r[0]`:
///   `E_p = r[0] * prod (1 - k_i^2)`.
///
/// # Silence and bad input
///
/// A silent frame, or one with a NaN or an infinity, reads `A(z) = 1` with zero reflections and
/// error, whose envelope is zero.
///
/// # Real-time use
///
/// A fit does not allocate. Its loops are bounded by the order and the length of the frame.
///
/// # Algorithm
///
/// The autocorrelation method: the normal equations are solved by the Levinson-Durbin recursion in
/// `O(p^2)` (Makhoul, "Linear prediction: a tutorial review", *Proc. IEEE* 63(4), 1975; Rabiner and
/// Schafer, *Digital Processing of Speech Signals*, chapter 8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lpc<F: Real> {
    order: usize,
    coefficients: [F; MAX_LPC_ORDER + 1],
    reflection: [F; MAX_LPC_ORDER],
    error: F,
}

/// Writes into the first `N` of `lags` the autocorrelation of `frame` at the `N` lags from `first`,
/// `sum_n frame[n] frame[n + k]`, each sum taking its terms in the order of `n`. The sums go
/// through the frame together, so none waits for the addition before it of another. The frame is
/// longer than the last lag.
fn sum_lags<F: Real, const N: usize>(frame: &[F], first: usize, lags: &mut [f64]) {
    // -0 is the empty sum.
    let mut sums = [-0.0f64; N];
    // The terms every lag has.
    let shared = frame.len() + 1 - first - N;
    for (&a, window) in frame[..shared].iter().zip(frame[first..].windows(N)) {
        let a: f64 = a.into();
        for (sum, &b) in sums.iter_mut().zip(window) {
            *sum += a * b.into();
        }
    }
    for (k, (lag, mut sum)) in lags.iter_mut().zip(sums).enumerate() {
        let delayed = &frame[first + k..];
        for (&a, &b) in frame.iter().zip(delayed).skip(shared) {
            sum += a.into() * b.into();
        }
        *lag = sum;
    }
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

    /// Fits a filter of order `order` to an autocorrelation, where `r[k]` is the correlation at lag
    /// `k`.
    ///
    /// Use it if you have computed the autocorrelation yourself. Only `r[..=order]` is read. A
    /// silent or non-finite one gives the neutral fit.
    ///
    /// Once the error falls to `1e-12` of `r[0]` the signal is predicted perfectly, and higher
    /// coefficients are 0.
    ///
    /// # Errors
    ///
    /// - [`LpcError::TooFewLags`] if `r` has no lag `order`.
    /// - [`LpcError::NotPositiveDefinite`] if `r[0]` is negative or a reflection coefficient is
    ///   above 1 in size.
    ///
    /// See [`Lpc`](Self#examples) for an example.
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

    /// Fits a filter of order `order` to a frame of audio.
    ///
    /// Weight the frame by a window first (a Hann window, say), so that its cut edges do not count
    /// as sharp steps. A silent frame, or one with a non-finite sample, gives the neutral fit.
    ///
    /// It uses the autocorrelation `r[k] = sum_n frame[n] frame[n + k]`, summed in `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`LpcError::FrameTooShort`] if the frame is not longer than `order`.
    ///
    /// # Examples
    ///
    /// A decaying signal, each sample half the one before:
    ///
    /// ```
    /// use tutti_dsp_analysis::{Lpc, LpcOrder};
    ///
    /// let frame: Vec<f64> = (0..64).map(|n| 0.5f64.powi(n)).collect();
    /// let fit = Lpc::from_frame(&frame, LpcOrder::new(1).unwrap())?;
    /// assert!((fit.coefficients()[1] + 0.5).abs() < 1e-12);
    /// # Ok::<(), tutti_dsp_analysis::LpcError>(())
    /// ```
    pub fn from_frame(frame: &[F], order: LpcOrder) -> Result<Self, LpcError> {
        let order = order.get();
        if frame.len() <= order {
            return Err(LpcError::FrameTooShort {
                len: frame.len(),
                order,
            });
        }
        let mut lags = [0.0f64; MAX_LPC_ORDER + 1];
        let lags_used = &mut lags[..=order];
        let mut k = 0;
        while k + 8 <= lags_used.len() {
            sum_lags::<F, 8>(frame, k, &mut lags_used[k..]);
            k += 8;
        }
        if k + 4 <= lags_used.len() {
            sum_lags::<F, 4>(frame, k, &mut lags_used[k..]);
            k += 4;
        }
        for (k, lag) in lags_used.iter_mut().enumerate().skip(k) {
            sum_lags::<F, 1>(frame, k, core::slice::from_mut(lag));
        }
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

    /// Returns the order of the fit.
    #[must_use]
    pub fn order(&self) -> LpcOrder {
        LpcOrder(self.order)
    }

    /// Returns the filter `[1, a_1, .., a_p]`: the order plus one values.
    #[must_use]
    pub fn coefficients(&self) -> &[F] {
        &self.coefficients[..=self.order]
    }

    /// Returns the reflection coefficients, one for each order up to that of the fit.
    ///
    /// Those past the order at which the fit became perfect are 0.
    #[must_use]
    pub fn reflection(&self) -> &[F] {
        &self.reflection[..self.order]
    }

    /// Returns the energy the prediction misses, in the units of `r[0]`.
    #[must_use]
    pub fn error(&self) -> F {
        self.error
    }

    /// Writes the smooth outline of the spectrum to `out`, one magnitude per bin from 0 Hz to
    /// Nyquist.
    ///
    /// It is `sqrt(E_p) / |A(e^{jw})|`, comparable with a magnitude spectrum. It follows peaks more
    /// closely than dips. This does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`LpcError::TooFewBins`] for fewer than two bins.
    ///
    /// # Examples
    ///
    /// A signal that keeps 0.9 of its last sample is strongest at 0 Hz:
    ///
    /// ```
    /// use tutti_dsp_analysis::{Lpc, LpcOrder};
    /// use tutti_spectrum::{Bin, SpectrumMut};
    ///
    /// let r: Vec<f64> = (0..2).map(|k| 0.9f64.powi(k) / (1.0 - 0.81)).collect();
    /// let fit = Lpc::from_autocorrelation(&r, LpcOrder::new(1).unwrap())?;
    /// let mut envelope = [0.0f64; 5];
    /// fit.envelope(SpectrumMut::<f64, Bin>::new(&mut envelope))?;
    /// // 1 / (1 - 0.9) at 0 Hz, 1 / (1 + 0.9) at Nyquist.
    /// assert!((envelope[0] - 10.0).abs() < 1e-9);
    /// assert!((envelope[4] - 1.0 / 1.9).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_analysis::LpcError>(())
    /// ```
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
