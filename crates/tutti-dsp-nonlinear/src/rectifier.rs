use tutti_units::{Normalized, Real};

/// Rectifies one sample by `amount`: `x + amount (|x| - x)`.
///
/// A positive sample passes unchanged, and a negative one is multiplied by `1 - 2 amount`: an
/// amount of 0 passes the signal, one half is the half-wave rectifier `max(x, 0)`, and 1 is the
/// full-wave rectifier `|x|`. It is memoryless, so the amount may change at every sample and the
/// function serves any number of voices.
///
/// Rectification bends the signal at each zero crossing and adds a mean: follow it with a DC
/// blocker ([`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)). The harmonics
/// above half the sample rate fold back; run it between the stages of an
/// [`Oversampler`](tutti_dsp_fir::Oversampler) where that is heard.
///
/// A NaN stays NaN. `x` is finite otherwise.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::rectify;
/// use tutti_units::Normalized;
///
/// let half = Normalized::new(0.5).unwrap();
/// assert_eq!(rectify(-0.8f64, half), 0.0);
/// assert_eq!(rectify(-0.8f64, Normalized::new(1.0).unwrap()), 0.8);
/// assert_eq!(rectify(0.8f64, half), 0.8);
/// ```
#[inline]
#[must_use]
pub fn rectify<F: Real>(x: F, amount: Normalized) -> F {
    if x < F::ZERO {
        x * (F::ONE - F::lit(2.0) * F::from_unit(amount))
    } else {
        x
    }
}

#[cfg(test)]
mod tests;
