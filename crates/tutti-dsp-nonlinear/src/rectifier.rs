use tutti_units::{Normalized, Real};

/// Returns `x` rectified by `amount`: negative samples are reduced, silenced or flipped.
///
/// An amount of 0 changes nothing. One half is the *half-wave* rectifier, which silences negative
/// samples. 1 is the *full-wave* rectifier, which flips them, so a note sounds an octave higher.
/// The output is `x + amount (|x| - x)`.
/// It keeps no state, so the amount may change at every sample. A NaN stays NaN.
///
/// Rectifying adds a DC offset (the average moves off 0): follow it with a DC blocker
/// ([`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)). It also makes high
/// harmonics that fold back as *aliasing* (see [`Antialiasing`](crate::Antialiasing)). Where that
/// is heard, run it between the stages of an [`Oversampler`](tutti_dsp_fir::Oversampler).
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
/// assert_eq!(rectify(0.8f64, half), 0.8); // positive samples are kept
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
