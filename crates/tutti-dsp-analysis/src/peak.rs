use tutti_units::Real;

/// The top of a peak, placed between samples by [`parabolic_peak`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolicPeak<F> {
    /// How far the top is from the middle sample, in samples, from -0.5 to 0.5.
    pub offset: F,
    /// The height of the top, at least that of the middle sample.
    pub value: F,
}

/// Finds where the top of a peak lies between samples, from the three samples around it.
///
/// The largest sample of a curve is rarely exactly at its top. A parabola through it (`mid`) and
/// its neighbours (`below`, `above`) gives a better position and height.
///
/// To refine a peak of a spectrum, pass the logarithms of the magnitudes (or decibels), where a
/// peak is close to a parabola.
///
/// If the three points do not bend downwards (a flat top, a dip or a NaN), the result is offset 0
/// at `mid`. The offset is clamped to half a sample. For a minimum, pass the negated samples.
///
/// The formula is `(below - above) / (2 (below - 2 mid + above))`, after Julius O. Smith, *Spectral
/// Audio Signal Processing*, "Sinusoidal Peak Interpolation".
///
/// # Examples
///
/// Three samples of a parabola whose top is at 0.3:
///
/// ```
/// use tutti_dsp_analysis::parabolic_peak;
///
/// // y = -(x - 0.3)^2 at x = -1, 0 and 1.
/// let peak = parabolic_peak(-1.69_f64, -0.09, -0.49);
/// assert!((peak.offset - 0.3).abs() < 1e-12 && peak.value.abs() < 1e-12);
///
/// // A flat top has no vertex.
/// assert_eq!(parabolic_peak(1.0, 1.0, 1.0).offset, 0.0);
/// ```
#[inline]
#[must_use]
pub fn parabolic_peak<F: Real>(below: F, mid: F, above: F) -> ParabolicPeak<F> {
    let half = F::lit(0.5);
    let curvature = below - (mid + mid) + above;
    if curvature.is_nan() || curvature >= F::ZERO {
        return ParabolicPeak {
            offset: F::ZERO,
            value: mid,
        };
    }
    let slope = below - above;
    let offset = (half * slope / curvature).clamp(-half, half);
    ParabolicPeak {
        offset,
        value: mid - F::lit(0.25) * slope * offset,
    }
}

#[cfg(test)]
mod tests;
