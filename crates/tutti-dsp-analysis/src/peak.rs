//! Parabolic interpolation of a spectral peak.

use tutti_units::Real;

/// The vertex of a parabola through three equally spaced samples around a maximum: where
/// [`parabolic_peak`] puts the peak, and how high.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolicPeak<F> {
    /// The vertex's distance from the middle sample, in sample spacings, within `-0.5..=0.5`.
    pub offset: F,
    /// The parabola's value at the vertex, at least the middle sample's.
    pub value: F,
}

/// The vertex of the parabola through `below`, `mid` and `above`, the samples at offsets `-1`, `0`
/// and `1`, for a peak whose middle sample is the largest: parabolic interpolation of a spectral
/// peak (after Julius O. Smith, *Spectral Audio Signal Processing*, "Sinusoidal Peak
/// Interpolation").
///
/// The function is only the vertex of three samples. To refine a spectral peak, pass the
/// logarithm of the magnitudes (decibels) around it, where a lobe is close to a parabola.
///
/// The offset is `(below - above) / (2 (below - 2 mid + above))`, clamped to half a spacing: a
/// middle sample that is not the largest has its vertex beyond a neighbour, and the clamp keeps
/// the refinement within the sample it refines. The three points must bend down
/// (`below - 2 mid + above < 0`); a flat top, a minimum or a NaN has no vertex, and the result is
/// offset `0` at `mid`. For the minimum of a curve, pass the negated samples.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::parabolic_peak;
///
/// // y = -(x - 0.3)^2 sampled at -1, 0, 1 peaks at 0.3, where it is 0.
/// let peak = parabolic_peak(-1.69_f64, -0.09, -0.49);
/// assert!((peak.offset - 0.3).abs() < 1e-12 && peak.value.abs() < 1e-12);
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
