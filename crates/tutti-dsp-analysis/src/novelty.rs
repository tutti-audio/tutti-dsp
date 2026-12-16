//! Onset novelty functions: how much one spectrum (or time-domain frame) differs from the one
//! before (Bello et al., "A Tutorial on Onset Detection in Music Signals", 2005; Masri, 1996, for
//! the high-frequency content).
//!
//! Each is a pure function of the current frame and, where it compares, the previous frame's
//! magnitudes; the caller owns the framing and the transform. A previous frame that does not have
//! the current frame's bins is a [`GridError`], never a comparison of the shorter part.

use tutti_spectrum::{Bin, Complex, GridError, Spectrum, magnitude};
use tutti_units::Real;

/// The two frames must have the same bins.
fn same_bins<A, B>(
    previous: &Spectrum<'_, A, Bin>,
    current: &Spectrum<'_, B, Bin>,
) -> Result<(), GridError> {
    let (expected, found) = (previous.len().get(), current.len().get());
    if expected == found {
        Ok(())
    } else {
        Err(GridError::Width {
            axis: "bin",
            expected,
            found,
        })
    }
}

/// Positive-rectified sum of magnitude increases (the spectral flux of Bello et al.).
///
/// Only *growth* counts: a bin that quietens contributes nothing, which is what makes this an
/// onset detector rather than a change detector.
///
/// # Errors
///
/// [`GridError::Width`] if `previous` and `current` have different numbers of bins.
pub fn spectral_flux<F: Real>(
    previous: Spectrum<'_, F, Bin>,
    current: Spectrum<'_, Complex<F>, Bin>,
) -> Result<f64, GridError> {
    same_bins(&previous, &current)?;
    Ok(current
        .iter()
        .zip(previous.iter())
        .map(|(&bin, &prev)| (magnitude(bin) - prev.into()).max(0.0))
        .sum())
}

/// A bin's squared magnitude, taken at `f64`.
fn power<F: Real>(bin: Complex<F>) -> f64 {
    let (re, im): (f64, f64) = (bin.re.into(), bin.im.into());
    re * re + im * im
}

/// Magnitude energy weighted by bin index (the high-frequency content of Masri).
///
/// Bright transients concentrate energy at high frequencies, so weighting by bin favours them
/// over low-frequency rumble.
pub fn high_frequency_content<F: Real>(current: Spectrum<'_, Complex<F>, Bin>) -> f64 {
    current
        .iter()
        .enumerate()
        .map(|(i, &bin)| (i + 1) as f64 * power(bin))
        .sum::<f64>()
        .sqrt()
}

/// Broadband level of a time-domain frame: its L2 norm, the square root of the summed squares.
///
/// Not an RMS: the sum is not divided by the frame's length, so the value grows with the window
/// (by `sqrt(len)` for a steady signal). Onset detection compares frames of one length, where the
/// scale cancels.
pub fn spectral_energy<F: Real>(frame: &[F]) -> f64 {
    frame
        .iter()
        .map(|&s| {
            let v: f64 = s.into();
            v * v
        })
        .sum::<f64>()
        .sqrt()
}

/// Euclidean distance between successive magnitude spectra: `sqrt(sum((|X_k| - previous_k)^2))`.
///
/// Unlike [`spectral_flux`] this counts decreases too, which is what makes it sensitive to tonal
/// onsets where energy moves between bins rather than simply arriving. It compares magnitudes only
/// (`previous` holds the last frame's magnitudes); no phase enters it.
///
/// # Errors
///
/// [`GridError::Width`] if `previous` and `current` have different numbers of bins.
pub fn spectral_distance<F: Real>(
    previous: Spectrum<'_, F, Bin>,
    current: Spectrum<'_, Complex<F>, Bin>,
) -> Result<f64, GridError> {
    same_bins(&previous, &current)?;
    Ok(current
        .iter()
        .zip(previous.iter())
        .map(|(&bin, &prev)| {
            let diff = magnitude(bin) - {
                let p: f64 = prev.into();
                p
            };
            diff * diff
        })
        .sum::<f64>()
        .sqrt())
}

#[cfg(test)]
mod tests;
