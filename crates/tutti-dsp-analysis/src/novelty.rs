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

/// Measures how much the spectrum has grown since the previous frame: the sum, over bins, of the
/// increase in magnitude, where a decrease counts as zero (the spectral flux of Bello et al.).
///
/// Only *growth* counts: a bin that quietens contributes nothing, which is what makes this an
/// onset detector rather than a change detector. A large value marks an onset. `previous` holds
/// the previous frame's magnitudes.
///
/// # The onset novelty functions
///
/// This and [`spectral_distance`], [`high_frequency_content`] and [`spectral_energy`] are onset
/// novelty functions: how much one spectrum (or time-domain frame) differs from the one before
/// (Bello et al., "A Tutorial on Onset Detection in Music Signals", 2005). Each is a pure function
/// of the current frame and, where it compares, the previous frame's magnitudes; the caller owns
/// the framing and the transform. A previous frame that does not have the current frame's bins is
/// a [`GridError`], never a comparison of the shorter part.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::spectral_flux;
/// use tutti_spectrum::{Bin, Complex, Spectrum};
///
/// let previous = [1.0f64, 1.0, 1.0];
/// // The first bin doubles, the second falls to zero, the third stays: only the growth counts.
/// let current = [Complex::new(2.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 1.0)];
/// let flux = spectral_flux(Spectrum::<f64, Bin>::new(&previous), Spectrum::new(&current)).unwrap();
/// assert!((flux - 1.0).abs() < 1e-12);
/// ```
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

/// The square root of the sum over bins of `(k + 1) |X_k|^2`: each bin's squared magnitude
/// weighted by one more than its index, so DC has weight 1. One of the novelty functions
/// described at [`spectral_flux`].
///
/// It follows the high-frequency content of Masri (P. Masri, *Computer Modeling of Sound for
/// Transformation and Synthesis of Musical Signals*, PhD thesis, University of Bristol, 1996), as
/// Bello et al. give it, which they describe as weighting each bin's contribution linearly in
/// proportion to its frequency, in weighting the energy by the bin index; the offset of one and the
/// square root are this function's. Bright transients concentrate energy at high frequencies, so
/// the weight favours them over low-frequency rumble.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::high_frequency_content;
/// use tutti_spectrum::{Bin, Complex, Spectrum};
///
/// // Bins 0 and 2 of magnitude 3 and 2: sqrt(1 * 9 + 3 * 4).
/// let bins = [Complex::new(3.0f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 2.0)];
/// let hfc = high_frequency_content(Spectrum::<_, Bin>::new(&bins));
/// assert!((hfc - 21.0f64.sqrt()).abs() < 1e-12);
/// ```
#[must_use]
pub fn high_frequency_content<F: Real>(current: Spectrum<'_, Complex<F>, Bin>) -> f64 {
    current
        .iter()
        .enumerate()
        .map(|(i, &bin)| (i + 1) as f64 * power(bin))
        .sum::<f64>()
        .sqrt()
}

/// Broadband level of a time-domain frame: its L2 norm, the square root of the summed squares.
/// One of the novelty functions described at [`spectral_flux`].
///
/// Not an RMS: the sum is not divided by the frame's length, so the value grows with the window
/// (by `sqrt(len)` for a steady signal). Onset detection compares frames of one length, where the
/// scale cancels.
#[must_use]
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
/// One of the novelty functions described at [`spectral_flux`].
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
