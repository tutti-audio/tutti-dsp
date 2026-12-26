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

/// Returns how much a spectrum has grown since the frame before, which jumps where a note starts.
///
/// It sums the increase of each bin, and ignores bins that got quieter. Call it on each frame to
/// make a *novelty curve* for [`pick_onsets`](crate::pick_onsets) or
/// [`estimate_tempo`](crate::estimate_tempo). `previous` holds the last frame's magnitudes, and
/// `current` this frame's complex bins.
///
/// # The novelty functions
///
/// This, [`spectral_distance`], [`high_frequency_content`] and [`spectral_energy`] each say how
/// much is new in a frame (Bello et al., "A Tutorial on Onset Detection in Music Signals", 2005).
/// You cut the frames and take their spectra.
///
/// # Errors
///
/// Returns [`GridError::Width`] if the two spectra have different numbers of bins.
///
/// # Examples
///
/// The first bin doubles, the second falls to zero and the third stays. Only the growth counts:
///
/// ```
/// use tutti_dsp_analysis::spectral_flux;
/// use tutti_spectrum::{Bin, Complex, Spectrum};
///
/// let previous = [1.0f64, 1.0, 1.0];
/// let current = [Complex::new(2.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 1.0)];
/// let flux = spectral_flux(Spectrum::<f64, Bin>::new(&previous), Spectrum::new(&current))?;
/// assert!((flux - 1.0).abs() < 1e-12);
/// # Ok::<(), tutti_spectrum::GridError>(())
/// ```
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

/// Returns the energy of a frame with high frequencies counted more, which favours sharp hits.
///
/// It is `sqrt(sum((k + 1) |X_k|^2))`, where `k` is the bin's number. It is one of the
/// [novelty functions](spectral_flux#the-novelty-functions).
///
/// It follows the high-frequency content of P. Masri (PhD thesis, University of Bristol, 1996) as
/// Bello et al. give it, in weighting energy by the bin number. The added one and the square root
/// are this function's own.
///
/// # Examples
///
/// Bins 0 and 2 with magnitudes 3 and 2:
///
/// ```
/// use tutti_dsp_analysis::high_frequency_content;
/// use tutti_spectrum::{Bin, Complex, Spectrum};
///
/// let bins = [Complex::new(3.0f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 2.0)];
/// let hfc = high_frequency_content(Spectrum::<_, Bin>::new(&bins));
/// assert!((hfc - 21.0f64.sqrt()).abs() < 1e-12); // 1 * 9 + 3 * 4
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

/// Returns the square root of the sum of the squared samples of a frame.
///
/// It is not an RMS level: the sum is not divided by the length, so longer frames read higher. That
/// cancels when comparing frames of one length, as onset detection does. For a level, use
/// [`rms`](crate::rms).
///
/// It is one of the [novelty functions](spectral_flux#the-novelty-functions).
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::spectral_energy;
///
/// assert_eq!(spectral_energy(&[3.0f32, 4.0]), 5.0);
/// ```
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

/// Returns how different a spectrum is from the frame before, counting both growth and loss.
///
/// It is `sqrt(sum((|X_k| - previous_k)^2))`. Unlike [`spectral_flux`] it also reacts when energy
/// moves from one bin to another, as at a change of note. Phase is ignored.
///
/// It is one of the [novelty functions](spectral_flux#the-novelty-functions).
///
/// # Errors
///
/// Returns [`GridError::Width`] if the two spectra have different numbers of bins.
///
/// # Examples
///
/// Energy moving from one bin to the other:
///
/// ```
/// use tutti_dsp_analysis::spectral_distance;
/// use tutti_spectrum::{Bin, Complex, Spectrum};
///
/// let previous = [1.0f64, 0.0];
/// let current = [Complex::new(0.0, 0.0), Complex::new(1.0, 0.0)];
/// let distance = spectral_distance(Spectrum::<f64, Bin>::new(&previous), Spectrum::new(&current))?;
/// assert!((distance - 2f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), tutti_spectrum::GridError>(())
/// ```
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
