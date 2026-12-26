use alloc::vec::Vec;

use tutti_units::{Hz, Real};

use crate::bands::{BandEdgesError, MAX_BANDS, check_range};

/// The highest frequency the Bark functions take, 10 MHz.
pub const BARK_MAX_HZ: f64 = 1.0e7;

/// Returns the position of a frequency on the Bark scale, which follows how the ear groups
/// frequencies.
///
/// One *Bark* is one *critical band*, the range within which the ear blurs tones together. It is 0
/// at 0 Hz and always rises.
///
/// The formula is that of Zwicker and Terhardt, *J. Acoust. Soc. Am.* 68(5), 1980:
/// `13 arctan(0.76 f) + 3.5 arctan((f / 7.5)^2)` with `f` in kHz. It fits the measured bands to 0.2
/// Bark.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::bark;
/// use tutti_units::Hz;
///
/// assert!((bark(Hz::new(1000.0)) - 8.5105).abs() < 1e-4);
/// ```
#[must_use]
pub fn bark(frequency: Hz) -> f64 {
    let khz = frequency.get() / 1000.0;
    let x = khz / 7.5;
    13.0 * Real::atan(0.76 * khz) + 3.5 * Real::atan(x * x)
}

/// Returns the frequency at `z` Bark, the inverse of [`bark`].
///
/// Returns `None` if `z` is not finite, is negative or is above the value of [`BARK_MAX_HZ`]. It
/// searches by halving, as the formula has no closed inverse.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{bark, bark_to_hz};
/// use tutti_units::Hz;
///
/// let f = bark_to_hz(bark(Hz::new(440.0))).unwrap();
/// assert!((f.get() - 440.0).abs() < 1e-6);
/// assert_eq!(bark_to_hz(-1.0), None);
/// ```
#[must_use]
pub fn bark_to_hz(z: f64) -> Option<Hz> {
    if !(z >= 0.0 && z <= bark(Hz::new(BARK_MAX_HZ))) {
        return None;
    }
    let (mut low, mut high) = (0.0, BARK_MAX_HZ);
    // Each step halves the bracket; 200 steps exhaust a double's mantissa from any start.
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if bark(Hz::new(mid)) < z {
            low = mid;
        } else {
            high = mid;
        }
    }
    Some(Hz::new(0.5 * (low + high)))
}

/// Returns the *equivalent rectangular bandwidth* at a frequency: how wide the ear's filter is
/// there.
///
/// It is `24.7 (4.37 f / 1000 + 1)` hertz, after Glasberg and Moore, *Hearing Research* 47, 1990.
///
/// # Examples
///
/// About 133 Hz at 1 kHz:
///
/// ```
/// use tutti_dsp_analysis::erb;
/// use tutti_units::Hz;
///
/// assert!((erb(Hz::new(1000.0)).get() - 132.639).abs() < 1e-9);
/// ```
#[must_use]
pub fn erb(frequency: Hz) -> Hz {
    Hz::new(24.7 * (4.37 * frequency.get() / 1000.0 + 1.0))
}

/// Returns the position of a frequency on the ERB scale: how many [`erb`] widths lie below it.
///
/// It is `21.4 log10(4.37 f / 1000 + 1)`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{erb_rate, erb_rate_to_hz};
/// use tutti_units::Hz;
///
/// assert_eq!(erb_rate(Hz::new(0.0)), 0.0);
/// let back = erb_rate_to_hz(erb_rate(Hz::new(440.0)));
/// assert!((back.get() - 440.0).abs() < 1e-9);
/// ```
#[must_use]
pub fn erb_rate(frequency: Hz) -> f64 {
    21.4 * Real::log10(4.37 * frequency.get() / 1000.0 + 1.0)
}

/// Returns the frequency of a position on the ERB scale, the inverse of [`erb_rate`].
///
/// See [`erb_rate`] for an example.
#[must_use]
pub fn erb_rate_to_hz(rate: f64) -> Hz {
    Hz::new(1000.0 / 4.37 * (Real::powf(10.0, rate / 21.4) - 1.0))
}

/// Checks the range and the count, as the log band edges do.
fn check(low: Hz, high: Hz, count: usize) -> Result<(), BandEdgesError> {
    check_range(low, high)?;
    if count == 0 {
        return Err(BandEdgesError::NoBands);
    }
    if count > MAX_BANDS {
        return Err(BandEdgesError::TooManyBands {
            bands: count,
            max: MAX_BANDS,
        });
    }
    Ok(())
}

/// Returns the edges of `count` bands of equal width on the Bark scale, from `low` to `high`.
///
/// There are `count + 1` edges, and the first and last are exactly `low` and `high`. See [`bark`]
/// for the scale.
///
/// # Errors
///
/// As [`log_band_edges`](crate::log_band_edges), and [`BandEdgesError::Edge`] for a `high` above
/// [`BARK_MAX_HZ`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{bark, bark_band_edges};
/// use tutti_units::Hz;
///
/// let edges = bark_band_edges(Hz::new(100.0), Hz::new(6400.0), 4).unwrap();
/// assert_eq!(edges.len(), 5);
/// let step = bark(edges[1]) - bark(edges[0]);
/// assert!((bark(edges[3]) - bark(edges[2]) - step).abs() < 1e-9);
/// ```
pub fn bark_band_edges(low: Hz, high: Hz, count: usize) -> Result<Vec<Hz>, BandEdgesError> {
    check(low, high, count)?;
    if high.get() > BARK_MAX_HZ {
        return Err(BandEdgesError::Edge(high));
    }
    let (z_lo, z_hi) = (bark(low), bark(high));
    Ok((0..=count)
        .map(|j| match j {
            0 => low,
            j if j == count => high,
            j => {
                let z = z_lo + (z_hi - z_lo) * (j as f64 / count as f64);
                // Inside the bracket of two valid edges, so the inverse exists.
                bark_to_hz(z).unwrap_or(high)
            }
        })
        .collect())
}

/// Returns the edges of `count` bands of equal width on the ERB scale, from `low` to `high`.
///
/// There are `count + 1` edges, and the first and last are exactly `low` and `high`. See
/// [`erb_rate`] for the scale.
///
/// # Errors
///
/// As [`log_band_edges`](crate::log_band_edges).
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::erb_band_edges;
/// use tutti_units::Hz;
///
/// let edges = erb_band_edges(Hz::new(50.0), Hz::new(8000.0), 32).unwrap();
/// assert_eq!(edges.len(), 33);
/// assert_eq!(edges[32], Hz::new(8000.0));
/// ```
pub fn erb_band_edges(low: Hz, high: Hz, count: usize) -> Result<Vec<Hz>, BandEdgesError> {
    check(low, high, count)?;
    let (e_lo, e_hi) = (erb_rate(low), erb_rate(high));
    Ok((0..=count)
        .map(|j| match j {
            0 => low,
            j if j == count => high,
            j => erb_rate_to_hz(e_lo + (e_hi - e_lo) * (j as f64 / count as f64)),
        })
        .collect())
}

#[cfg(test)]
mod tests;
