use alloc::vec::Vec;

use tutti_units::{Hz, Real};

use crate::bands::{BandEdgesError, MAX_BANDS, check_range};

/// The highest frequency the Bark conversions accept, 10 MHz: the function tends to
/// `16.5 * pi / 2` Bark and has no resolution beyond it.
pub const BARK_MAX_HZ: f64 = 1.0e7;

/// The critical-band rate of `frequency` in Bark (Zwicker and Terhardt, 1980); `0.0` at 0 Hz and
/// strictly increasing.
///
/// It is the critical-band rate of Zwicker and Terhardt (1980), *J. Acoust. Soc. Am.* 68(5),
/// pp. 1523-1525, in the analytic form
/// `z = 13 arctan(0.76 f) + 3.5 arctan((f / 7.5)^2)` with `f` in kHz. It fits the tabulated
/// critical bands to 0.2 Bark. It is not invertible in closed form: [`bark_to_hz`] bisects it,
/// which is exact to the float because the function is strictly increasing.
///
/// The Bark and ERB-rate scales also give band edges equally spaced on them:
/// [`bark_band_edges`] and [`erb_band_edges`].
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

/// The frequency of `z` Bark, the inverse of [`bark`], or `None` for a `z` that is not finite,
/// negative or above the rate of [`BARK_MAX_HZ`].
///
/// It bisects [`bark`], which is exact to the float because that function is strictly increasing.
///
/// ```
/// use tutti_dsp_analysis::{bark, bark_to_hz};
/// use tutti_units::Hz;
///
/// let f = bark_to_hz(bark(Hz::new(440.0))).unwrap();
/// assert!((f.get() - 440.0).abs() < 1e-6);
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

/// The equivalent rectangular bandwidth at `frequency` (Glasberg and Moore, 1990),
/// `24.7 (4.37 f / 1000 + 1)`.
///
/// It is the equivalent rectangular bandwidth of Glasberg and Moore (1990), *Hearing
/// Research* 47, pp. 103-138, `ERB = 24.7 (4.37 f + 1)` with `f` in kHz. [`erb_rate`] is the
/// number of ERBs below `f`, `21.4 log10(4.37 f + 1)`, which has a closed-form inverse,
/// [`erb_rate_to_hz`].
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

/// The ERB-rate of `frequency`, the number of ERBs below it: `21.4 log10(4.37 f / 1000 + 1)`.
#[must_use]
pub fn erb_rate(frequency: Hz) -> f64 {
    21.4 * Real::log10(4.37 * frequency.get() / 1000.0 + 1.0)
}

/// The frequency of an ERB-rate, the inverse of [`erb_rate`].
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

/// The `count + 1` edges of `count` bands of equal width on the Bark scale from `low` to `high`;
/// the first edge is `low` and the last `high`, exactly.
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

/// The `count + 1` edges of `count` bands of equal width on the ERB-rate scale from `low` to `high`;
/// the first edge is `low` and the last `high`, exactly.
///
/// # Errors
///
/// As [`log_band_edges`](crate::log_band_edges).
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{erb_band_edges, erb_rate};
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
