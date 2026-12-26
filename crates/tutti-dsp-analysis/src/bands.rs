use alloc::vec::Vec;

use tutti_units::{Hz, Real};

/// The most bands the band-edge functions make: 65,536.
pub const MAX_BANDS: usize = 1 << 16;

/// The reason band edges could not be made.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BandEdgesError {
    /// An end of the range is not positive and finite, as a logarithmic axis has no zero.
    ///
    /// [`bark_band_edges`](crate::bark_band_edges) also gives it for a top above
    /// [`BARK_MAX_HZ`](crate::BARK_MAX_HZ).
    #[error("the edge {0:?} is not positive and finite")]
    Edge(Hz),
    /// The top of the range is not above the bottom.
    #[error("the range {low:?} to {high:?} is empty: the top is not above the bottom")]
    Unordered {
        /// The bottom of the range.
        low: Hz,
        /// The top of the range.
        high: Hz,
    },
    /// Zero bands, or zero bands an octave, were asked for.
    #[error("no bands asked for")]
    NoBands,
    /// More bands than [`MAX_BANDS`] were asked for.
    #[error("{bands} bands asked for; the most is {max}")]
    TooManyBands {
        /// The bands asked for.
        bands: usize,
        /// [`MAX_BANDS`].
        max: usize,
    },
}

/// Checks that `low` and `high` are positive, finite and ordered.
pub(crate) fn check_range(low: Hz, high: Hz) -> Result<(), BandEdgesError> {
    for edge in [low, high] {
        if !(edge.get().is_finite() && edge.get() > 0.0) {
            return Err(BandEdgesError::Edge(edge));
        }
    }
    if high <= low {
        return Err(BandEdgesError::Unordered { low, high });
    }
    Ok(())
}

/// Returns the edges of `count` bands from `low` to `high`, each the same number of notes wide.
///
/// Each edge is the same ratio above the one before, `low * (high / low)^(j / count)`, which is how
/// we hear pitch. There are `count + 1` edges.
///
/// # Errors
///
/// - [`BandEdgesError::Edge`] for an end that is not positive and finite.
/// - [`BandEdgesError::Unordered`] if `high` is not above `low`.
/// - [`BandEdgesError::NoBands`] for a `count` of 0.
/// - [`BandEdgesError::TooManyBands`] past [`MAX_BANDS`].
///
/// # Examples
///
/// Two bands from 100 Hz to 10 kHz meet at 1 kHz:
///
/// ```
/// use tutti_dsp_analysis::log_band_edges;
/// use tutti_units::Hz;
///
/// let edges = log_band_edges(Hz::new(100.0), Hz::new(10_000.0), 2).unwrap();
/// assert_eq!(edges.len(), 3);
/// assert!((edges[1].get() - 1000.0).abs() < 1e-9);
/// ```
pub fn log_band_edges(low: Hz, high: Hz, count: usize) -> Result<Vec<Hz>, BandEdgesError> {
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
    let (low, high) = (low.get(), high.get());
    Ok((0..=count)
        .map(|j| Hz::new(low * Real::powf(high / low, j as f64 / count as f64)))
        .collect())
}

/// Returns the edges of bands that are each a fraction of an octave wide, from `low` upwards.
///
/// An *octave* is a doubling of frequency, and `per_octave` of 3 gives third-octave bands. Edge `j`
/// is `low * 2^(j / per_octave)`. A band that would end above `high` is left out. If not even one
/// fits, the result is empty.
///
/// # Errors
///
/// - [`BandEdgesError::Edge`] for an end that is not positive and finite.
/// - [`BandEdgesError::Unordered`] if `high` is not above `low`.
/// - [`BandEdgesError::NoBands`] for a `per_octave` of 0.
/// - [`BandEdgesError::TooManyBands`] past [`MAX_BANDS`].
///
/// # Examples
///
/// Two whole octaves fit in 100 to 500 Hz, and a third would end at 800:
///
/// ```
/// use tutti_dsp_analysis::octave_band_edges;
/// use tutti_units::Hz;
///
/// let edges = octave_band_edges(Hz::new(100.0), Hz::new(500.0), 1).unwrap();
/// assert_eq!(edges, [Hz::new(100.0), Hz::new(200.0), Hz::new(400.0)]);
/// ```
pub fn octave_band_edges(low: Hz, high: Hz, per_octave: usize) -> Result<Vec<Hz>, BandEdgesError> {
    check_range(low, high)?;
    if per_octave == 0 {
        return Err(BandEdgesError::NoBands);
    }
    let n = per_octave as f64;
    // The count is checked as a float first: a range of `2^1000` octaves saturates a cast.
    let bands = Real::floor(n * Real::log2(high.get() / low.get()) + 1e-9);
    if bands > MAX_BANDS as f64 {
        return Err(BandEdgesError::TooManyBands {
            bands: if bands < usize::MAX as f64 {
                bands as usize
            } else {
                usize::MAX
            },
            max: MAX_BANDS,
        });
    }
    let bands = bands as usize;
    if bands == 0 {
        return Ok(Vec::new());
    }
    let low = low.get();
    Ok((0..=bands)
        .map(|j| Hz::new(low * Real::exp2(j as f64 / n)))
        .collect())
}

#[cfg(test)]
mod tests;
