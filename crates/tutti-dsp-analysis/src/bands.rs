//! Band edges on a logarithmic frequency axis: equal ratios between neighbours.

use alloc::vec::Vec;

use tutti_units::{Hz, Real};

/// The most bands either edge function builds: `2^16`.
pub const MAX_BANDS: usize = 1 << 16;

/// Why a range of band edges is not built.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BandEdgesError {
    /// An edge of the range that is not positive and finite: a logarithmic axis has no zero.
    #[error("the edge {0:?} is not positive and finite")]
    Edge(Hz),
    /// A range whose top is not above its bottom.
    #[error("the range {lo:?} to {hi:?} is empty: the top is not above the bottom")]
    Unordered {
        /// The bottom of the range.
        lo: Hz,
        /// The top of the range.
        hi: Hz,
    },
    /// No bands, or no bands to the octave.
    #[error("no bands asked for")]
    NoBands,
    /// More bands than [`MAX_BANDS`].
    #[error("{bands} bands asked for; the most is {max}")]
    TooManyBands {
        /// The bands the range holds.
        bands: usize,
        /// The most built, [`MAX_BANDS`].
        max: usize,
    },
}

/// Checks that `lo` and `hi` are positive, finite and ordered.
pub(crate) fn check_range(lo: Hz, hi: Hz) -> Result<(), BandEdgesError> {
    for edge in [lo, hi] {
        if !(edge.get().is_finite() && edge.get() > 0.0) {
            return Err(BandEdgesError::Edge(edge));
        }
    }
    if hi <= lo {
        return Err(BandEdgesError::Unordered { lo, hi });
    }
    Ok(())
}

/// The `count + 1` edges of `count` bands of equal width on a log axis from
/// `lo` to `hi`: edge `j` is `lo * (hi / lo)^(j / count)`, so the first is `lo`
/// and the last `hi`, up to the rounding of the power.
///
/// # Errors
///
/// [`BandEdgesError::Edge`] for an edge that is not positive and finite,
/// [`BandEdgesError::Unordered`] when `hi` is not above `lo`, [`BandEdgesError::NoBands`] for a
/// `count` of zero and [`BandEdgesError::TooManyBands`] past [`MAX_BANDS`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::log_band_edges;
/// use tutti_units::Hz;
///
/// let edges = log_band_edges(Hz::new(100.0), Hz::new(10_000.0), 2).unwrap();
/// assert_eq!(edges.len(), 3);
/// assert!((edges[1].get() - 1000.0).abs() < 1e-9);
/// ```
pub fn log_band_edges(lo: Hz, hi: Hz, count: usize) -> Result<Vec<Hz>, BandEdgesError> {
    check_range(lo, hi)?;
    if count == 0 {
        return Err(BandEdgesError::NoBands);
    }
    if count > MAX_BANDS {
        return Err(BandEdgesError::TooManyBands {
            bands: count,
            max: MAX_BANDS,
        });
    }
    let (lo, hi) = (lo.get(), hi.get());
    Ok((0..=count)
        .map(|j| Hz::new(lo * Real::powf(hi / lo, j as f64 / count as f64)))
        .collect())
}

/// The edges of the whole fractional-octave bands that fit from `lo` up to `hi`,
/// `per_octave` to the octave: edge `j` is `lo * 2^(j / per_octave)`, for `j` up
/// to the number of whole bands, `floor(per_octave * log2(hi / lo))`. A band
/// that would end past `hi` is left off, so the last edge is at or below it.
///
/// No edges at all (an empty vector) when not even one band fits.
///
/// # Errors
///
/// [`BandEdgesError::Edge`] for an edge that is not positive and finite,
/// [`BandEdgesError::Unordered`] when `hi` is not above `lo`, [`BandEdgesError::NoBands`] for a
/// `per_octave` of zero and [`BandEdgesError::TooManyBands`] when the range holds more than
/// [`MAX_BANDS`] bands.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::octave_band_edges;
/// use tutti_units::Hz;
///
/// // Two whole octaves fit in 100..=500 (a third would end at 800).
/// let edges = octave_band_edges(Hz::new(100.0), Hz::new(500.0), 1).unwrap();
/// assert_eq!(edges, [Hz::new(100.0), Hz::new(200.0), Hz::new(400.0)]);
/// ```
pub fn octave_band_edges(lo: Hz, hi: Hz, per_octave: usize) -> Result<Vec<Hz>, BandEdgesError> {
    check_range(lo, hi)?;
    if per_octave == 0 {
        return Err(BandEdgesError::NoBands);
    }
    let n = per_octave as f64;
    // The count is checked as a float first: a range of `2^1000` octaves saturates a cast.
    let bands = Real::floor(n * libm::log2(hi.get() / lo.get()) + 1e-9);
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
    let lo = lo.get();
    Ok((0..=bands)
        .map(|j| Hz::new(lo * Real::exp2(j as f64 / n)))
        .collect())
}

#[cfg(test)]
mod tests;
