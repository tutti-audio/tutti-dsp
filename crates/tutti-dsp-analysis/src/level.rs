//! The root-mean-square level of a block.

use tutti_units::{Amplitude, Real};

/// The root-mean-square (RMS) level of `x`, one channel: the square root of the mean of the
/// squares, `sqrt(sum(x^2) / n)`. A full-scale sine reads `1/sqrt(2)` and a constant `c` reads
/// `|c|`. An empty block is [`Amplitude::SILENT`].
///
/// The squares are summed in `f64` whatever the block's float, so a long block does not lose its
/// low bits to the running total. An [`Amplitude`] is never NaN or infinite, so a NaN in `x` reads
/// as [`Amplitude::SILENT`] and an infinity as [`Amplitude::MAX`], as a key's level does; a caller that must tell them apart checks the block for a non-finite
/// sample first.
///
/// ```
/// use tutti_dsp_analysis::rms;
///
/// assert_eq!(rms(&[0.5f32; 64]).get(), 0.5);
/// ```
#[must_use]
pub fn rms<F: Real>(x: &[F]) -> Amplitude {
    if x.is_empty() {
        return Amplitude::SILENT;
    }
    let sum: f64 = x
        .iter()
        .map(|&s| {
            let v: f64 = s.into();
            v * v
        })
        .sum();
    Amplitude::clamped(libm::sqrt(sum / x.len() as f64))
}

#[cfg(test)]
mod tests;
