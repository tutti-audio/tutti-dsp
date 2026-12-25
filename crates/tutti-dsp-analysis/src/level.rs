use tutti_units::{Amplitude, Real};

/// The partial sums of [`rms`].
const PARTIALS: usize = 8;

/// The root-mean-square (RMS) level of `x`, one channel: the square root of the mean of the
/// squares, `sqrt(sum(x^2) / n)`. A full-scale sine reads `1/sqrt(2)` and a constant `c` reads
/// `|c|`. An empty block is [`Amplitude::SILENT`].
///
/// The squares are summed in `f64` whatever the block's float, so a long block does not lose its
/// low bits to the running total. An [`Amplitude`] is never NaN or infinite, so a NaN in `x` reads
/// as [`Amplitude::SILENT`] and an infinity as [`Amplitude::MAX`]; a caller that must tell them
/// apart checks the block for a non-finite sample first.
///
/// # Examples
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
    let square = |s: F| {
        let v: f64 = s.into();
        v * v
    };
    // A serial sum waits for each addition before the next; partial sums do not wait for each
    // other, and the compiler runs them side by side.
    let (groups, rest) = x.as_chunks::<PARTIALS>();
    let mut partial = [0.0f64; PARTIALS];
    for group in groups {
        for (sum, &s) in partial.iter_mut().zip(group) {
            *sum += square(s);
        }
    }
    let sum = partial.iter().sum::<f64>() + rest.iter().map(|&s| square(s)).sum::<f64>();
    Amplitude::clamped(Real::sqrt(sum / x.len() as f64))
}

#[cfg(test)]
mod tests;
