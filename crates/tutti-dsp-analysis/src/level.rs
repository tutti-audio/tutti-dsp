use tutti_units::{Amplitude, Real};

/// The partial sums of [`rms`].
const PARTIALS: usize = 8;

/// Returns the RMS level of a block: how strong it is on average.
///
/// RMS means *root mean square*: square every sample, take the mean and then the square root,
/// `sqrt(sum(x^2) / n)`. A full-scale sine reads `1/sqrt(2)` and a constant `c` reads `|c|`.
///
/// An empty block reads [`Amplitude::SILENT`].
///
/// This is not loudness in LUFS (ITU-R BS.1770), which also weights frequencies and skips quiet
/// parts.
///
/// A NaN in the block reads as [`Amplitude::SILENT`] and an infinity as [`Amplitude::MAX`]. To tell
/// these apart from real levels, check the samples first.
///
/// The squares are summed in `f64`, so long blocks stay exact. It does not allocate.
///
/// # Examples
///
/// A square wave at half scale has an RMS level of one half:
///
/// ```
/// use tutti_dsp_analysis::rms;
///
/// assert_eq!(rms(&[0.5f32, -0.5, 0.5, -0.5]).get(), 0.5);
/// assert_eq!(rms::<f32>(&[]).get(), 0.0);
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
