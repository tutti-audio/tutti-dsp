use tutti_spectrum::{Bin, Spectrum};
use tutti_units::{Hz, Normalized, Real};

/// Power below this share of the frame's mean power is treated as this much
/// when taking a logarithm (-120 dB), so empty bins do not send the geometric
/// mean to zero by an amount that depends on the bin count. Relative, so a quiet
/// frame reads the same as a loud one.
pub(crate) const RELATIVE_POWER_FLOOR: f64 = 1e-12;

/// Returns the "centre of mass" of a spectrum, a measure of how bright a sound is.
///
/// It is the average frequency, weighted by magnitude. A bass note has a low centroid and a cymbal
/// a high one. `bin_width` is the spacing of the bins, `sample_rate / frame_length`.
///
/// A silent spectrum, or one with a NaN or an infinity, reads 0 Hz.
///
/// # Examples
///
/// All the energy in bin 10, at 100 Hz a bin:
///
/// ```
/// use tutti_dsp_analysis::spectral_centroid;
/// use tutti_spectrum::Spectrum;
/// use tutti_units::Hz;
///
/// let mut magnitudes = [0.0f32; 64];
/// magnitudes[10] = 2.0;
/// assert_eq!(spectral_centroid(Spectrum::new(&magnitudes), Hz::new(100.0)), Hz::new(1000.0));
/// ```
pub fn spectral_centroid<F: Real>(magnitudes: Spectrum<'_, F, Bin>, bin_width: Hz) -> Hz {
    let (weighted, total) =
        magnitudes
            .iter()
            .enumerate()
            .fold((0.0f64, 0.0f64), |(w, t), (k, &m)| {
                let m: f64 = m.into();
                (w + k as f64 * m, t + m)
            });
    if total.is_finite() && total > 0.0 {
        Hz::new(weighted / total * bin_width.get())
    } else {
        Hz::ZERO
    }
}

/// Returns how much a spectrum is like noise (1) rather than a few tones (near 0).
///
/// It is the geometric mean of the power spectrum over its arithmetic mean, also called Wiener
/// entropy. It does not depend on the level.
///
/// Bins below `1e-12` of the mean power count as that much. A silent spectrum, or one with a NaN or
/// an infinity, reads 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::spectral_flatness;
/// use tutti_spectrum::Spectrum;
///
/// assert!((spectral_flatness(Spectrum::new(&[1.0f32; 64])).get() - 1.0).abs() < 1e-12);
/// let mut tone = [0.0f32; 64];
/// tone[10] = 1.0;
/// assert!(spectral_flatness(Spectrum::new(&tone)).get() < 1e-6);
/// ```
pub fn spectral_flatness<F: Real>(magnitudes: Spectrum<'_, F, Bin>) -> Normalized {
    if magnitudes.is_empty() {
        return Normalized::clamped(0.0);
    }
    let power = |m: F| {
        let m = m.into();
        m * m
    };
    let mean: f64 =
        magnitudes.iter().map(|&m| power(m)).sum::<f64>() / magnitudes.len().get() as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return Normalized::clamped(0.0);
    }
    let floor = mean * RELATIVE_POWER_FLOOR;
    let mean_log: f64 = magnitudes
        .iter()
        .map(|&m| Real::ln(power(m).max(floor)))
        .sum::<f64>()
        / magnitudes.len().get() as f64;
    // Both means in the log domain: exp(mean_log) / mean.
    Normalized::clamped(Real::exp(mean_log - Real::ln(mean)))
}

/// Returns the frequency below which a given share of the energy lies.
///
/// A common share is 0.85, which tells you where most of the sound ends. The result is the
/// frequency of the first bin at which the running sum of squared magnitudes reaches the share. At
/// 1.0 it is the highest bin that holds any energy.
///
/// A silent spectrum, or one with a NaN or an infinity, reads 0 Hz.
///
/// # Examples
///
/// Two equal peaks, at 200 Hz and 600 Hz:
///
/// ```
/// use tutti_dsp_analysis::spectral_rolloff;
/// use tutti_spectrum::Spectrum;
/// use tutti_units::{Hz, Normalized};
///
/// let mut magnitudes = [0.0f32; 16];
/// (magnitudes[2], magnitudes[6]) = (1.0, 1.0);
/// let half = |share| {
///     spectral_rolloff(Spectrum::new(&magnitudes), Hz::new(100.0), Normalized::new(share).unwrap())
/// };
/// assert_eq!(half(0.5), Hz::new(200.0));
/// assert_eq!(half(0.85), Hz::new(600.0));
/// ```
pub fn spectral_rolloff<F: Real>(
    magnitudes: Spectrum<'_, F, Bin>,
    bin_width: Hz,
    fraction: Normalized,
) -> Hz {
    let energy = |m: F| {
        let m = m.into();
        m * m
    };
    let total: f64 = magnitudes.iter().map(|&m| energy(m)).sum();
    if !total.is_finite() || total <= 0.0 {
        return Hz::new(0.0);
    }
    let target = total * fraction.get();
    let mut running = 0.0f64;
    let mut last_active = 0usize;
    for (k, &m) in magnitudes.iter().enumerate() {
        if m > F::ZERO {
            last_active = k;
        }
        running += energy(m);
        if running >= target {
            break;
        }
    }
    // The bin that crossed the target, or, if the float sum fell a hair short
    // of the total at a full share, the last one that holds energy.
    Hz::new(last_active as f64 * bin_width.get())
}

/// The magnitudes' sum, when it is finite and above zero: the spectrum has a shape only then.
fn magnitude_total<F: Real>(magnitudes: Spectrum<'_, F, Bin>) -> Option<f64> {
    let total: f64 = magnitudes.iter().map(|&m| m.into()).sum();
    (total.is_finite() && total > 0.0).then_some(total)
}

/// Returns how widely a spectrum spreads around its centroid.
///
/// It is 0 for a single bin and grows as the energy spreads out:
/// `sqrt(sum(m_k (f_k - c)^2) / sum(m_k))`, with `c` the [`spectral_centroid`] (the spectral spread
/// of Klapuri and Davy, 2006, and librosa's `spectral_bandwidth` at `p = 2`).
///
/// It does not depend on the level. A silent spectrum, or one with a NaN or an infinity, reads 0
/// Hz.
///
/// # Examples
///
/// Two equal peaks 200 Hz either side of 400 Hz:
///
/// ```
/// use tutti_dsp_analysis::spectral_bandwidth;
/// use tutti_spectrum::Spectrum;
/// use tutti_units::Hz;
///
/// let mut magnitudes = [0.0f32; 16];
/// (magnitudes[2], magnitudes[6]) = (1.0, 1.0);
/// assert_eq!(spectral_bandwidth(Spectrum::new(&magnitudes), Hz::new(100.0)), Hz::new(200.0));
/// ```
pub fn spectral_bandwidth<F: Real>(magnitudes: Spectrum<'_, F, Bin>, bin_width: Hz) -> Hz {
    let Some(total) = magnitude_total(magnitudes) else {
        return Hz::ZERO;
    };
    let centre = spectral_centroid(magnitudes, Hz::new(1.0)).get();
    let spread: f64 = magnitudes
        .iter()
        .enumerate()
        .map(|(k, &m)| {
            let d = k as f64 - centre;
            m.into() * d * d
        })
        .sum();
    Hz::new(Real::sqrt(spread / total) * bin_width.get())
}

/// Returns the peak of a spectrum over its mean: how much one bin stands out.
///
/// It is 1 for a flat spectrum and the number of bins for a single bin (the spectral crest of
/// Peeters, 2004, over the whole band). It does not depend on the level.
///
/// A silent or empty spectrum, or one with a NaN or an infinity, reads 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::spectral_crest;
/// use tutti_spectrum::Spectrum;
///
/// assert_eq!(spectral_crest(Spectrum::new(&[1.0f32; 8])), 1.0);
/// let mut tone = [0.0f32; 8];
/// tone[3] = 1.0;
/// assert_eq!(spectral_crest(Spectrum::new(&tone)), 8.0);
/// ```
pub fn spectral_crest<F: Real>(magnitudes: Spectrum<'_, F, Bin>) -> f64 {
    let Some(total) = magnitude_total(magnitudes) else {
        return 0.0;
    };
    let peak = magnitudes.iter().map(|&m| m.into()).fold(0.0f64, f64::max);
    peak * magnitudes.len().get() as f64 / total
}

/// Returns how a spectrum tilts: negative if it falls towards high frequencies, as most sound does.
///
/// It is the slope of the straight line that best fits magnitude against frequency, in magnitude
/// per hertz: `sum((f_k - mean f)(m_k - mean m)) / sum((f_k - mean f)^2)`.
///
/// It grows with the level of the spectrum. Peeters (2004) divides it by the sum of magnitudes to
/// remove that, which this does not do.
///
/// Fewer than two bins, a silent spectrum, or one with a NaN or an infinity, read 0.
///
/// # Examples
///
/// Magnitudes that fall by 1 for each bin of 100 Hz:
///
/// ```
/// use tutti_dsp_analysis::spectral_slope;
/// use tutti_spectrum::Spectrum;
/// use tutti_units::Hz;
///
/// let falling = [3.0f32, 2.0, 1.0, 0.0];
/// assert!((spectral_slope(Spectrum::new(&falling), Hz::new(100.0)) + 0.01).abs() < 1e-12);
/// ```
pub fn spectral_slope<F: Real>(magnitudes: Spectrum<'_, F, Bin>, bin_width: Hz) -> f64 {
    let n = magnitudes.len().get();
    if n < 2 || magnitude_total(magnitudes).is_none() {
        return 0.0;
    }
    let mean_k = (n - 1) as f64 / 2.0;
    let mean_m = magnitudes.iter().map(|&m| m.into()).sum::<f64>() / n as f64;
    let (cross, spread) =
        magnitudes
            .iter()
            .enumerate()
            .fold((0.0f64, 0.0f64), |(c, s), (k, &m)| {
                let d = k as f64 - mean_k;
                (c + d * (m.into() - mean_m), s + d * d)
            });
    cross / spread / bin_width.get()
}

#[cfg(test)]
mod tests;
