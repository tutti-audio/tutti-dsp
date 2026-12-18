//! The key of a chroma by correlation with key profiles (the Krumhansl-Schmuckler method).
//!
//! The mean chroma of a piece is correlated (Pearson) with a major and a minor key profile
//! rotated to each of the twelve tonics: 24 correlations, the highest of which names the key.
//! Pearson correlation ignores the level and the offset of the chroma, so loudness and a noise
//! floor do not move the result. It is undefined for a chroma with no spread, which is why
//! silence and a flat chroma are an error and not an arbitrary key.
//!
//! The profiles are probe-tone ratings, one value per pitch class from the tonic, so the profile
//! of a key is the rating of the tonic, the semitone above it, and so on up the octave.

use tutti_music::{Key, Mode, PitchClass};
use tutti_spectrum::{GridView, PitchClass as Class, Spectrum, SpectrumMut};
use tutti_units::{Bipolar, Normalized, Real};

/// A chroma whose spread is under this fraction of its mean is flat: the 24 profiles would
/// correlate alike, down to rounding.
const FLAT: f64 = 1e-6;

/// Krumhansl and Kessler's major-key probe-tone profile: C. L. Krumhansl and E. J. Kessler,
/// "Tracing the dynamic changes in perceived tonal organization in a spatial representation of
/// musical keys", *Psychological Review* 89(4), 1982, pp. 334-368. The values are those printed
/// under the bars of Fig. 1, p. 68, of D. Temperley, "What's key for key? The Krumhansl-Schmuckler
/// key-finding algorithm reconsidered", *Music Perception* 17(1), 1999, whose caption credits
/// "Data from Krumhansl, 1990, p. 80" (C. L. Krumhansl, *Cognitive Foundations of Musical
/// Pitch*, Oxford University Press).
const KRUMHANSL_MAJOR: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
/// Krumhansl and Kessler's minor-key probe-tone profile, from the same table.
const KRUMHANSL_MINOR: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];
/// Temperley's major-key profile: D. Temperley, "What's key for key? The Krumhansl-Schmuckler
/// key-finding algorithm reconsidered", *Music Perception* 17(1), 1999, pp. 65-100, Fig. 4,
/// p. 74. They are not the Kostka-Payne corpus profiles.
const TEMPERLEY_MAJOR: [f64; 12] = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0];
/// Temperley's minor-key profile, from the same figure.
const TEMPERLEY_MINOR: [f64; 12] = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0];

/// The ratings a chroma is correlated with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum KeyProfile {
    /// The probe-tone ratings of Krumhansl and Kessler (1982), as printed in Temperley (1999), Fig. 1.
    #[default]
    Krumhansl,
    /// Temperley's profiles (1999), which weigh the scale degrees more evenly and read minor keys
    /// better.
    Temperley,
}

impl KeyProfile {
    /// The ratings of `mode` from the tonic up: twelve values, one per semitone above the tonic.
    #[must_use]
    pub fn ratings(self, mode: Mode) -> &'static [f64; 12] {
        match (self, mode) {
            (Self::Krumhansl, Mode::Major) => &KRUMHANSL_MAJOR,
            (Self::Krumhansl, Mode::Minor) => &KRUMHANSL_MINOR,
            (Self::Temperley, Mode::Major) => &TEMPERLEY_MAJOR,
            (Self::Temperley, Mode::Minor) => &TEMPERLEY_MINOR,
        }
    }
}

/// What [`estimate_key`] refuses a chroma for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum KeyError {
    /// A column is NaN or infinite.
    #[error("the chroma holds a NaN or an infinity")]
    NonFiniteInput,
    /// A column is negative: a chroma is a sum of energies.
    #[error("the chroma holds a negative value")]
    NegativeInput,
    /// The chroma is silent or flat: all 24 keys correlate alike.
    #[error("the chroma has no spread, so no key fits it better than another")]
    NoTonalContent,
}

/// The best key, how sure the estimate is, and the second best.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyEstimate {
    /// The key whose profile correlates best.
    pub key: Key,
    /// The Pearson correlation of the chroma with that key's profile.
    pub correlation: Bipolar,
    /// How far the best correlation `r1` is ahead of the runner-up's `r2`, as the share of the
    /// distance from `r2` to a perfect fit that it closes: `(r1 - r2) / (1 - r2)`. 1 for a chroma
    /// that is exactly a key's profile, 0 for a tie, and low for a pair of closely related keys (a
    /// major key and its relative minor share seven notes) or a chroma that fits nothing.
    pub confidence: Normalized,
    /// The second best key.
    pub runner_up: Key,
}

/// `v` less its mean, and the length of that vector.
fn center(v: &[f64; 12]) -> ([f64; 12], f64) {
    let mean = v.iter().sum::<f64>() / 12.0;
    let c = v.map(|x| x - mean);
    let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
    (c, norm)
}

fn key_at(index: usize) -> Key {
    Key {
        tonic: PitchClass::from_semitones_above_c((index % 12) as u8),
        mode: if index < 12 { Mode::Major } else { Mode::Minor },
    }
}

/// The key of a chroma, usually the mean of a chromagram ([`mean_chroma`]): the best of the 24
/// keys by Pearson correlation with `profile`, with the runner-up and a confidence.
///
/// The correlation is read at `f64` whatever the float, and a tie goes to major before minor,
/// then to the lower tonic. It allocates nothing.
///
/// # Examples
///
/// ```
/// use tutti_dsp_tonal::{KeyProfile, estimate_key};
/// use tutti_music::{Key, Mode, PitchClass};
/// use tutti_spectrum::Spectrum;
///
/// // The notes of the C major scale, each once.
/// let scale = [1.0f64, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
/// let estimate = estimate_key(KeyProfile::Krumhansl, Spectrum::of_classes(&scale))?;
/// assert_eq!(estimate.key, Key { tonic: PitchClass::C, mode: Mode::Major });
/// # Ok::<(), tutti_dsp_tonal::KeyError>(())
/// ```
///
/// # Errors
///
/// [`KeyError::NonFiniteInput`] for a NaN or an infinity, [`KeyError::NegativeInput`] for a
/// negative column, and [`KeyError::NoTonalContent`] when the chroma is silent or flat.
pub fn estimate_key<F: Real>(
    profile: KeyProfile,
    chroma: Spectrum<'_, F, Class>,
) -> Result<KeyEstimate, KeyError> {
    let mut x = [0.0f64; 12];
    for (slot, &v) in x.iter_mut().zip(chroma.iter()) {
        *slot = v.into();
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(KeyError::NonFiniteInput);
    }
    if x.iter().any(|&v| v < 0.0) {
        return Err(KeyError::NegativeInput);
    }
    let (centered, norm) = center(&x);
    let level = x.iter().sum::<f64>() / 12.0;
    if norm <= FLAT * level * 12.0f64.sqrt() {
        return Err(KeyError::NoTonalContent);
    }

    // `scores[i]` for `i < 12` is major on tonic `i`, then minor.
    let mut scores = [0.0f64; 24];
    for (mode_index, mode) in [Mode::Major, Mode::Minor].into_iter().enumerate() {
        let (p, p_norm) = center(profile.ratings(mode));
        for tonic in 0..12 {
            let dot: f64 = (0..12)
                .map(|i| centered[i] * p[(i + 12 - tonic) % 12])
                .sum();
            scores[mode_index * 12 + tonic] = dot / (norm * p_norm);
        }
    }

    let (mut best, mut second) = (0, 1);
    if scores[1] > scores[0] {
        (best, second) = (1, 0);
    }
    for i in 2..scores.len() {
        if scores[i] > scores[best] {
            (best, second) = (i, best);
        } else if scores[i] > scores[second] {
            second = i;
        }
    }
    let (r1, r2) = (scores[best], scores[second]);
    let confidence = if r2 < 1.0 {
        Normalized::clamped((r1 - r2) / (1.0 - r2))
    } else {
        Normalized::clamped(0.0)
    };
    Ok(KeyEstimate {
        key: key_at(best),
        correlation: Bipolar::clamped(r1),
        confidence,
        runner_up: key_at(second),
    })
}

/// The mean of the frames of a chromagram, per pitch class, written into `out`; all zero for no
/// frames.
///
/// The sum is taken at `f64`. A frame with a NaN or an infinity makes that column NaN, which
/// [`estimate_key`] refuses.
pub fn mean_chroma<F: Real>(
    chromagram: GridView<'_, F, Class>,
    mut out: SpectrumMut<'_, F, Class>,
) {
    let mut sum = [0.0f64; 12];
    for row in chromagram.rows() {
        for (s, &v) in sum.iter_mut().zip(row.iter()) {
            *s += v.into();
        }
    }
    let n = chromagram.frames().get().max(1) as f64;
    for (slot, s) in out.as_mut_slice().iter_mut().zip(sum) {
        *slot = F::from_design(s / n);
    }
}

#[cfg(test)]
mod tests;
