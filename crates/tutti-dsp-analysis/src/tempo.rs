use alloc::vec::Vec;

use tutti_spectrum::{FrameCount, FrameIndex, Series};
use tutti_units::{Bpm, Normalized, Real, SampleRate, Unit};

use crate::finite::first_non_finite;
use crate::{local_maxima, parabolic_peak};

/// A curve with less relative spread than this is flat: `hi - lo` is compared with
/// `FLAT * max(|hi|, |lo|)`, and one `f64` epsilon is one ulp of the level, so a curve that is
/// constant up to last-bit rounding reads flat.
const FLAT: f64 = f64::EPSILON;

const DEFAULT_MIN: Bpm = Bpm::new(60.0).unwrap();
const DEFAULT_MAX: Bpm = Bpm::new(200.0).unwrap();
const DEFAULT_CENTRE: Bpm = Bpm::new(120.0).unwrap();

/// How firmly [`estimate_tempo`] prefers tempos near the centre of its [`TempoConfig`], in octaves.
///
/// An *octave* of tempo is a factor of two. The preference falls to `exp(-1/2)` one spread from the
/// centre. A small spread keeps to the centre's octave, and a large one lets the curve decide. The
/// default is 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::PriorSpread;
///
/// assert_eq!(PriorSpread::default().get(), 1.0);
/// assert_eq!(PriorSpread::new(0.5).map(PriorSpread::get), Some(0.5));
/// assert_eq!(PriorSpread::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = f64::MIN_POSITIVE, max = f64::MAX, neutral = 1.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PriorSpread(f64);

/// Which tempos [`estimate_tempo`] searches and prefers.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TempoConfig {
    /// The slowest tempo searched, in beats per minute. The estimate stays within `min..=max`.
    pub min: Bpm,
    /// The fastest tempo searched, above `min`.
    pub max: Bpm,
    /// The tempo preferred most.
    pub centre: Bpm,
    /// How far from the centre the preference reaches.
    pub spread: PriorSpread,
    /// The most runner-up tempos to report in [`TempoEstimate::alternatives`].
    pub alternatives: usize,
}

impl TempoConfig {
    /// Returns the default: 60 to 200 BPM, preferring 120 BPM with a spread of one octave, and two
    /// alternatives.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::TempoConfig;
    /// use tutti_units::Bpm;
    ///
    /// let mut config = TempoConfig::new();
    /// assert_eq!((config.min.get(), config.max.get()), (60.0, 200.0));
    /// // Drum and bass: expect about 170.
    /// config.centre = Bpm::new(170.0).unwrap();
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min: DEFAULT_MIN,
            max: DEFAULT_MAX,
            centre: DEFAULT_CENTRE,
            spread: PriorSpread::NEUTRAL,
            alternatives: 2,
        }
    }
}

impl Default for TempoConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// The reason [`estimate_tempo`] gave no tempo.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum TempoError {
    /// No whole number of frames lies between the beat periods of `max` and `min`.
    ///
    /// This also happens when `min` is not below `max`.
    #[error("no whole-frame lag falls between {min} and {max} at this frame rate")]
    EmptyRange {
        /// The slowest tempo asked for.
        min: Bpm,
        /// The fastest tempo asked for.
        max: Bpm,
    },
    /// The curve is shorter than two beats of the slowest tempo.
    #[error("the curve of {got:?} frames is shorter than the {needed:?} the range needs")]
    TooShort {
        /// The frames needed.
        needed: FrameCount,
        /// The frames given.
        got: FrameCount,
    },
    /// The curve holds a NaN or an infinity.
    #[error("the novelty at frame {frame:?} is not finite")]
    NonFinite {
        /// The first frame whose value is not finite.
        frame: FrameIndex,
    },
    /// The curve is flat, so there is no pulse to read.
    #[error("the novelty curve is flat")]
    NoSignal,
}

/// A runner-up tempo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempoCandidate {
    /// The tempo.
    pub tempo: Bpm,
    /// How regular the pulse is at this tempo, as for [`TempoEstimate::confidence`].
    pub strength: Normalized,
}

/// The tempo [`estimate_tempo`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoEstimate {
    /// The tempo, within the range searched.
    pub tempo: Bpm,
    /// How regularly the curve repeats at that tempo, from 0 to 1.
    ///
    /// 1 is an exact repeat over the whole recording, and noise reads near 0. It is the
    /// autocorrelation coefficient of the curve, less its mean, at that lag, and a negative one
    /// reads 0. It is not a probability.
    ///
    /// It does not say whether the tempo might be half or double: a pulse at 120 BPM also repeats
    /// at 60. Look at [`alternatives`](Self::alternatives) when that matters. A recording with few
    /// beats reads lower.
    pub confidence: Normalized,
    /// The next strongest tempos, best first, among which half or double the tempo often shows.
    pub alternatives: Vec<TempoCandidate>,
}

/// The prior's weight at `tempo`: `exp(-1/2 * (log2(tempo / centre) / spread)^2)`, 1 at the
/// centre.
fn prior_weight(tempo: f64, centre: Bpm, spread: f64) -> f64 {
    let octaves = Real::log2(tempo / centre.get()) / spread;
    Real::exp(-0.5 * octaves * octaves)
}

/// The lag in frames of one beat at `tempo` on a curve at `rate`: `60 * rate / tempo`, fractional.
fn lag_of(tempo: Bpm, rate: SampleRate) -> f64 {
    60.0 * rate.get() / tempo.get()
}

/// The weighted score of a lag: its coefficient, a negative one read as zero, times the prior's
/// weight at its `tempo`. A negative coefficient is no periodicity, and the prior would otherwise
/// favour it for being far from the centre.
fn score(coefficient: f64, tempo: f64, config: &TempoConfig) -> f64 {
    coefficient.max(0.0) * prior_weight(tempo, config.centre, config.spread.get())
}

/// The indices of the local maxima of `scores` (a plateau reports its first index; an edge counts
/// when the score rises towards it), best first and, on a tie, the lower index first: the shorter
/// lag, the higher tempo.
fn ranked_peaks(scores: &[f64]) -> Vec<usize> {
    let mut peaks: Vec<usize> = local_maxima(scores, 0..scores.len()).collect();
    peaks.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    peaks
}

/// The normalised autocorrelation of a novelty curve over the searched lags.
struct Periodicity {
    /// The coefficient at lags `first_lag - 1..=last_lag + 1`: the searched lags and the one
    /// either side that the refinement reads.
    values: Vec<f64>,
    /// The first lag inside the tempo range, in frames, at least 2.
    first_lag: usize,
    /// The last lag inside the tempo range, in frames.
    last_lag: usize,
    frame_rate: SampleRate,
}

impl Periodicity {
    /// The mean-removed autocorrelation of `novelty`, over the lags the range holds at `rate`,
    /// divided by its value at lag 0 (the curve's power): a coefficient in `-1..=1`, as
    /// Cauchy-Schwarz bounds it. It sums the products directly, `O(frames * lags)`, so it
    /// allocates only the coefficients of the searched lags.
    fn new<F: Real>(
        novelty: Series<'_, F>,
        rate: SampleRate,
        config: &TempoConfig,
    ) -> Result<Self, TempoError> {
        let curve = novelty.as_slice();
        if let Some(at) = first_non_finite(curve) {
            return Err(TempoError::NonFinite {
                frame: FrameIndex::new(at),
            });
        }
        // Lag 1 has no neighbour below it for the refinement, so start at 2. Rounded in floating
        // point first: a slow tempo at a fast frame rate is a lag that does not fit a `usize`
        // after the integer arithmetic below.
        let first = Real::ceil(lag_of(config.max, rate)).max(2.0);
        let longest = Real::floor(lag_of(config.min, rate));
        if !(config.min < config.max && longest >= first) {
            return Err(TempoError::EmptyRange {
                min: config.min,
                max: config.max,
            });
        }
        let n = curve.len();
        // Two periods of the slowest tempo, so the longest lag still overlaps half the curve.
        let needed = 2.0 * (longest + 2.0);
        if (n as f64) < needed {
            return Err(TempoError::TooShort {
                needed: FrameCount::new(needed as usize),
                got: FrameCount::new(n),
            });
        }
        let (first_lag, last_lag) = (first as usize, longest as usize);

        let x = |i: usize| -> f64 { curve[i].into() };
        let (lo, hi) = (0..n)
            .map(x)
            .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        if hi - lo <= FLAT * hi.abs().max(lo.abs()) {
            return Err(TempoError::NoSignal);
        }
        let mean = (0..n).map(x).sum::<f64>() / n as f64;
        let power: f64 = (0..n).map(|i| (x(i) - mean) * (x(i) - mean)).sum();
        if power <= 0.0 {
            return Err(TempoError::NoSignal);
        }
        let values = (first_lag - 1..=last_lag + 1)
            .map(|lag| {
                (0..n - lag)
                    .map(|i| (x(i) - mean) * (x(i + lag) - mean))
                    .sum::<f64>()
                    / power
            })
            .collect();
        Ok(Self {
            values,
            first_lag,
            last_lag,
            frame_rate: rate,
        })
    }

    /// The tempo of a lag of `lag` frames, in BPM.
    fn tempo(&self, lag: f64) -> f64 {
        60.0 * self.frame_rate.get() / lag
    }

    /// The coefficient at a lag in `first_lag - 1..=last_lag + 1`.
    fn coefficient(&self, lag: usize) -> f64 {
        self.values[lag - (self.first_lag - 1)]
    }

    /// The lag refined to a fraction of a frame by a parabola through its coefficient and its
    /// neighbours', or `lag` when they do not bend down.
    fn refined(&self, lag: usize) -> f64 {
        let peak = parabolic_peak(
            self.coefficient(lag - 1),
            self.coefficient(lag),
            self.coefficient(lag + 1),
        );
        lag as f64 + peak.offset
    }

    fn estimate(&self, config: &TempoConfig) -> TempoEstimate {
        // The score is the coefficient weighted by the prior, a negative coefficient read as zero.
        let scores: Vec<f64> = (self.first_lag..=self.last_lag)
            .map(|lag| score(self.coefficient(lag), self.tempo(lag as f64), config))
            .collect();
        let peaks = ranked_peaks(&scores);
        let candidate = |at: usize| {
            let lag = self.first_lag + at;
            TempoCandidate {
                tempo: Bpm::new(self.tempo(self.refined(lag)))
                    .unwrap_or(config.min)
                    .clamp(config.min, config.max),
                strength: Normalized::clamped(self.coefficient(lag)),
            }
        };
        // The score has at least one local maximum: its largest value is one.
        let best = candidate(peaks[0]);
        TempoEstimate {
            tempo: best.tempo,
            confidence: best.strength,
            // A peak with no score is no periodicity, so it is no alternative.
            alternatives: peaks[1..]
                .iter()
                .filter(|&&at| scores[at] > 0.0)
                .take(config.alternatives)
                .map(|&at| candidate(at))
                .collect(),
        }
    }
}

/// Returns the tempo of a novelty curve, in beats per minute.
///
/// The curve has one value per frame, and `frame_rate` is frames per second: the sample rate over
/// the hop between frames. See [`spectral_flux`](crate::spectral_flux) for making one.
///
/// Only the shape of the curve matters, not its size. So near-silent audio still gets a tempo;
/// check its level yourself.
///
/// A finer hop gives a more exact answer, most of all for fast tempos.
///
/// It allocates and runs over the whole curve, so keep it off the audio thread.
///
/// # Half and double tempo
///
/// A pulse at one beat length also repeats at twice that length. The preference for tempos near
/// [`centre`](TempoConfig::centre) picks among them. Clicks at 60 BPM read 60. With a half-strength
/// click between them they read 120, with 60 among the alternatives. Move the centre or narrow the
/// spread for a known genre.
///
/// # Errors
///
/// - [`TempoError::EmptyRange`] if no whole-frame beat length lies in the range.
/// - [`TempoError::TooShort`] if the curve is shorter than two beats of the slowest tempo.
/// - [`TempoError::NonFinite`] for a NaN or an infinity.
/// - [`TempoError::NoSignal`] for a flat curve.
///
/// # Algorithm
///
/// The strongest peak of the curve's autocorrelation, weighted by a log-Gaussian preference over
/// tempo, and refined by a parabola. Autocorrelation of an onset curve as a tempo cue is the method
/// of Ellis, "Beat Tracking by Dynamic Programming", *J. New Music Res.* 36(1), 2007, and of M.
/// Müller, *Fundamentals of Music Processing*, 2015, chapter 6. The log-Gaussian weighting is that
/// of librosa's `beat_track`, not of Ellis's paper.
///
/// # Examples
///
/// A click every 25 frames at 50 frames a second:
///
/// ```
/// use tutti_dsp_analysis::{TempoConfig, estimate_tempo};
/// use tutti_spectrum::Series;
/// use tutti_units::SampleRate;
///
/// let mut novelty = [0.0f64; 400];
/// for at in (0..400).step_by(25) {
///     novelty[at] = 1.0;
/// }
/// let rate = SampleRate::new(50.0).unwrap();
/// let estimate = estimate_tempo(Series::new(&novelty), rate, &TempoConfig::new())?;
/// assert!((estimate.tempo.get() - 120.0).abs() < 0.5);
/// # Ok::<(), tutti_dsp_analysis::TempoError>(())
/// ```
pub fn estimate_tempo<F: Real>(
    novelty: Series<'_, F>,
    frame_rate: SampleRate,
    config: &TempoConfig,
) -> Result<TempoEstimate, TempoError> {
    Ok(Periodicity::new(novelty, frame_rate, config)?.estimate(config))
}

#[cfg(test)]
mod tests;
