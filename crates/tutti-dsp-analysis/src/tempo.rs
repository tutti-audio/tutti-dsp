//! Tempo estimation from the periodicity of a novelty curve.
//!
//! The tempo is the strongest peak of the curve's autocorrelation, weighted by a log-Gaussian
//! prior over tempo and refined to a fraction of a frame by a parabola through the peak. The
//! autocorrelation of an onset-strength curve as a tempo cue is the method of Ellis, "Beat
//! Tracking by Dynamic Programming", *J. New Music Res.* 36(1), 2007, and of M. Mueller,
//! *Fundamentals of Music Processing*, Springer 2015, chapter 6 (tempo and beat tracking). The
//! log-Gaussian weighting of the lags is the prior of librosa's `beat_track`, not of Ellis's
//! paper.
//!
//! # Octaves
//!
//! A pulse at `T` also repeats at `2T`, so the autocorrelation peaks at every multiple of the beat
//! period. The prior picks among them: it is centred on a tempo and one `spread` octaves wide, so
//! a train that repeats only at 60 BPM reads 60, while one with a half-strength pulse between its
//! beats reads 120 and lists 60 among the [`TempoEstimate::alternatives`]. Move the centre or
//! narrow the spread to decide it for a known genre.

use alloc::vec::Vec;

use tutti_spectrum::{FrameCount, FrameIndex, Series};
use tutti_units::{Bpm, Normalized, Real, SampleRate, Unit};

use crate::finite::first_non_finite;
use crate::{local_maxima, parabolic_peak};

/// A curve with less relative spread than this is flat: `hi - lo` is compared with
/// `FLAT * max(|hi|, |lo|)`, and one `f64` epsilon is one ulp of the level, so a curve that is
/// constant up to last-bit rounding reads flat.
const FLAT: f64 = f64::EPSILON;

/// A tempo from a literal that is one.
const fn bpm(value: f64) -> Bpm {
    match Bpm::new(value) {
        Some(tempo) => tempo,
        None => panic!("a literal tempo is finite and above zero"),
    }
}

/// The width of the tempo prior in octaves (a factor of two in tempo each): the prior's weight is
/// `exp(-1/2)` one spread from its centre. Finite and above zero; a narrower one commits to the
/// centre's octave, a wider one lets the autocorrelation decide.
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

/// What [`estimate_tempo`] searches and prefers.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TempoConfig {
    /// The slowest tempo searched. The estimate never leaves `min..=max`.
    pub min: Bpm,
    /// The fastest tempo searched; above `min`.
    pub max: Bpm,
    /// The tempo the prior weights most: its weight is 1 there.
    pub centre: Bpm,
    /// The prior's width: the weight is `exp(-1/2)` one `spread` from the centre.
    pub spread: PriorSpread,
    /// How many runner-up tempi [`TempoEstimate::alternatives`] holds, at most.
    pub alternatives: usize,
}

impl TempoConfig {
    /// 60 to 200 BPM, a prior centred on 120 BPM one octave wide, and two alternatives.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min: bpm(60.0),
            max: bpm(200.0),
            centre: bpm(120.0),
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

/// A refusal from [`estimate_tempo`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum TempoError {
    /// No whole-frame lag falls in `min..=max` at this frame rate: the range is empty, or `min` is
    /// not below `max`.
    #[error("no whole-frame lag falls between {min} and {max} at this frame rate")]
    EmptyRange {
        /// The slowest tempo asked.
        min: Bpm,
        /// The fastest tempo asked.
        max: Bpm,
    },
    /// The curve is shorter than two periods of the slowest tempo, which the longest lag needs to
    /// overlap half the curve.
    #[error("the curve of {got:?} frames is shorter than the {needed:?} the range needs")]
    TooShort {
        /// The frames needed.
        needed: FrameCount,
        /// The frames given.
        got: FrameCount,
    },
    /// The curve holds a NaN or an infinity at this frame.
    #[error("the novelty at frame {frame:?} is not finite")]
    NonFinite {
        /// The first frame whose value is not finite.
        frame: FrameIndex,
    },
    /// The curve is flat: it has no periodicity to read.
    #[error("the novelty curve is flat")]
    NoSignal,
}

/// A tempo other than the winner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempoCandidate {
    /// The tempo.
    pub tempo: Bpm,
    /// How periodic the novelty is at this tempo, as for [`TempoEstimate::confidence`].
    pub strength: Normalized,
}

/// A tempo estimate.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoEstimate {
    /// The estimated tempo, inside the configured range.
    pub tempo: Bpm,
    /// How periodic the novelty is at that tempo: the autocorrelation coefficient of the
    /// mean-removed curve at the tempo's lag, in `0..=1` (a negative one reads zero). One is a
    /// curve that repeats exactly over the whole clip, and noise reads near zero. It is not a
    /// probability and it does not measure octave ambiguity: a train that repeats at 60 and at 120
    /// BPM reads high for both, so check [`alternatives`](Self::alternatives) when the octave
    /// matters. It is normalised by the whole curve's power, not the overlap at the lag, so a clip
    /// short against the period reads lower, not higher.
    pub confidence: Normalized,
    /// The next strongest tempi after the prior's weighting, best first. Each is a separate peak
    /// of the autocorrelation, so a half or a double of [`tempo`](Self::tempo) shows up here when
    /// the signal supports it.
    pub alternatives: Vec<TempoCandidate>,
}

/// The prior's weight at `tempo`: `exp(-1/2 * (log2(tempo / centre) / spread)^2)`, 1 at the
/// centre.
fn prior_weight(tempo: f64, centre: Bpm, spread: f64) -> f64 {
    let octaves = libm::log2(tempo / centre.get()) / spread;
    libm::exp(-0.5 * octaves * octaves)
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
    fn at(&self, lag: usize) -> f64 {
        self.values[lag - (self.first_lag - 1)]
    }

    /// The lag refined to a fraction of a frame by a parabola through its coefficient and its
    /// neighbours', or `lag` when they do not bend down.
    fn refined(&self, lag: usize) -> f64 {
        let peak = parabolic_peak(self.at(lag - 1), self.at(lag), self.at(lag + 1));
        lag as f64 + peak.offset
    }

    fn estimate(&self, config: &TempoConfig) -> TempoEstimate {
        // The score is the coefficient weighted by the prior, a negative coefficient read as zero.
        let scores: Vec<f64> = (self.first_lag..=self.last_lag)
            .map(|lag| score(self.at(lag), self.tempo(lag as f64), config))
            .collect();
        let peaks = ranked_peaks(&scores);
        let candidate = |at: usize| {
            let lag = self.first_lag + at;
            TempoCandidate {
                tempo: Bpm::new(self.tempo(self.refined(lag)))
                    .unwrap_or(config.min)
                    .clamp(config.min, config.max),
                strength: Normalized::clamped(self.at(lag)),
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

/// Estimates the tempo of a novelty curve `novelty`, one value per frame, `frame_rate` frames per
/// second (the sample rate over the hop of the frames the curve was made from).
///
/// The curve is read as strength per frame, and only its shape matters: any positive gain gives
/// the same result. Its level is not judged: only a flat curve (flat to rounding) is
/// [`TempoError::NoSignal`], so a curve from near-silent audio is the caller's to gate. A tempo is
/// a period of whole frames refined by a parabola, so its error grows with tempo: a finer hop buys
/// resolution at the cost of more frames.
///
/// The result allocates the coefficients of the searched lags and the alternatives, and the sums
/// run over the whole curve for each lag, so it is for the control or offline side, not the audio
/// thread.
///
/// ```
/// use tutti_dsp_analysis::{TempoConfig, estimate_tempo};
/// use tutti_spectrum::Series;
/// use tutti_units::SampleRate;
///
/// // A click every 25 frames at 50 frames a second: 120 BPM.
/// let mut novelty = [0.0f64; 400];
/// for at in (0..400).step_by(25) {
///     novelty[at] = 1.0;
/// }
/// let rate = SampleRate::new(50.0).unwrap();
/// let estimate = estimate_tempo(Series::new(&novelty), rate, &TempoConfig::new())?;
/// assert!((estimate.tempo.get() - 120.0).abs() < 0.5);
/// # Ok::<(), tutti_dsp_analysis::TempoError>(())
/// ```
///
/// # Errors
///
/// [`TempoError::EmptyRange`] when no whole-frame lag falls in the range at this frame rate;
/// [`TempoError::TooShort`] when the curve holds fewer than two periods of the slowest tempo;
/// [`TempoError::NonFinite`] naming the first NaN or infinite frame; and [`TempoError::NoSignal`]
/// for a flat curve.
pub fn estimate_tempo<F: Real>(
    novelty: Series<'_, F>,
    frame_rate: SampleRate,
    config: &TempoConfig,
) -> Result<TempoEstimate, TempoError> {
    Ok(Periodicity::new(novelty, frame_rate, config)?.estimate(config))
}

#[cfg(test)]
mod tests;
