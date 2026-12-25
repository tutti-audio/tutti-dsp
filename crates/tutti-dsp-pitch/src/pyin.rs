use tutti_dsp_analysis::{BandedTransition, BandedTransitionError, ViterbiError, viterbi};
use tutti_spectrum::FrameIndex;
use tutti_units::{Cents, Hz, Normalized, PositiveHz, Real, SampleRate, Samples, Unit};

use crate::{PitchReading, Yin, YinConfig, YinError};

/// The step of the pitch grid, a tenth of a semitone.
const BIN_CENTS: f64 = 10.0;
/// The default band: A1 to A5.
const DEFAULT_LOWEST: PositiveHz = PositiveHz::new(55.0).unwrap();
const DEFAULT_HIGHEST: PositiveHz = PositiveHz::new(880.0).unwrap();
/// The Beta prior's first shape parameter. The paper's second shape parameters 18, 11 1/3 and 8 give
/// its means 0.1, 0.15 and 0.2 at this value (Sec. 2.1, Fig. 2); its text prints alpha = 1, which
/// gives 0.053, 0.081 and 0.111 for them.
const ALPHA: f64 = 2.0;
/// The thresholds the prior is taken at: `1/100` to `100/100`.
const THRESHOLDS: usize = 100;
/// The emission of a state no candidate reaches, so a path crosses it at a cost (about -27.6 in
/// the log) and never at probability zero.
const EMISSION_FLOOR: f64 = 1e-12;
/// The copies of the pitch grid: voiced, then unvoiced.
const LAYERS: u16 = 2;
/// The most frames one track decodes, which bounds the back pointers of the decoding.
pub const MAX_FRAMES: usize = 1 << 16;

/// The mean of the Beta prior on the threshold, within `0.02..=0.5` (the paper uses 0.1, 0.15 and
/// 0.2, Sec. 2.1): lower trusts only deep dips, higher accepts shallower ones. The default is 0.1.
///
/// ```
/// use tutti_dsp_pitch::ThresholdMean;
///
/// assert_eq!(ThresholdMean::default().get(), 0.1);
/// assert_eq!(ThresholdMean::new(0.01), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.02, max = 0.5, neutral = 0.1))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ThresholdMean(f64);

/// The probability of the track changing between voiced and unvoiced from one frame to the next,
/// within `(0, 0.5]`. The default is 0.01.
///
/// ```
/// use tutti_dsp_pitch::SwitchProbability;
///
/// assert_eq!(SwitchProbability::default().get(), 0.01);
/// assert_eq!(SwitchProbability::new(0.0), None);
/// assert_eq!(SwitchProbability::new(0.5).map(SwitchProbability::get), Some(0.5));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = f64::MIN_POSITIVE, max = 0.5, neutral = 0.01))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SwitchProbability(f64);

/// The largest pitch change between frames, within 10 to 1200 cents (one grid step to an octave),
/// taken in whole grid steps: rounded down to a multiple of 10 cents. The default is 250 cents.
///
/// ```
/// use tutti_dsp_pitch::PitchTransitionWidth;
///
/// assert_eq!(PitchTransitionWidth::default().get(), 250.0);
/// assert_eq!(PitchTransitionWidth::new(5.0), None);
/// assert_eq!(PitchTransitionWidth::new(1200.0).map(PitchTransitionWidth::get), Some(1200.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 10.0, max = 1200.0, neutral = 250.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PitchTransitionWidth(f64);

impl PitchTransitionWidth {
    /// The width as [`Cents`].
    #[must_use]
    pub fn cents(self) -> Cents {
        Cents::new(self.get())
    }
}

/// The settings of a [`Pyin`] tracker.
///
/// ```
/// use tutti_dsp_pitch::PyinConfig;
/// use tutti_units::{Hz, SampleRate};
///
/// let config = PyinConfig::new(SampleRate::new(16_000.0).unwrap());
/// assert_eq!((config.lowest.get(), config.highest.get()), (55.0, 880.0));
/// ```
///
/// # Serde
///
/// With the `serde` feature a config saves as its fields, each read back through its own type. The
/// order of the band and its fit to the rate are checked by [`Pyin::new`], as for a config built by
/// hand.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PyinConfig {
    /// The sample rate of the frames.
    pub sample_rate: SampleRate,
    /// The lowest pitch tracked, the first bin of the grid. It sets the frame length, twice its
    /// period.
    pub lowest: PositiveHz,
    /// The highest pitch tracked, above `lowest` and at most half the sample rate. The grid runs
    /// in 10 cent steps to the last bin within it.
    pub highest: PositiveHz,
    /// The mean of the Beta prior on the threshold.
    pub threshold_mean: ThresholdMean,
    /// The probability of the track changing between voiced and unvoiced from one frame to the
    /// next.
    pub switch: SwitchProbability,
    /// The largest pitch change between frames.
    pub transition_width: PitchTransitionWidth,
}

impl PyinConfig {
    /// The paper's four octaves from 55 Hz to 880 Hz, its switch probability of 0.01 and its
    /// transition width of 25 bins, 250 cents (Sec. 2.2), and a prior mean of 0.1, the least of its
    /// three means (Sec. 2.1).
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        Self {
            sample_rate: rate,
            lowest: DEFAULT_LOWEST,
            highest: DEFAULT_HIGHEST,
            threshold_mean: ThresholdMean::NEUTRAL,
            switch: SwitchProbability::NEUTRAL,
            transition_width: PitchTransitionWidth::NEUTRAL,
        }
    }
}

/// What [`Pyin::new`] and [`Pyin::track`] refuse.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PyinError {
    /// The band or the rate is not one a [`Yin`] detector takes.
    #[error("the band cannot be searched: {0}")]
    Band(#[from] YinError),
    /// The pitch grid is not a model the decoder takes. A band that passes the checks above never
    /// reaches it.
    #[error("the pitch grid is not a decoder model: {0}")]
    Model(#[from] BandedTransitionError),
    /// A track of more frames than the decoder's back pointers are bounded for.
    #[error("{frames} frames are more than the {MAX_FRAMES} a track decodes")]
    TooManyFrames {
        /// The frames given.
        frames: usize,
    },
    /// A track whose decoding needs more back pointers (two bytes each, a frame and a state, and
    /// the states are two layers of the band's bins) than [`MAX_BACK_POINTERS`](tutti_dsp_analysis::MAX_BACK_POINTERS) allows.
    #[error("{frames} frames of {states} states need more back pointers than a decode keeps")]
    TooLarge {
        /// The frames given.
        frames: usize,
        /// The states of the decoder: two layers of the band's bins.
        states: usize,
    },
    /// A frame is not [`frame_len`](Pyin::frame_len) samples.
    #[error("frame {frame}: {error}")]
    Frame {
        /// The first frame with the fault.
        frame: FrameIndex,
        /// What is wrong with it.
        error: YinError,
    },
    /// A frame has a sample that is NaN or infinite.
    #[error("frame {frame} has a sample that is not finite, at {sample}")]
    NonFinite {
        /// The first frame with a non-finite sample.
        frame: FrameIndex,
        /// The first such sample in it.
        sample: usize,
    },
}

/// pYIN: [`Yin`] with a probabilistic threshold and a decoded track, the tracker of Mauch and
/// Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions",
/// *ICASSP* 2014, over the difference function of [`Yin`].
///
/// 1. **Candidates.** The threshold on `d'` is a random variable with a Beta prior of shape
///    `alpha = 2` and `beta = alpha (1 - m) / m`, whose mean is `m`
///    ([`PyinConfig::threshold_mean`]). The prior is taken at 100 thresholds, 0.01 to 1.00, each
///    weighted by its density, the weights normalized to sum to 1. A threshold selects what YIN
///    selects under it: the first lag where `d'` falls below it, walked down to its minimum and
///    refined by the parabola. A frame's candidates are the pitches so selected, each with the
///    summed weight of the thresholds that selected it; the weight of the thresholds that selected
///    nothing (or a pitch off the grid) is the frame's probability of being unvoiced. The paper
///    gives a threshold with no lag under it the global minimum of `d'` at the small weight
///    `p_a = 0.01` (Sec. 2.1, Eqs. 4 and 5); this type gives it none, so the whole of that
///    weight is the unvoiced probability.
/// 2. **Decoding.** A hidden Markov model over pitch states on a grid of 10 cents, in a voiced
///    and an unvoiced copy. A candidate's weight is the emission of its nearest voiced bin; the
///    unvoiced mass is spread evenly over the unvoiced bins. A move changes the pitch by at most
///    [`PyinConfig::transition_width`] with a triangular weight, and the voiced or unvoiced
///    copy with probability [`PyinConfig::switch`]. The best path is found by
///    [`viterbi`] over a [`BandedTransition`].
///
/// A voiced frame reports the centre of its decoded bin, within 5 cents of the candidate that put
/// the path there, and as its certainty the frame's own probability of being voiced under the
/// prior (an unvoiced frame has none to report). Continuity is what the decoding adds: a frame
/// whose candidates split between a pitch and its octave follows its neighbours, because an octave
/// jump is farther than a transition width and costs the emissions of the bins it crosses. A bin no
/// candidate reaches has the emission `1e-12`, so a path may cross it at a fixed cost and never at
/// probability zero.
///
/// The decoding needs every frame of the track, so [`track`](Self::track) is offline: it allocates
/// the back pointers (two bytes a state a frame) and the track it returns. The caller cuts the
/// frames, at the hop it wants.
///
/// ```
/// use tutti_dsp_pitch::{Pyin, PyinConfig};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::new(16_000.0).unwrap();
/// let mut pyin = Pyin::new(PyinConfig::new(rate)).unwrap();
/// let frame = pyin.frame_len().get();
/// // Half a second of a 220 Hz sine, a frame every 10 ms.
/// let x: Vec<f32> = (0..8_000)
///     .map(|n| (std::f64::consts::TAU * 220.0 * n as f64 / 16_000.0).sin() as f32)
///     .collect();
/// let track = pyin.track(x.windows(frame).step_by(160)).unwrap();
/// let hz = track[10].frequency().unwrap().get();
/// assert!((hz - 220.0).abs() < 2.0);
/// ```
#[derive(Clone, Debug)]
pub struct Pyin {
    yin: Yin,
    /// The pitch bins of one layer of the grid.
    bins: usize,
    /// The frequency of bin 0.
    lowest: Hz,
    /// The prior's weight at each threshold, summing to 1.
    weights: [f64; THRESHOLDS],
    transition: BandedTransition<f64>,
}

impl Pyin {
    /// A tracker for `config`.
    ///
    /// # Errors
    ///
    /// [`PyinError::Band`] for what [`Yin::new`] refuses of the band and the rate;
    /// [`PyinError::Model`] for a grid the decoder cannot hold, which a band that passes the
    /// checks above does not give.
    pub fn new(config: PyinConfig) -> Result<Self, PyinError> {
        let PyinConfig {
            sample_rate: rate,
            lowest,
            highest,
            threshold_mean,
            switch,
            transition_width,
        } = config;
        let mut yin_config = YinConfig::new(rate);
        (yin_config.lowest, yin_config.highest) = (lowest, highest);
        let yin = Yin::new(yin_config)?;
        let mean = threshold_mean.get();
        let switch_probability = switch.get();
        let width = transition_width.get();
        // The band's period bound (`MAX_PERIOD`) keeps the span under 18 000 cents.
        // `highest / lowest` is above zero and finite for a band `Yin::new` took; the guard reads
        // a width of one bin otherwise.
        let span = highest
            .hz()
            .ratio_to(lowest.hz())
            .map_or(0.0, |ratio| Cents::from_pitch_ratio(ratio).get());
        let bins = (span / BIN_CENTS) as usize + 1;
        let transition = BandedTransition::triangular(
            bins as u16,
            LAYERS,
            (width / BIN_CENTS) as u16,
            Real::ln(1.0 - switch_probability),
            Real::ln(switch_probability),
        )?;
        Ok(Self {
            yin,
            bins,
            lowest: lowest.hz(),
            weights: threshold_weights(mean),
            transition,
        })
    }

    /// The length of the frames [`track`](Self::track) reads: twice the period of the lowest
    /// pitch.
    #[must_use]
    pub fn frame_len(&self) -> Samples {
        self.yin.frame_len()
    }

    /// The pitch track of `frames`, one [`PitchReading`] each, decoded over all of them.
    ///
    /// Each frame is [`frame_len`](Self::frame_len) samples; a frame is cut from the signal at a
    /// hop of the caller's choosing, as `signal.windows(len).step_by(hop)` does. It allocates the
    /// decoder's tables and the track returned, and runs off the audio thread. No frames is an
    /// empty track.
    ///
    /// # Errors
    ///
    /// [`PyinError::TooManyFrames`] past [`MAX_FRAMES`]; [`PyinError::TooLarge`] when the frames
    /// and the band's bins need more than [`MAX_BACK_POINTERS`](tutti_dsp_analysis::MAX_BACK_POINTERS) back pointers (about 256 MiB),
    /// before any frame is read; [`PyinError::Frame`] for a frame of the
    /// wrong length and [`PyinError::NonFinite`] for a NaN or an infinity in one, each naming the
    /// first such frame, at which the track stops: no later frame is read. Nothing is returned
    /// then.
    pub fn track<'a, F: Real + 'a>(
        &mut self,
        mut frames: impl ExactSizeIterator<Item = &'a [F]>,
    ) -> Result<Vec<PitchReading>, PyinError> {
        let count = frames.len();
        if count > MAX_FRAMES {
            return Err(PyinError::TooManyFrames { frames: count });
        }
        let Self {
            yin,
            bins,
            lowest,
            weights,
            transition,
        } = self;
        let (path, voiced) = Self::decode(transition.clone(), *bins, count, |t, into| {
            let Some(frame) = frames.next() else {
                return Ok(0.0);
            };
            match yin.load(frame) {
                Ok(None) => {}
                Ok(Some(sample)) => {
                    return Err(PyinError::NonFinite {
                        frame: FrameIndex::new(t),
                        sample,
                    });
                }
                Err(error) => {
                    return Err(PyinError::Frame {
                        frame: FrameIndex::new(t),
                        error,
                    });
                }
            }
            yin.compute();
            Ok(candidate_weights(yin, weights, *lowest, into))
        })?;
        Ok(path
            .iter()
            .zip(&voiced)
            .map(|(&state, &mass)| {
                let state = usize::from(state);
                if state >= *bins {
                    return PitchReading::Unvoiced;
                }
                let cents = Cents::new(state as f64 * BIN_CENTS);
                PitchReading::Voiced {
                    frequency: Hz::new(lowest.get() * cents.to_pitch_ratio()),
                    // The weights sum to 1 up to rounding, which may leave the sum a rounding step
                    // above it.
                    certainty: Normalized::clamped(mass),
                }
            })
            .collect())
    }

    /// The best state path over `frames` frames, and the voiced mass of each. `observe(t, into)`
    /// fills `into` (one slot a bin, zeroed) with frame `t`'s candidate weights and returns the
    /// mass it placed on the grid; the rest of the frame's probability is unvoiced. The first
    /// error of `observe` ends the decode.
    fn decode(
        transition: BandedTransition<f64>,
        bins: usize,
        frames: usize,
        mut observe: impl FnMut(usize, &mut [f64]) -> Result<f64, PyinError>,
    ) -> Result<(Vec<u16>, Vec<f64>), PyinError> {
        let mut voiced = Vec::with_capacity(frames);
        let mut candidates = vec![0.0; bins];
        let path = viterbi(transition, frames, |t, row| {
            candidates.fill(0.0);
            let placed = observe(t, &mut candidates)?;
            voiced.push(placed);
            let unvoiced = (1.0 - placed).max(0.0) / bins as f64;
            let (voiced_row, unvoiced_row) = row.split_at_mut(bins);
            for (slot, &weight) in voiced_row.iter_mut().zip(&candidates) {
                *slot = Real::ln(weight.max(EMISSION_FLOOR));
            }
            unvoiced_row.fill(Real::ln(unvoiced.max(EMISSION_FLOOR)));
            Ok(())
        })
        .map_err(|error| match error {
            ViterbiError::TooLarge { frames, states } => PyinError::TooLarge { frames, states },
            ViterbiError::Emission { error, .. } => error,
        })?;
        Ok((path, voiced))
    }
}

/// The weights of the Beta prior at the thresholds `1/100..=100/100`, summing to 1: the density
/// `s^(alpha - 1) (1 - s)^(beta - 1)` with `alpha = 2` and `beta = alpha (1 - mean) / mean`.
fn threshold_weights(mean: f64) -> [f64; THRESHOLDS] {
    let beta = ALPHA * (1.0 - mean) / mean;
    let mut weights: [f64; THRESHOLDS] = core::array::from_fn(|i| {
        let s = (i + 1) as f64 / THRESHOLDS as f64;
        Real::powf(s, ALPHA - 1.0) * Real::powf(1.0 - s, beta - 1.0)
    });
    let total: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

/// Adds to `into` (one slot per grid bin) the weight of each threshold's candidate in the frame
/// last computed by `yin`, and returns the total weight placed on the grid.
fn candidate_weights(yin: &Yin, weights: &[f64; THRESHOLDS], lowest: Hz, into: &mut [f64]) -> f64 {
    let (min_lag, max_lag) = yin.lags();
    let cumulative = yin.cumulative();
    let mut placed = 0.0;
    for (i, &weight) in weights.iter().enumerate() {
        let threshold = (i + 1) as f64 / THRESHOLDS as f64;
        let mut lag = min_lag;
        while lag < max_lag && cumulative[lag] >= threshold {
            lag += 1;
        }
        if lag >= max_lag {
            continue;
        }
        // The minimum the dip leads to, as YIN selects it.
        while lag + 1 < max_lag && cumulative[lag + 1] < cumulative[lag] {
            lag += 1;
        }
        let frequency = yin.rate() / yin.refined_period(lag);
        let Some(ratio) = Hz::new(frequency).ratio_to(lowest) else {
            continue;
        };
        let bin = Real::round(Cents::from_pitch_ratio(ratio).get() / BIN_CENTS);
        if bin >= 0.0 && (bin as usize) < into.len() {
            into[bin as usize] += weight;
            placed += weight;
        }
    }
    placed
}

#[cfg(test)]
mod tests;
