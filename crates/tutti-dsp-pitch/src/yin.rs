use tutti_dsp_analysis::{Correlator, CorrelatorError, parabolic_peak};
use tutti_units::{Hz, Normalized, PositiveHz, Real, SampleRate, Samples, Unit};

use crate::PitchReading;

/// The longest wave [`Yin`] searches for, in samples.
///
/// A *period* is the length of one wave. A lowest frequency whose period is longer is refused by
/// [`Yin::new`], which bounds the work of a frame.
pub const MAX_PERIOD: usize = 1 << 16;

/// With no lag under the threshold the global minimum of `d'` is taken only if it is under this;
/// a frame whose deepest dip is shallower is unvoiced. The paper takes the global minimum
/// whatever its depth (Sec. II D); this limit is the crate's own, because `d'` at the period is
/// proportional to the aperiodic share of the frame's power (Sec. II D, Eq. 10 and the text after
/// it), so a minimum of 0.5 or more means about half the power does not repeat.
const GLOBAL_MINIMUM_LIMIT: f64 = 0.5;

/// The cumulative mean normalized difference is not defined where the difference function sums to
/// nothing; a sum under this share of the frame's energy is that, and `d'` reads 1 (no dip).
const SILENCE_SHARE: f64 = 1e-10;

/// How closely a frame must repeat for [`Yin`] to accept a pitch at once: from 0.01 to 0.5.
///
/// A lower value accepts only clean tones. It finds fewer pitches and makes fewer octave errors.
/// The default is 0.1, the value the paper uses for its error rates (Sec. II D).
///
/// # Examples
///
/// ```
/// use tutti_dsp_pitch::YinThreshold;
///
/// assert_eq!(YinThreshold::default().get(), 0.1);
/// assert_eq!(YinThreshold::new(0.5).map(YinThreshold::get), Some(0.5));
/// assert_eq!(YinThreshold::new(0.6), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.01, max = 0.5, neutral = 0.1))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct YinThreshold(f64);

const DEFAULT_LOWEST: PositiveHz = PositiveHz::new(50.0).unwrap();
const DEFAULT_HIGHEST: PositiveHz = PositiveHz::new(2000.0).unwrap();

/// The settings of a [`Yin`] detector: the sample rate, the range of pitches and the threshold.
///
/// # Examples
///
/// The default range is 50 Hz to 2 kHz. Narrowing it to your instrument gives shorter frames:
///
/// ```
/// use tutti_dsp_pitch::{Yin, YinConfig};
/// use tutti_units::{PositiveHz, SampleRate};
///
/// let mut config = YinConfig::new(SampleRate::new(48_000.0).unwrap());
/// assert_eq!((config.lowest.get(), config.highest.get()), (50.0, 2000.0));
/// assert_eq!(Yin::new(config)?.frame_len().get(), 1_920);
///
/// config.lowest = PositiveHz::new(200.0).unwrap();
/// assert_eq!(Yin::new(config)?.frame_len().get(), 480);
/// # Ok::<(), tutti_dsp_pitch::YinError>(())
/// ```
///
/// # Serde
///
/// With the `serde` feature a config saves as its fields, each read back through its own type. The
/// order of the range and its fit to the sample rate are checked by [`Yin::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct YinConfig {
    /// The sample rate of the frames, in samples a second.
    pub sample_rate: SampleRate,
    /// The lowest fundamental searched.
    ///
    /// It sets the frame length, which is two of its periods.
    pub lowest: PositiveHz,
    /// The highest fundamental searched.
    ///
    /// It must be above `lowest` and at most half the sample rate, the highest frequency the
    /// samples can hold (the *Nyquist* frequency).
    pub highest: PositiveHz,
    /// How closely a frame must repeat.
    pub threshold: YinThreshold,
}

impl YinConfig {
    /// Creates the default settings for audio at `rate`: 50 Hz to 2 kHz, for voices and most
    /// instruments, and a threshold of 0.1 (Sec. II D of the paper).
    ///
    /// See [`YinConfig`](Self#examples) for an example.
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        Self {
            sample_rate: rate,
            lowest: DEFAULT_LOWEST,
            highest: DEFAULT_HIGHEST,
            threshold: YinThreshold::NEUTRAL,
        }
    }
}

/// The reason [`Yin::new`] or [`Yin::process`] failed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum YinError {
    /// The lowest frequency is not below the highest, or no whole number of samples lies between
    /// their periods.
    #[error("the band {lowest} to {highest} is not an ordered pair that holds a lag")]
    Band {
        /// The lowest frequency asked for.
        lowest: Hz,
        /// The highest frequency asked for.
        highest: Hz,
    },
    /// The highest frequency is above half the sample rate.
    #[error("the band top {highest} is above Nyquist {nyquist}")]
    AboveNyquist {
        /// The highest frequency asked for.
        highest: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// The period of the lowest frequency is longer than [`MAX_PERIOD`].
    #[error("a period of {samples} samples is longer than {MAX_PERIOD}")]
    Period {
        /// The period in samples, rounded down, or the largest `usize` if it does not fit.
        samples: usize,
    },
    /// The internal transform refused its size.
    ///
    /// A range that passes the other checks never leads here.
    #[error("the correlator refused its size: {0}")]
    Correlator(#[from] CorrelatorError),
    /// A frame is not [`frame_len`](Yin::frame_len) samples long.
    #[error("a frame of {got} samples is not the {expected} the detector reads")]
    FrameLength {
        /// The detector's [`frame_len`](Yin::frame_len).
        expected: usize,
        /// The length given.
        got: usize,
    },
}

/// A pitch detector that reads one frame at a time: the YIN method.
///
/// Cut [`frame_len`](Self::frame_len) samples from your audio and give them to
/// [`process`](Self::process). Each frame is read by itself, so what came before makes no
/// difference. To read a whole recording with continuity, use [`Pyin`](crate::Pyin).
///
/// # Examples
///
/// ```
/// use tutti_dsp_pitch::{PitchReading, Yin, YinConfig};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::new(48_000.0).unwrap();
/// let mut yin = Yin::new(YinConfig::new(rate)).unwrap();
/// // 480 Hz is a period of exactly 100 samples.
/// let frame: Vec<f32> = (0..yin.frame_len().get())
///     .map(|n| (std::f64::consts::TAU * 480.0 * n as f64 / 48_000.0).sin() as f32)
///     .collect();
/// let PitchReading::Voiced { frequency, .. } = yin.process(&frame).unwrap() else {
///     panic!("a sine is voiced");
/// };
/// assert!((frequency.get() - 480.0).abs() < 0.1);
/// ```
///
/// # Memory and real-time use
///
/// [`new`](Self::new) allocates everything. [`process`](Self::process) does not, so it may run in
/// an audio callback. Its loops are bounded by the range of pitches fixed at the start.
///
/// # Algorithm
///
/// The method is de Cheveigné and Kawahara, "YIN, a fundamental frequency estimator for speech and
/// music", *J. Acoust. Soc. Am.* 111(4), 2002. It has six steps (Sec. II A to F), and this type
/// does the second to the fifth:
///
/// 1. The difference function `d(tau) = sum_j (x[j] - x[j + tau])^2`, over a window of one longest
///    period. It is computed through the FFT as `d(tau) = r(0) + e(tau) - 2 r(tau)`, which takes
///    the place of the autocorrelation of the paper's step 1.
/// 2. The cumulative mean normalized difference
///    `d'(tau) = d(tau) / ((1 / tau) sum_{j <= tau} d(j))`, with `d'(0) = 1`.
/// 3. The threshold: the first lag whose `d'` is under it, followed down to the local minimum. This
///    keeps a deeper dip at a multiple of the period from winning, which would be an octave error.
/// 4. Parabolic interpolation of that minimum.
///
/// With no lag under the threshold the paper takes the global minimum. This type takes it only if
/// its `d'` is under 0.5, and calls the frame unvoiced otherwise. That limit is this crate's own:
/// at 0.5 about half the power of the frame does not repeat (Sec. II D, Eq. 10).
///
/// The paper's step 6, choosing the best estimate over neighbouring frames, is not done.
#[derive(Clone, Debug)]
pub struct Yin {
    rate: f64,
    threshold: f64,
    min_period: usize,
    max_period: usize,
    /// The frame, widened to `f64`: `2 * max_period` samples.
    samples: Vec<f64>,
    /// `d(tau)` for `tau` in `0..=max_period`.
    difference: Vec<f64>,
    /// `d'(tau)` for `tau` in `0..=max_period`.
    cumulative: Vec<f64>,
    correlator: Correlator<f64>,
    /// `r(tau) = sum_{j < W} x[j] x[j + tau]`, a transform's length of it.
    correlation: Vec<f64>,
    /// Prefix sums of the squared frame, for the windowed energies.
    prefix: Vec<f64>,
}

impl Yin {
    /// Creates a detector with the settings in `config`.
    ///
    /// # Errors
    ///
    /// - [`YinError::Band`] if `lowest` is not below `highest`, or no whole lag lies between their
    ///   periods.
    /// - [`YinError::AboveNyquist`] if `highest` is above half the sample rate.
    /// - [`YinError::Period`] if the period of `lowest` is longer than [`MAX_PERIOD`].
    /// - [`YinError::Correlator`] if the internal transform refuses its size, which does not happen
    ///   for a range that passes the checks above.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_pitch::{Yin, YinConfig, YinError};
    /// use tutti_units::{PositiveHz, SampleRate};
    ///
    /// let mut config = YinConfig::new(SampleRate::new(8_000.0).unwrap());
    /// config.highest = PositiveHz::new(5_000.0).unwrap();
    /// assert!(matches!(Yin::new(config), Err(YinError::AboveNyquist { .. })));
    /// ```
    pub fn new(config: YinConfig) -> Result<Self, YinError> {
        let YinConfig {
            sample_rate: rate,
            lowest,
            highest,
            threshold,
        } = config;
        let (low, high) = (lowest.get(), highest.get());
        let band = YinError::Band {
            lowest: lowest.hz(),
            highest: highest.hz(),
        };
        if low >= high {
            return Err(band);
        }
        let nyquist = Hz::new(rate.get() / 2.0);
        if highest.hz() > nyquist {
            return Err(YinError::AboveNyquist {
                highest: highest.hz(),
                nyquist,
            });
        }
        let max_period = (rate.get() / low) as usize;
        if max_period > MAX_PERIOD {
            return Err(YinError::Period {
                samples: max_period,
            });
        }
        let min_period = (rate.get() / high) as usize;
        if max_period <= min_period {
            return Err(band);
        }
        // Lags `0..=max_period` of a transform of `2 * max_period` points are free of alias.
        let size = (2 * max_period).next_power_of_two();
        let correlator = Correlator::new(size)?;
        Ok(Self {
            rate: rate.get(),
            threshold: threshold.get(),
            min_period,
            max_period,
            samples: vec![0.0; 2 * max_period],
            difference: vec![0.0; max_period + 1],
            cumulative: vec![0.0; max_period + 1],
            correlator,
            correlation: vec![0.0; size],
            prefix: vec![0.0; 2 * max_period + 1],
        })
    }

    /// Returns the number of samples [`process`](Self::process) reads: two periods of the lowest
    /// frequency.
    #[must_use]
    pub fn frame_len(&self) -> Samples {
        Samples::new(2 * self.max_period)
    }

    /// Returns the pitch of `frame`, which must be [`frame_len`](Self::frame_len) samples long.
    ///
    /// The frame is [`Unvoiced`](PitchReading::Unvoiced) if it holds a NaN or an infinity, or if
    /// nothing in it changes (silence or a constant).
    ///
    /// A voiced reading's frequency is the sample rate over the period, refined between samples.
    /// Its certainty is `1 - d'` at the whole-sample period chosen.
    ///
    /// # Errors
    ///
    /// Returns [`YinError::FrameLength`] if `frame` has the wrong length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_pitch::{Yin, YinConfig, YinError};
    /// use tutti_units::SampleRate;
    ///
    /// let mut yin = Yin::new(YinConfig::new(SampleRate::new(48_000.0).unwrap()))?;
    /// let short = [0.0f32; 100];
    /// assert!(matches!(yin.process(&short), Err(YinError::FrameLength { .. })));
    /// # Ok::<(), YinError>(())
    /// ```
    pub fn process<F: Real>(&mut self, frame: &[F]) -> Result<PitchReading, YinError> {
        if self.load(frame)?.is_some() {
            return Ok(PitchReading::Unvoiced);
        }
        self.compute();
        let Some((lag, aperiodicity)) = self.best_lag() else {
            return Ok(PitchReading::Unvoiced);
        };
        Ok(PitchReading::Voiced {
            frequency: Hz::new(self.rate / self.refined_period(lag)),
            certainty: Normalized::clamped(1.0 - aperiodicity),
        })
    }

    /// Widens `frame` into the detector's buffer. Returns the index of the first sample that is
    /// not finite, which leaves the buffer unusable until the next load.
    pub(crate) fn load<F: Real>(&mut self, frame: &[F]) -> Result<Option<usize>, YinError> {
        if frame.len() != self.samples.len() {
            return Err(YinError::FrameLength {
                expected: self.samples.len(),
                got: frame.len(),
            });
        }
        for (i, (slot, &sample)) in self.samples.iter_mut().zip(frame).enumerate() {
            let value: f64 = sample.into();
            if !value.is_finite() {
                return Ok(Some(i));
            }
            *slot = value;
        }
        Ok(None)
    }

    /// Steps 2 and 3 of the paper over the loaded frame: fills `d` and `d'`. Energies that overflow
    /// `f64` make `d'` NaN or 1, so no lag is under any threshold and the frame is unvoiced.
    pub(crate) fn compute(&mut self) {
        let window = self.max_period;
        self.prefix[0] = 0.0;
        for (i, &x) in self.samples.iter().enumerate() {
            self.prefix[i + 1] = self.prefix[i] + x * x;
        }
        let energy = |start: usize| self.prefix[start + window] - self.prefix[start];

        // `r(tau) = sum_{j < W} x[j] x[j + tau]`: the correlation of the whole frame against its
        // first `W` samples.
        self.correlator
            .correlate(
                &self.samples,
                &self.samples[..window],
                &mut self.correlation,
            )
            .expect("the inputs fit the transform, whose output is its size");
        let e0 = energy(0);
        self.difference[0] = 0.0;
        for tau in 1..=window {
            self.difference[tau] = (e0 + energy(tau) - 2.0 * self.correlation[tau]).max(0.0);
        }

        self.cumulative[0] = 1.0;
        let floor = SILENCE_SHARE * e0;
        let mut running = 0.0;
        for tau in 1..=window {
            running += self.difference[tau];
            self.cumulative[tau] = if running > floor {
                self.difference[tau] * tau as f64 / running
            } else {
                1.0
            };
        }
    }

    /// Step 4 of the paper: the lag and its `d'`. The first lag under the threshold, walked down to
    /// its local minimum; failing that the global minimum if it is under 0.5.
    pub(crate) fn best_lag(&self) -> Option<(usize, f64)> {
        let d = &self.cumulative;
        let mut lag = self.min_period;
        while lag < self.max_period {
            if d[lag] < self.threshold {
                while lag + 1 < self.max_period && d[lag + 1] < d[lag] {
                    lag += 1;
                }
                return Some((lag, d[lag]));
            }
            lag += 1;
        }
        let (lag, best) = (self.min_period..=self.max_period)
            .map(|lag| (lag, d[lag]))
            .fold((self.min_period, d[self.min_period]), |a, b| {
                if b.1 < a.1 { b } else { a }
            });
        (best < GLOBAL_MINIMUM_LIMIT).then_some((lag, best))
    }

    /// Step 5 of the paper: the period of the minimum at `lag`, refined by the parabola through its
    /// neighbours.
    pub(crate) fn refined_period(&self, lag: usize) -> f64 {
        if lag < 1 || lag >= self.max_period {
            return lag as f64;
        }
        // The minimum of `d'` is the peak of its negation.
        let peak = parabolic_peak(
            -self.cumulative[lag - 1],
            -self.cumulative[lag],
            -self.cumulative[lag + 1],
        );
        lag as f64 + peak.offset
    }

    /// The sample rate, in hertz.
    pub(crate) fn rate(&self) -> f64 {
        self.rate
    }

    /// The shortest and longest lag searched.
    pub(crate) fn lags(&self) -> (usize, usize) {
        (self.min_period, self.max_period)
    }

    /// `d'` for lags `0..=max_period` of the last [`compute`](Self::compute).
    pub(crate) fn cumulative(&self) -> &[f64] {
        &self.cumulative
    }
}

#[cfg(test)]
mod tests;
