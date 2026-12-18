//! The YIN fundamental frequency estimator.

use tutti_dsp_analysis::{Correlator, CorrelatorError, parabolic_peak};
use tutti_units::{Hz, Normalized, PositiveHz, Real, SampleRate, Samples, Unit};

use crate::PitchReading;

/// The longest period `Yin` searches, in samples. A band whose lowest frequency needs more is
/// refused when the detector is built, so the cost of a frame has a bound fixed there.
pub const MAX_PERIOD: usize = 1 << 16;

/// With no lag under the threshold the global minimum of `d'` is taken only if it is under this
/// (the paper's step 3); a frame whose deepest dip is shallower is unvoiced.
const GLOBAL_MINIMUM_LIMIT: f64 = 0.5;

/// The cumulative mean normalized difference is not defined where the difference function sums to
/// nothing; a sum under this share of the frame's energy is that, and `d'` reads 1 (no dip).
const SILENCE_SHARE: f64 = 1e-10;

/// The absolute threshold on the cumulative mean normalized difference, within `0.01..=0.5`. The
/// paper's value is 0.1, the default; a lower one finds fewer pitches and fewer octave errors.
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

/// A band edge from a literal that is a frequency above zero.
const fn edge(hz: f64) -> PositiveHz {
    match PositiveHz::new(hz) {
        Some(edge) => edge,
        None => panic!("a literal band edge is finite and above zero"),
    }
}

/// The settings of a [`Yin`] detector.
///
/// ```
/// use tutti_dsp_pitch::YinConfig;
/// use tutti_units::{Hz, SampleRate};
///
/// let config = YinConfig::new(SampleRate::new(44_100.0).unwrap());
/// assert_eq!((config.lowest.get(), config.highest.get()), (50.0, 2000.0));
/// ```
///
/// # Serde
///
/// With the `serde` feature a config saves as its fields, each read back through its own type. The
/// order of the band and its fit to the rate are checked by [`Yin::new`], as for a config built by
/// hand.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct YinConfig {
    /// The sample rate of the frames.
    pub rate: SampleRate,
    /// The lowest fundamental searched. It sets the frame length, twice its period.
    pub lowest: PositiveHz,
    /// The highest fundamental searched, above `lowest` and at most half the sample rate.
    pub highest: PositiveHz,
    /// The absolute threshold on the cumulative mean normalized difference.
    pub threshold: YinThreshold,
}

impl YinConfig {
    /// The vocal and instrument band of 50 Hz to 2 kHz and the paper's threshold of 0.1.
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        Self {
            rate,
            lowest: edge(50.0),
            highest: edge(2000.0),
            threshold: YinThreshold::NEUTRAL,
        }
    }
}

/// What [`Yin::new`] and [`Yin::process`] refuse.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum YinError {
    /// The band is not ordered (`lowest` below `highest`), or it holds no whole lag.
    #[error("the band {lowest} to {highest} is not an ordered pair that holds a lag")]
    Band {
        /// The lowest frequency asked for.
        lowest: Hz,
        /// The highest frequency asked for.
        highest: Hz,
    },
    /// The highest frequency is above Nyquist.
    #[error("the band top {highest} is above Nyquist {nyquist}")]
    AboveNyquist {
        /// The highest frequency asked for.
        highest: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// The lowest frequency needs a period longer than [`MAX_PERIOD`].
    #[error("a period of {samples} samples is longer than {MAX_PERIOD}")]
    Period {
        /// The period of the lowest frequency, in samples (rounded down; saturated when huge).
        samples: usize,
    },
    /// The correlator refused its transform size. A band that passes the checks above never
    /// reaches it.
    #[error("the correlator refused its size: {0}")]
    Correlator(#[from] CorrelatorError),
    /// A frame is not the detector's frame length.
    #[error("a frame of {got} samples is not the {expected} the detector reads")]
    FrameLength {
        /// The detector's [`frame_len`](Yin::frame_len).
        expected: usize,
        /// The length given.
        got: usize,
    },
}

/// The YIN detector of de Cheveigné and Kawahara, "YIN, a fundamental frequency estimator for
/// speech and music", *J. Acoust. Soc. Am.* 111(4), 2002, steps 1 to 5:
///
/// 1. the difference function `d(tau) = sum_j (x[j] - x[j + tau])^2`, over a window of one longest
///    period, taken through the FFT ([`Correlator`]) as
///    `d(tau) = r(0) + e(tau) - 2 r(tau)`;
/// 2. the cumulative mean normalized difference `d'(tau) = d(tau) / ((1 / tau) sum_{j <= tau} d(j))`,
///    with `d'(0) = 1`;
/// 3. the absolute threshold: the first lag whose `d'` is under the threshold, walked down to the
///    local minimum, which keeps a deeper dip at a multiple of the period from being taken (the
///    octave error of the global minimum); with no lag under the threshold the global minimum is
///    taken if its `d'` is under 0.5, and the frame is unvoiced otherwise;
/// 4. parabolic interpolation of the minimum ([`parabolic_peak`] of the negated `d'`).
///
/// The paper's step 6, the best local estimate over neighbouring frames, is not done.
///
/// A frame is [`frame_len`](Self::frame_len) samples: twice the longest period of the band, which
/// the caller cuts from its signal. A frame reads the same whatever came before it. The plans, the
/// scratch and the correlator are made in [`new`](Self::new), so [`process`](Self::process)
/// allocates nothing and may run on the audio thread. The loop bounds are the lag range fixed
/// there.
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
    /// A detector for `config`.
    ///
    /// # Errors
    ///
    /// [`YinError::Band`] for a band that is not ordered or holds no lag;
    /// [`YinError::AboveNyquist`]; [`YinError::Period`] past [`MAX_PERIOD`];
    /// [`YinError::Correlator`] for a transform size the correlator refuses, which a band that
    /// passes the other checks does not give.
    pub fn new(config: YinConfig) -> Result<Self, YinError> {
        let YinConfig {
            rate,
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

    /// The length of the frame [`process`](Self::process) reads: twice the period of the lowest
    /// frequency.
    #[must_use]
    pub fn frame_len(&self) -> Samples {
        Samples::new(2 * self.max_period)
    }

    /// The pitch of `frame`, which is [`frame_len`](Self::frame_len) samples.
    ///
    /// A frame with a NaN or an infinity reads [`PitchReading::Unvoiced`], as does one with no
    /// difference to measure (silence, a constant). A voiced reading's frequency is the sample
    /// rate over the refined period, and its certainty is `1 - d'` at the chosen integer lag. It
    /// allocates nothing.
    ///
    /// # Errors
    ///
    /// [`YinError::FrameLength`] when `frame` is not [`frame_len`](Self::frame_len) long.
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

    /// Steps 1 and 2 over the loaded frame: fills `d` and `d'`. Energies that overflow `f64` make
    /// `d'` NaN or 1, so no lag is under any threshold and the frame is unvoiced.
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

    /// Step 3: the lag and its `d'`. The first lag under the threshold, walked down to its local
    /// minimum; failing that the global minimum if it is under 0.5.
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

    /// Step 4: the period of the minimum at `lag`, refined by the parabola through its neighbours.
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
