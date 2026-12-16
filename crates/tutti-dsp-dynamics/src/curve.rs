//! The static curves of the gain computers: [`CompressorCurve`], the compressor's, and
//! [`LimiterCurve`], the limiter's.

use tutti_buffers::Float;
use tutti_units::{Amplitude, CompressionRatio, Db};

use crate::common::MAX_KNEE;
use crate::error::{ControlsError, finite, within};

/// The gain reduction, in dB and at least 0, of the compressor's static curve at `input_db`, in
/// `F`: the static curve of a compressor, written as the reduction `x - y` of the output level
/// `y` (after Giannoulis, Massberg and Reiss, 2012, "Digital Dynamic Range Compressor Design: A
/// Tutorial and Analysis").
///
/// With `slope = 1 - 1/ratio` the reduction is 0 for `2 (x - T) < -W`, `slope (x - T + W/2)^2 /
/// (2 W)` inside the knee `|2 (x - T)| <= W` and `slope (x - T)` above it; a hard knee (`W = 0`)
/// is `slope * max(x - T, 0)`.
#[inline]
pub(crate) fn gain_reduction<F: Float>(input_db: F, threshold: F, ratio: F, knee: F) -> F {
    let slope = F::ONE - F::ONE / ratio;
    if knee <= F::ZERO {
        (input_db - threshold).max(F::ZERO) * slope
    } else {
        let two = F::lit(2.0);
        let below = threshold - knee / two;
        let above = threshold + knee / two;
        if input_db <= below {
            F::ZERO
        } else if input_db >= above {
            (input_db - threshold) * slope
        } else {
            let x = input_db - below;
            slope / (two * knee) * x * x
        }
    }
}

/// The upward counterpart of [`gain_reduction`]: the lift, in dB and at least 0, a level under the
/// threshold is given. It is the reduction curve mirrored about the threshold, so a ratio of 1
/// lifts nothing and the lift is continuous at the knee's edges.
#[inline]
pub(crate) fn upward_gain_lift<F: Float>(input_db: F, threshold: F, ratio: F, knee: F) -> F {
    gain_reduction(F::lit(2.0) * threshold - input_db, threshold, ratio, knee)
}

/// The static curve of a downward compressor: the output level for an input level, from a
/// threshold, a ratio and a knee (after Giannoulis, Massberg and Reiss, 2012, "Digital Dynamic
/// Range Compressor Design: A Tutorial and Analysis").
///
/// With `T` the threshold, `R` the ratio and `W` the knee, the output `y` for the input `x` is
///
/// ```text
///   y = x                                   for x < T - W/2
///   y = x + (1/R - 1) (x - T + W/2)^2 / 2W  for T - W/2 <= x <= T + W/2
///   y = T + (x - T) / R                     for x > T + W/2
/// ```
///
/// The middle piece is the quadratic that leaves the first line at `T - W/2` with its slope 1 and
/// reaches the last line at `T + W/2` with its slope `1/R`, so the curve and its slope are
/// continuous. A hard knee (`W = 0`) is the first and the last line.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::CompressorCurve;
/// use tutti_units::{CompressionRatio, Db};
///
/// // 4:1 over -20 dB, a hard knee: 12 dB over the threshold comes out 3 dB over it.
/// let curve = CompressorCurve::new(Db::new(-20.0), CompressionRatio::new(4.0), Db::new(0.0)).unwrap();
/// assert_eq!(curve.output(Db::new(-8.0)), Db::new(-17.0));
/// assert_eq!(curve.reduction(Db::new(-8.0)), Db::new(9.0));
/// assert_eq!(curve.output(Db::new(-30.0)), Db::new(-30.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorCurve {
    threshold: Db,
    ratio: CompressionRatio,
    knee: Db,
}

impl CompressorCurve {
    /// The curve over `threshold` at `ratio`, with a soft knee `knee` wide centred on the
    /// threshold (0 dB is a hard knee).
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold or a knee that is not finite or a ratio that is
    /// NaN (an infinite ratio is a limiter's) and [`ControlsError::OutOfRange`] for a ratio under 1
    /// (a compressor does not expand) or a knee outside 0 to 400 dB.
    pub fn new(threshold: Db, ratio: CompressionRatio, knee: Db) -> Result<Self, ControlsError> {
        finite("threshold", threshold.get())?;
        Self::check_ratio(ratio)?;
        within(
            "knee",
            knee.get(),
            0.0,
            MAX_KNEE.get(),
            "within 0 to 400 dB",
        )?;
        Ok(Self {
            threshold,
            ratio,
            knee,
        })
    }

    pub(crate) fn check_ratio(ratio: CompressionRatio) -> Result<(), ControlsError> {
        let r = ratio.get();
        if r.is_nan() {
            return Err(ControlsError::NotFinite {
                control: "ratio",
                value: r,
            });
        }
        if r < 1.0 {
            return Err(ControlsError::OutOfRange {
                control: "ratio",
                value: r,
                must: "at least 1",
            });
        }
        Ok(())
    }

    /// The gain reduction at the input level `input`: how many dB under `input` the output is, 0
    /// or more.
    #[must_use]
    pub fn reduction(&self, input: Db) -> Db {
        Db::new(gain_reduction(
            input.get(),
            self.threshold.get(),
            self.ratio.get(),
            self.knee.get(),
        ))
    }

    /// The output level for the input level `input`.
    #[must_use]
    pub fn output(&self, input: Db) -> Db {
        input - self.reduction(input)
    }
}

/// The limiter's static curve: the gain for a peak, from a threshold and a ceiling, fixed across a
/// block.
///
/// The threshold drives the input. With `drive = ceiling - threshold` (a gain, in dB a difference)
/// the gain at a peak is `min(drive, ceiling / peak)`, so the output peak is `min(peak * drive,
/// ceiling)`: a signal under the threshold is moved by the drive (a boost when the ceiling is
/// above the threshold, a cut when below), and a louder one stops at the ceiling. The two
/// pieces meet at `peak == threshold`, so the curve is continuous and monotonic whatever the
/// ordering of the ceiling and the threshold.
///
/// To keep every gain finite in `f32`, the narrowest float a processor runs in, the figures are
/// limited: the gap `ceiling - threshold` to 760 dB, the threshold's amplitude to at least
/// `f32::MIN_POSITIVE`, the ceiling's to at most 1e37 and to `f32::MAX` times the threshold's.
/// None of this moves a curve whose ceiling is under 740 dB and no more than about 770 dB over its
/// threshold.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::LimiterCurve;
/// use tutti_units::{Amplitude, Db};
///
/// let curve = LimiterCurve::new(Db::new(-6.0), Db::new(0.0));
/// // A peak over the threshold is brought to the ceiling, 0 dB.
/// let peak = Amplitude::new(2.0).unwrap();
/// assert!((curve.gain(peak).get() * peak.get() - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimiterCurve {
    /// The threshold as an amplitude.
    threshold: f64,
    /// The ceiling as an amplitude: the gain over the threshold is this over the peak.
    over: f64,
    /// The gain at or under the threshold.
    below: f64,
}

impl LimiterCurve {
    const MAX_GAP: f64 = 760.0;
    const MAX_OVER: f64 = 1.0e37;

    /// The curve for `threshold` and `ceiling`. A NaN reads as 0 dB.
    #[must_use]
    pub fn new(threshold: Db, ceiling: Db) -> Self {
        let zero = |db: Db| if db.get().is_nan() { 0.0 } else { db.get() };
        let (threshold, ceiling) = (zero(threshold), zero(ceiling));
        let amplitude = |db: f64| Db::new(db).to_amplitude().get();
        let gap = (ceiling - threshold).min(Self::MAX_GAP);
        let threshold_lin = amplitude(threshold).max(f64::from(f32::MIN_POSITIVE));
        // `over / peak` for a peak over the threshold is at most `over / threshold`: limited to
        // `f32::MAX`, so the gain is finite whatever the peak.
        let over = amplitude(ceiling)
            .min(Self::MAX_OVER)
            .min(threshold_lin * f64::from(f32::MAX));
        Self {
            threshold: threshold_lin,
            over,
            below: amplitude(gap).min(over / threshold_lin),
        }
    }

    /// The gain for a peak amplitude. It divides by `peak` only when `peak` is over the threshold,
    /// which is above 0, so the divisor is never zero.
    #[must_use]
    pub fn gain(&self, peak: Amplitude) -> Amplitude {
        Amplitude::clamped(self.in_float::<f64>().gain(peak.get()))
    }

    /// This curve's figures in `F`, crossed once, for a per-sample gain.
    pub(crate) fn in_float<F: Float>(&self) -> FloatCurve<F> {
        FloatCurve {
            threshold: F::from_design(self.threshold),
            over: F::from_design(self.over),
            below: F::from_design(self.below),
        }
    }
}

/// A [`LimiterCurve`] in `F`: the figures as bare amplitudes, so a per-sample gain crosses
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FloatCurve<F> {
    threshold: F,
    over: F,
    below: F,
}

impl<F: Float> FloatCurve<F> {
    /// The gain for a peak given in `F`. A NaN takes `below`.
    #[inline]
    pub(crate) fn gain(&self, peak: F) -> F {
        if peak > self.threshold {
            self.over / peak
        } else {
            self.below
        }
    }
}

#[cfg(test)]
mod tests;
