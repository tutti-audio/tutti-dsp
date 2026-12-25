use tutti_buffers::Float;
use tutti_units::{Amplitude, CompressionRatio, Db};

use crate::common::{MAX_KNEE, MAX_RANGE, MAX_THRESHOLD, clamp_db};
use crate::error::{ControlsError, finite, within};

/// The static gain computer of a [`Dynamics`](crate::Dynamics) processor: a level in dB maps to a gain
/// change in dB, the middle of the three stages of a feed-forward dynamics processor, between the
/// level detector and the gain smoothing.
///
/// The gain change is at most 0 dB for a curve that cuts ([`CompressorCurve`]) and at least 0 dB for
/// one that lifts ([`UpwardCompressorCurve`], [`UpwardExpanderCurve`]); the processor smooths it with
/// the attack while it moves away from 0 dB and the release while it moves back. The curve is a
/// value, checked when it is built, and has a threshold that a processor can drive per frame.
///
/// The curves are [`CompressorCurve`], the compressor's, [`UpwardCompressorCurve`] and
/// [`UpwardExpanderCurve`], their upward counterparts, and [`LimiterCurve`], the limiter's.
///
/// # Examples
///
/// A curve of one's own, a fixed cut of 6 dB over a threshold:
///
/// ```
/// use tutti_buffers::Float;
/// use tutti_dsp_dynamics::GainCurve;
/// use tutti_units::Db;
///
/// #[derive(Clone, Copy, Debug)]
/// struct Duck(Db);
///
/// impl GainCurve for Duck {
///     fn threshold(&self) -> Db {
///         self.0
///     }
///     fn gain_change<F: Float>(&self, level: F, threshold: F) -> F {
///         if level > threshold { F::lit(-6.0) } else { F::ZERO }
///     }
/// }
///
/// assert_eq!(Duck(Db::new(-20.0)).gain_change(-10.0f64, -20.0), -6.0);
/// ```
pub trait GainCurve: Copy {
    /// The level, in dB, at which the curve starts to act: the one a processor's per-frame threshold
    /// signal stands in for.
    fn threshold(&self) -> Db;

    /// The gain change in dB the curve asks for at the level `level` dB when its threshold is
    /// `threshold` dB (the curve's own, or the frame's from a signal): at most 0 for a cut, at least
    /// 0 for a lift. `level` is finite; a processor's level is at least [`Db::FLOOR`].
    ///
    /// Under [`Db::FLOOR`] `gain_change` must be monotone in `level`: a
    /// [tail](crate::Dynamics::tail) is read from its value there, which tells whether a key filter
    /// still ringing under the floor can move the gain.
    fn gain_change<F: Float>(&self, level: F, threshold: F) -> F;
}

/// The gain reduction, in dB and at least 0, of the compressor's static curve at `input_db`, in
/// `F`: the static curve of a compressor, written as the reduction `x - y` of the output level
/// `y`.
///
/// With `slope = 1 - 1/ratio` the reduction is 0 for `2 (x - T) < -W`, `slope (x - T + W/2)^2 /
/// (2 W)` inside the knee `|2 (x - T)| <= W` and `slope (x - T)` above it; a hard knee (`W = 0`)
/// is `slope * max(x - T, 0)`.
#[inline]
pub(crate) fn gain_reduction<F: Float>(input_db: F, threshold: F, ratio: F, knee: F) -> F {
    knee_ramp(input_db, threshold, knee, F::ONE - F::ONE / ratio)
}

/// The ramp `slope * max(x - T, 0)` of a level `x` over a threshold `T`, with its corner rounded into
/// a quadratic over the knee `W` centred on `T`: 0 for `2 (x - T) < -W`, `slope (x - T + W/2)^2 /
/// (2 W)` inside the knee and `slope (x - T)` above it. The quadratic leaves 0 at the knee's lower
/// edge with slope 0 and reaches the line at the upper edge with slope `slope`, so the ramp and its
/// slope are continuous.
#[inline]
pub(crate) fn knee_ramp<F: Float>(input_db: F, threshold: F, knee: F, slope: F) -> F {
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
/// threshold, a ratio and a knee. For compressor design in general see Giannoulis, Massberg and
/// Reiss, "Digital dynamic range compressor design: a tutorial and analysis", *J. Audio Eng. Soc.*
/// 60(6), 2012.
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
/// let curve = CompressorCurve::new(Db::new(-20.0), Some(CompressionRatio::new(4.0).unwrap()), Db::new(0.0)).unwrap();
/// assert_eq!(curve.output(Db::new(-8.0)), Db::new(-17.0));
/// assert_eq!(curve.reduction(Db::new(-8.0)), Db::new(9.0));
/// assert_eq!(curve.output(Db::new(-30.0)), Db::new(-30.0));
/// ```
///
/// With the `serde` feature a curve saves as its threshold, ratio and knee (a ratio of `None` as
/// `null`) and is read back through [`new`](Self::new), which refuses a threshold outside 400 dB
/// either way and a knee outside 0 to 400 dB; the ratio is a [`CompressionRatio`], so a ratio under 1,
/// NaN or infinite is refused as it is read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "CompressorCurveForm", try_from = "CompressorCurveForm")
)]
pub struct CompressorCurve {
    threshold: Db,
    ratio: Option<CompressionRatio>,
    knee: Db,
}

impl CompressorCurve {
    /// The curve over `threshold` at `ratio`, with a soft knee `knee` wide centred on the
    /// threshold (0 dB is a hard knee). A `ratio` of `None` has no limit: every dB over the
    /// threshold is cut, so the output stays at the threshold (a limiter's).
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold or a knee that is not finite and
    /// [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`]) or a knee outside 0 to 400 dB
    /// ([`MAX_KNEE`]). A ratio needs no check: a [`CompressionRatio`] is finite and
    /// at least 1. [`clamped`](Self::clamped) takes the same values and moves what is outside into
    /// the ranges.
    pub fn new(
        threshold: Db,
        ratio: Option<CompressionRatio>,
        knee: Db,
    ) -> Result<Self, ControlsError> {
        within(
            "threshold",
            threshold.get(),
            -MAX_THRESHOLD.get(),
            MAX_THRESHOLD.get(),
            "within 400 dB either way",
        )?;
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

    /// The curve [`new`](Self::new) builds, with a threshold moved into 400 dB either way
    /// ([`MAX_THRESHOLD`]) and a knee into 0 to 400 dB
    /// ([`MAX_KNEE`]), so no value is refused. A threshold or a knee that is NaN
    /// reads as 0 dB. A ratio is already in its range by its type; use
    /// [`CompressionRatio::clamped`] to bring a plain number into it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{CompressorCurve, MAX_KNEE};
    /// use tutti_units::{CompressionRatio, Db};
    ///
    /// let ratio = Some(CompressionRatio::clamped(4.0));
    /// let curve = CompressorCurve::clamped(Db::new(f64::NAN), ratio, Db::new(1e9));
    /// assert_eq!(curve, CompressorCurve::new(Db::new(0.0), ratio, MAX_KNEE).unwrap());
    /// ```
    #[must_use]
    pub fn clamped(threshold: Db, ratio: Option<CompressionRatio>, knee: Db) -> Self {
        Self {
            threshold: clamp_db(threshold, -MAX_THRESHOLD, MAX_THRESHOLD),
            ratio,
            knee: clamp_db(knee, Db::UNITY, MAX_KNEE),
        }
    }

    /// The level under which the curve asks nothing, the lower edge of its knee; `None` when it
    /// asks nothing of a key at full scale either.
    pub(crate) fn acts_over(&self) -> Option<Db> {
        let (threshold, knee) = (self.threshold.get(), self.knee.get());
        (self.gain_change(0.0f64, threshold) != 0.0).then(|| Db::new(threshold - 0.5 * knee))
    }

    /// The gain reduction at the input level `input`: how many dB under `input` the output is, 0
    /// or more.
    #[must_use]
    pub fn reduction(&self, input: Db) -> Db {
        Db::new(gain_reduction(
            input.get(),
            self.threshold.get(),
            ratio_in(self.ratio),
            self.knee.get(),
        ))
    }

    /// The output level for the input level `input`.
    #[must_use]
    pub fn output(&self, input: Db) -> Db {
        input - self.reduction(input)
    }
}

impl Default for CompressorCurve {
    /// The curve that does nothing: threshold 0 dB, ratio 1 and a hard knee.
    fn default() -> Self {
        Self {
            threshold: Db::UNITY,
            ratio: Some(CompressionRatio::UNITY),
            knee: Db::UNITY,
        }
    }
}

impl GainCurve for CompressorCurve {
    fn threshold(&self) -> Db {
        self.threshold
    }

    /// The negative of the [`reduction`](CompressorCurve::reduction).
    #[inline]
    fn gain_change<F: Float>(&self, level: F, threshold: F) -> F {
        -gain_reduction(
            level,
            threshold,
            ratio_in(self.ratio),
            F::from_unit(self.knee),
        )
    }
}

/// The static curve of an upward compressor: it lifts the levels under a threshold toward it and
/// leaves the levels over it as they are. The ratio acts below the threshold.
///
/// This is the downward curve ([`CompressorCurve`]) turned half a turn about the point `(T, T)`,
/// `y(x) = 2 T - y_down(2 T - x)`. There is no standard upward curve; this form is derived here
/// from the half turn. With `T` the threshold, `R` the ratio and `W` the knee, the output `y` for
/// the input `x` is
///
/// ```text
///   y = x                                    for x > T + W/2
///   y = x + (1 - 1/R) (T + W/2 - x)^2 / 2W   for T - W/2 <= x <= T + W/2
///   y = T - (T - x) / R                      for x < T - W/2
/// ```
///
/// The lift `y - x` is 0 over the knee, rises along the quadratic and then by `1 - 1/R` dB for each dB
/// the input falls under the threshold, with no bound: a level far under the threshold is lifted
/// far, so the curve has a `range`, the most it lifts, 0 to 400 dB: the lift is the line's or the
/// range, whichever is less. A ratio of 1 lifts nothing. An input that is not finite is left as it
/// is.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::UpwardCompressorCurve;
/// use tutti_units::{CompressionRatio, Db};
///
/// // 2:1 under -40 dB, a hard knee, lifting at most 12 dB: a signal 20 dB under the threshold comes
/// // out 10 dB under it, and one 60 dB under it is lifted by the range and no more.
/// let curve = UpwardCompressorCurve::new(
///     Db::new(-40.0),
///     Some(CompressionRatio::new(2.0).unwrap()),
///     Db::new(0.0),
///     Db::new(12.0),
/// )
/// .unwrap();
/// assert_eq!(curve.output(Db::new(-60.0)), Db::new(-50.0));
/// assert_eq!(curve.lift(Db::new(-60.0)), Db::new(10.0));
/// assert_eq!(curve.lift(Db::new(-100.0)), Db::new(12.0));
/// assert_eq!(curve.output(Db::new(-20.0)), Db::new(-20.0));
/// ```
///
/// With the `serde` feature a curve saves as its threshold, ratio, knee and range (a ratio of `None`
/// as `null`) and is read back through [`new`](Self::new), which refuses what the curve's checks
/// refuse.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "UpwardCurveForm", try_from = "UpwardCurveForm")
)]
pub struct UpwardCompressorCurve {
    threshold: Db,
    ratio: Option<CompressionRatio>,
    knee: Db,
    range: Db,
}

impl UpwardCompressorCurve {
    /// The curve under `threshold` at `ratio`, with a soft knee `knee` wide centred on the
    /// threshold (0 dB is a hard knee), lifting by at most `range`. A `ratio` of `None` has no
    /// limit: every level under the threshold is lifted to it, up to the range.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold, a knee or a range that is not finite and
    /// [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`]), a knee outside 0 to 400 dB
    /// ([`MAX_KNEE`]) or a range outside 0 to 400 dB
    /// ([`MAX_RANGE`]). A ratio needs no check: a [`CompressionRatio`] is finite
    /// and at least 1, and `None` lifts every level under the threshold to it.
    /// [`clamped`](Self::clamped) takes the same values and moves what is outside into the ranges.
    pub fn new(
        threshold: Db,
        ratio: Option<CompressionRatio>,
        knee: Db,
        range: Db,
    ) -> Result<Self, ControlsError> {
        CompressorCurve::new(threshold, ratio, knee)?;
        check_range(range)?;
        Ok(Self {
            threshold,
            ratio,
            knee,
            range,
        })
    }

    /// The curve [`new`](Self::new) builds, with a threshold moved into 400 dB either way
    /// ([`MAX_THRESHOLD`]), a knee into 0 to 400 dB
    /// ([`MAX_KNEE`]) and a range into 0 to 400 dB
    /// ([`MAX_RANGE`]), so no value is refused. A threshold, knee or range that
    /// is NaN reads as 0 dB.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{MAX_RANGE, UpwardCompressorCurve};
    /// use tutti_units::{CompressionRatio, Db};
    ///
    /// let ratio = Some(CompressionRatio::clamped(2.0));
    /// let curve = UpwardCompressorCurve::clamped(Db::new(-40.0), ratio, Db::new(0.0), Db::new(1e9));
    /// assert_eq!(curve, UpwardCompressorCurve::new(Db::new(-40.0), ratio, Db::new(0.0), MAX_RANGE).unwrap());
    /// ```
    #[must_use]
    pub fn clamped(threshold: Db, ratio: Option<CompressionRatio>, knee: Db, range: Db) -> Self {
        Self {
            threshold: clamp_db(threshold, -MAX_THRESHOLD, MAX_THRESHOLD),
            ratio,
            knee: clamp_db(knee, Db::UNITY, MAX_KNEE),
            range: clamp_db(range, Db::UNITY, MAX_RANGE),
        }
    }

    /// The most the curve lifts a level, in dB.
    #[must_use]
    pub fn range(&self) -> Db {
        self.range
    }

    /// The gain lift at the input level `input`: how many dB over `input` the output is, 0 or more.
    #[must_use]
    pub fn lift(&self, input: Db) -> Db {
        if !input.get().is_finite() {
            return Db::UNITY;
        }
        Db::new(self.gain_change(input.get(), self.threshold.get()))
    }

    /// The output level for the input level `input`.
    #[must_use]
    pub fn output(&self, input: Db) -> Db {
        input + self.lift(input)
    }
}

impl GainCurve for UpwardCompressorCurve {
    fn threshold(&self) -> Db {
        self.threshold
    }

    /// The lift, capped at the range.
    #[inline]
    fn gain_change<F: Float>(&self, level: F, threshold: F) -> F {
        upward_gain_lift(
            level,
            threshold,
            ratio_in(self.ratio),
            F::from_unit(self.knee),
        )
        .min(F::from_unit(self.range))
    }
}

/// The static curve of an upward expander: it lifts the levels over a threshold by more than they
/// rise, and leaves the levels under it as they are. The ratio acts above the threshold.
///
/// Each dB of the input over the threshold comes out `R` dB over it, so the dynamic range over the
/// threshold grows by the ratio. There is no standard upward expander curve; the form is
/// derived here, the quadratic by the argument [`CompressorCurve`]'s comment makes. With `T`
/// the threshold, `R` the ratio and `W` the knee, the output `y` for the input `x` is
///
/// ```text
///   y = x                                    for x < T - W/2
///   y = x + (R - 1) (x - T + W/2)^2 / 2W     for T - W/2 <= x <= T + W/2
///   y = T + R (x - T)                        for x > T + W/2
/// ```
///
/// The middle piece is the quadratic that leaves the first line at `T - W/2` with slope 1 and reaches
/// the last at `T + W/2` with slope `R`, so the curve and its slope are continuous. The lift `y - x`
/// is 0 under the knee and `(R - 1)` dB for each dB over the threshold, with no bound: the curve has a
/// `range`, the most it lifts, 0 to 400 dB, which holds a loud level from being lifted without limit.
/// A ratio of 1 lifts nothing. An input that is not finite is left as it is.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::UpwardExpanderCurve;
/// use tutti_units::{CompressionRatio, Db};
///
/// // 2:1 over -30 dB, a hard knee, lifting at most 12 dB: a signal 10 dB over the threshold comes
/// // out 20 dB over it, and one 30 dB over it is lifted by the range and no more.
/// let curve = UpwardExpanderCurve::new(
///     Db::new(-30.0),
///     CompressionRatio::new(2.0).unwrap(),
///     Db::new(0.0),
///     Db::new(12.0),
/// )
/// .unwrap();
/// assert_eq!(curve.output(Db::new(-20.0)), Db::new(-10.0));
/// assert_eq!(curve.lift(Db::new(-20.0)), Db::new(10.0));
/// assert_eq!(curve.lift(Db::new(0.0)), Db::new(12.0));
/// assert_eq!(curve.output(Db::new(-50.0)), Db::new(-50.0));
/// ```
///
/// With the `serde` feature a curve saves as its threshold, ratio, knee and range, and is read back
/// through [`new`](Self::new), which refuses what the curve's checks refuse; the ratio is a
/// [`CompressionRatio`], so a ratio that is not finite or is under 1 is refused as it is read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "UpwardCurveForm", try_from = "UpwardExpanderCurveForm")
)]
pub struct UpwardExpanderCurve {
    threshold: Db,
    ratio: CompressionRatio,
    knee: Db,
    range: Db,
}

impl UpwardExpanderCurve {
    /// The curve over `threshold` at `ratio`, with a soft knee `knee` wide centred on the
    /// threshold (0 dB is a hard knee), lifting by at most `range`.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold, a knee or a range that is not finite and
    /// [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`]), a knee outside 0 to 400 dB
    /// ([`MAX_KNEE`]) or a range outside 0 to 400 dB
    /// ([`MAX_RANGE`]). A ratio with no limit would lift without bound, so the
    /// ratio is not an `Option`. [`clamped`](Self::clamped) takes the same values and moves what
    /// is outside into the ranges.
    pub fn new(
        threshold: Db,
        ratio: CompressionRatio,
        knee: Db,
        range: Db,
    ) -> Result<Self, ControlsError> {
        // A ratio with no limit would lift without bound, so only a ratio is taken.
        CompressorCurve::new(threshold, Some(ratio), knee)?;
        check_range(range)?;
        Ok(Self {
            threshold,
            ratio,
            knee,
            range,
        })
    }

    /// The curve [`new`](Self::new) builds, with a threshold moved into 400 dB either way
    /// ([`MAX_THRESHOLD`]), a knee into 0 to 400 dB
    /// ([`MAX_KNEE`]) and a range into 0 to 400 dB
    /// ([`MAX_RANGE`]), so no value is refused. A threshold, knee or range that
    /// is NaN reads as 0 dB.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::UpwardExpanderCurve;
    /// use tutti_units::{CompressionRatio, Db};
    ///
    /// let ratio = CompressionRatio::clamped(2.0);
    /// let curve = UpwardExpanderCurve::clamped(Db::new(-1e9), ratio, Db::new(f64::NAN), Db::new(12.0));
    /// let edge = UpwardExpanderCurve::new(Db::new(-400.0), ratio, Db::new(0.0), Db::new(12.0)).unwrap();
    /// assert_eq!(curve, edge);
    /// ```
    #[must_use]
    pub fn clamped(threshold: Db, ratio: CompressionRatio, knee: Db, range: Db) -> Self {
        Self {
            threshold: clamp_db(threshold, -MAX_THRESHOLD, MAX_THRESHOLD),
            ratio,
            knee: clamp_db(knee, Db::UNITY, MAX_KNEE),
            range: clamp_db(range, Db::UNITY, MAX_RANGE),
        }
    }

    /// The most the curve lifts a level, in dB.
    #[must_use]
    pub fn range(&self) -> Db {
        self.range
    }

    /// The gain lift at the input level `input`: how many dB over `input` the output is, 0 or more.
    #[must_use]
    pub fn lift(&self, input: Db) -> Db {
        if !input.get().is_finite() {
            return Db::UNITY;
        }
        Db::new(self.gain_change(input.get(), self.threshold.get()))
    }

    /// The output level for the input level `input`.
    #[must_use]
    pub fn output(&self, input: Db) -> Db {
        input + self.lift(input)
    }
}

impl GainCurve for UpwardExpanderCurve {
    fn threshold(&self) -> Db {
        self.threshold
    }

    /// The lift, capped at the range.
    #[inline]
    fn gain_change<F: Float>(&self, level: F, threshold: F) -> F {
        knee_ramp(
            level,
            threshold,
            F::from_unit(self.knee),
            F::from_unit(self.ratio) - F::ONE,
        )
        .min(F::from_unit(self.range))
    }
}

/// `range` if it is finite and within 0 to 400 dB: the most an upward curve lifts.
fn check_range(range: Db) -> Result<(), ControlsError> {
    within(
        "range",
        range.get(),
        0.0,
        MAX_RANGE.get(),
        "within 0 to 400 dB",
    )
    .map(|_| ())
}

/// The static gain of a limiter: the gain applied to a signal with a given peak, from a threshold and
/// a ceiling. The curve is this crate's own design, not a textbook's.
///
/// A peak at or under the threshold gets a fixed gain of `ceiling - threshold` in dB, a boost when
/// the ceiling is above the threshold and a cut when below. A louder peak gets the gain that takes
/// it exactly to the ceiling, `ceiling / peak`. In all, the gain at a peak is
/// `min(drive, ceiling / peak)` with `drive = ceiling - threshold`, so the output peak is
/// `min(peak * drive, ceiling)`. The two parts meet at the threshold, so the curve is continuous
/// and monotonic whatever the ordering of the ceiling and the threshold.
///
/// To keep every gain finite in `f32`, the narrowest float a processor runs in, the figures are
/// limited:
///
/// - the gap `ceiling - threshold` to 760 dB;
/// - the threshold's amplitude to at least `f32::MIN_POSITIVE`;
/// - the ceiling's amplitude to at most 1e37 and to `f32::MAX` times the threshold's.
///
/// A curve whose ceiling is under 740 dB and no more than about 770 dB over its threshold is not
/// moved by these limits.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::LimiterCurve;
/// use tutti_units::{Amplitude, Db};
///
/// let curve = LimiterCurve::new(Db::new(-6.0), Db::new(0.0))?;
/// // A peak over the threshold is brought to the ceiling, 0 dB.
/// let peak = Amplitude::new(2.0).unwrap();
/// assert!((curve.gain(peak).get() * peak.get() - 1.0).abs() < 1e-12);
/// assert!(LimiterCurve::new(Db::new(f64::NAN), Db::new(0.0)).is_err());
/// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
/// ```
///
/// With the `serde` feature a curve saves as the three amplitudes it holds and is read back through a
/// check of what [`new`](Self::new) guarantees of them: a threshold of at least the smallest normal
/// `f32` and finite, a level over it that is not negative and at most `1e37` and `f32::MAX` times
/// the threshold, and a gain below it that is not negative and at most the level over the threshold
/// (each bound to within a relative `1e-9`, which a text format's rounding can move them by). A
/// curve read back therefore gives a finite gain for any peak, in `f32` or `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "LimiterCurveForm", try_from = "LimiterCurveForm")
)]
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

    /// The curve for `threshold` and `ceiling`.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold or a ceiling that is not finite and
    /// [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`]). A ceiling has no range of its own: the figures
    /// above limit what it reaches. [`clamped`](Self::clamped) takes the same values and moves
    /// what is outside the range.
    pub fn new(threshold: Db, ceiling: Db) -> Result<Self, ControlsError> {
        let threshold = within(
            "threshold",
            threshold.get(),
            -MAX_THRESHOLD.get(),
            MAX_THRESHOLD.get(),
            "within 400 dB either way",
        )?;
        let ceiling = finite("ceiling", ceiling.get())?;
        Ok(Self::from_db(threshold, ceiling))
    }

    /// The curve [`new`](Self::new) builds, with a threshold moved into 400 dB either way
    /// ([`MAX_THRESHOLD`]) and a ceiling that is not finite moved to the
    /// largest or smallest finite level, so no value is refused. A threshold or a ceiling that is
    /// NaN reads as 0 dB.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::LimiterCurve;
    /// use tutti_units::Db;
    ///
    /// let curve = LimiterCurve::clamped(Db::new(f64::NEG_INFINITY), Db::new(f64::NAN));
    /// assert_eq!(curve, LimiterCurve::new(Db::new(-400.0), Db::new(0.0)).unwrap());
    /// ```
    #[must_use]
    pub fn clamped(threshold: Db, ceiling: Db) -> Self {
        let (threshold, ceiling) = Self::clamped_levels(threshold, ceiling);
        Self::from_db(threshold.get(), ceiling.get())
    }

    /// The `threshold` and `ceiling` [`clamped`](Self::clamped) builds its curve from.
    pub(crate) fn clamped_levels(threshold: Db, ceiling: Db) -> (Db, Db) {
        let ceiling = if ceiling.get().is_nan() {
            Db::UNITY
        } else {
            Db::new(ceiling.get().clamp(f64::MIN, f64::MAX))
        };
        (clamp_db(threshold, -MAX_THRESHOLD, MAX_THRESHOLD), ceiling)
    }

    /// The curve of a finite `threshold` within 400 dB either way and a finite `ceiling`.
    fn from_db(threshold: f64, ceiling: f64) -> Self {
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
    /// The gain at or under the threshold, which a quiet signal gets.
    #[inline]
    pub(crate) fn below(&self) -> F {
        self.below
    }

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

/// The ratio of a curve in the float `F`: a ratio of `None` is infinity, whose slope `1 - 1/R` is
/// exactly 1, the hard limit. A ratio the curve took is finite or `None`, so this is the one place
/// an infinity is a number.
#[inline]
pub(crate) fn ratio_in<F: Float>(ratio: Option<CompressionRatio>) -> F {
    ratio.map_or(F::INFINITY, F::from_unit)
}

/// The saved form of [`CompressorCurve`]: the arguments of [`CompressorCurve::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "CompressorCurve")]
struct CompressorCurveForm {
    threshold: Db,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    ratio: Option<CompressionRatio>,
    knee: Db,
}

#[cfg(feature = "serde")]
impl From<CompressorCurve> for CompressorCurveForm {
    fn from(curve: CompressorCurve) -> Self {
        Self {
            threshold: curve.threshold,
            ratio: curve.ratio,
            knee: curve.knee,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<CompressorCurveForm> for CompressorCurve {
    type Error = ControlsError;

    fn try_from(form: CompressorCurveForm) -> Result<Self, ControlsError> {
        Self::new(form.threshold, form.ratio, form.knee)
    }
}

/// The saved form of [`UpwardCompressorCurve`] and [`UpwardExpanderCurve`]: the arguments of their
/// `new`.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "UpwardCurve")]
struct UpwardCurveForm {
    threshold: Db,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    ratio: Option<CompressionRatio>,
    knee: Db,
    range: Db,
}

#[cfg(feature = "serde")]
impl From<UpwardCompressorCurve> for UpwardCurveForm {
    fn from(curve: UpwardCompressorCurve) -> Self {
        Self {
            threshold: curve.threshold,
            ratio: curve.ratio,
            knee: curve.knee,
            range: curve.range,
        }
    }
}

#[cfg(feature = "serde")]
impl From<UpwardExpanderCurve> for UpwardCurveForm {
    fn from(curve: UpwardExpanderCurve) -> Self {
        Self {
            threshold: curve.threshold,
            ratio: Some(curve.ratio),
            knee: curve.knee,
            range: curve.range,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<UpwardCurveForm> for UpwardCompressorCurve {
    type Error = ControlsError;

    fn try_from(form: UpwardCurveForm) -> Result<Self, ControlsError> {
        Self::new(form.threshold, form.ratio, form.knee, form.range)
    }
}

/// The saved form of [`UpwardExpanderCurve`]: the arguments of [`UpwardExpanderCurve::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "UpwardExpanderCurve")]
struct UpwardExpanderCurveForm {
    threshold: Db,
    ratio: CompressionRatio,
    knee: Db,
    range: Db,
}

#[cfg(feature = "serde")]
impl TryFrom<UpwardExpanderCurveForm> for UpwardExpanderCurve {
    type Error = ControlsError;

    fn try_from(form: UpwardExpanderCurveForm) -> Result<Self, ControlsError> {
        Self::new(form.threshold, form.ratio, form.knee, form.range)
    }
}

/// The saved form of [`LimiterCurve`]: its three amplitudes.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "LimiterCurve")]
struct LimiterCurveForm {
    threshold: f64,
    over: f64,
    below: f64,
}

#[cfg(feature = "serde")]
impl From<LimiterCurve> for LimiterCurveForm {
    fn from(curve: LimiterCurve) -> Self {
        Self {
            threshold: curve.threshold,
            over: curve.over,
            below: curve.below,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<LimiterCurveForm> for LimiterCurve {
    type Error = ControlsError;

    fn try_from(form: LimiterCurveForm) -> Result<Self, ControlsError> {
        // The relative room a text format's rounding may move a bound by.
        const SLACK: f64 = 1.0 + 1.0e-9;
        let smallest = f64::from(f32::MIN_POSITIVE);
        let threshold = within(
            "threshold",
            form.threshold,
            smallest,
            f64::MAX,
            "at least the smallest normal f32 and finite",
        )?;
        let most_over = (Self::MAX_OVER).min(threshold * f64::from(f32::MAX)) * SLACK;
        let over = within(
            "over",
            form.over,
            0.0,
            most_over,
            "from 0 to 1e37 and f32::MAX times the threshold",
        )?;
        let below = within(
            "below",
            form.below,
            0.0,
            over / threshold * SLACK,
            "from 0 to the level over the threshold",
        )?;
        Ok(Self {
            threshold,
            over,
            below,
        })
    }
}

#[cfg(test)]
mod tests;
