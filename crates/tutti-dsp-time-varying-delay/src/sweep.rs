use tutti_units::{Cents, Feedback, Hz, Seconds};

/// Why [`Sweep::vibrato`] refused its values.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum VibratoError {
    /// The rate is not finite, or is below zero.
    #[error("the vibrato rate {0:?} is not finite and at least zero")]
    Rate(Hz),
    /// The pitch swing is not finite, or is below zero.
    #[error("the vibrato swing {0:?} is not finite and at least zero")]
    Swing(Cents),
}

/// How a delay swings: its centre, depth, rate and feedback.
///
/// The delay at time `t` is `centre + depth * sin(2 pi rate t)`. Chorus, flanger and vibrato are
/// this with different numbers:
///
/// | Effect | Delay | What you hear |
/// |---|---|---|
/// | [`FLANGER`](Self::FLANGER) | a few ms, mixed with the dry sound | a sweeping comb, sharper with feedback |
/// | [`CHORUS`](Self::CHORUS) | 10 to 30 ms, mixed with the dry sound | a second, slightly detuned voice |
/// | [`vibrato`](Self::vibrato) | wet only, no feedback | the pitch wavering |
///
/// # Examples
///
/// A flanger kept still at 1 ms (48 frames at 48 kHz) cancels 500 Hz when mixed with the original:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_time_varying_delay::{
///     ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
/// };
/// use tutti_units::{Feedback, SampleRate, Samples, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let still = Sweep { depth: Seconds::ZERO, feedback: Feedback::NEUTRAL, ..Sweep::FLANGER };
/// let layout = ModulatedDelayLayout::new(
///     ChannelCount::MONO,
///     rate,
///     DelayTime::new(Seconds::new(0.01)).unwrap(),
///     Samples::new(240),
/// );
/// let mut flanger = ModulatedDelay::<f64>::new(&layout, &still);
/// let mut input = [0.0f64; 128];
/// input[0] = 1.0;
/// let mut wet = [0.0f64; 128];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut wet, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// let zeros = [0.0f64; 128];
/// let none = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = ModulatedDelaySignals { centre: none, depth: none, rate: none, feedback: none };
/// flanger.process(signals, &mut block).unwrap();
/// // The click comes back 48 frames late.
/// assert!((wet[48] - 1.0).abs() < 1e-12);
/// // Dry plus wet is `1 + z^-48`: nothing at 500 Hz and 1.5 kHz, twice the level at 1 kHz.
/// let gain = |f: f64| {
///     let w = core::f64::consts::TAU * f / rate.get();
///     (1.0 + (w * 48.0).cos()).hypot((w * 48.0).sin())
/// };
/// assert!(gain(500.0) < 1e-9 && gain(1_500.0) < 1e-9);
/// assert!((gain(1_000.0) - 2.0).abs() < 1e-9);
/// ```
///
/// With the `serde` feature a sweep saves as its four fields. A value the effect cannot use is
/// clamped or ignored when the sweep is applied.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sweep {
    /// The delay the swing moves around.
    ///
    /// It is clamped to the line. A value that is not finite is ignored.
    pub centre: Seconds,
    /// How far the delay moves either side of the centre, as a time.
    ///
    /// A delay that would fall below zero reads zero, one past the line reads the line's end. A
    /// negative depth is zero, and a value that is not finite is ignored.
    pub depth: Seconds,
    /// How many times a second the delay swings.
    ///
    /// A negative rate runs the LFO backwards, and a rate that is not finite is ignored.
    pub rate: Hz,
    /// How much of the delayed sound goes back into the line, from 0 to 0.99.
    ///
    /// It cannot be negative, so the "inverted" flanger is not expressible.
    pub feedback: Feedback,
}

impl Sweep {
    /// Does nothing: no delay, depth or feedback. The rate is 1 Hz, so a depth is heard once set.
    pub const DEFAULT: Self = Self {
        centre: Seconds::ZERO,
        depth: Seconds::ZERO,
        rate: Hz::new(1.0),
        feedback: Feedback::NEUTRAL,
    };

    /// A chorus to start from: 10 ms, 5 ms either side, once a second, feedback 0.3.
    ///
    /// Spread the channels a quarter cycle apart for width.
    pub const CHORUS: Self = Self {
        centre: Seconds::new(0.01),
        depth: Seconds::new(0.005),
        rate: Hz::new(1.0),
        feedback: Feedback::new(0.3).unwrap(),
    };

    /// A flanger to start from: 1 ms, 0.9 ms either side, every 2 s, feedback 0.7.
    ///
    /// The feedback sharpens the sweep. Spread the channels half a cycle apart for width.
    pub const FLANGER: Self = Self {
        centre: Seconds::new(0.001),
        depth: Seconds::new(0.0009),
        rate: Hz::new(0.5),
        feedback: Feedback::new(0.7).unwrap(),
    };

    // A delay `d(t) = centre + D sin(2 pi r t)` reads the input at the rate `1 - d'(t) = 1 - 2 pi r
    // D cos(2 pi r t)` (Smith, *Physical Audio Signal Processing*, "Doppler Effect"), so the pitch
    // swings between the ratios `1 +- 2 pi r D`. The peak rise is `2^(swing / 1200) = 1 + 2 pi r D`,
    // which gives `D = (2^(swing / 1200) - 1) / (2 pi r)` seconds; the pitch falls by slightly
    // more, `1200 log2(2 - 2^(swing / 1200))` cents.
    //
    // The depth is at most `centre` for the delay to stay above none: the sweep is clamped to the
    // line when it is read, and a depth past the centre flattens the bottom of the delay, which is a
    // distorted pitch at its peak.
    //
    // A swing of zero or a rate of zero is a vibrato that does not bend the pitch: its depth is
    // zero and the sweep is a plain delay at `centre`. A swing so large, or a rate so small, that
    // the depth is past the float's range has the largest depth, which the line clamps.
    /// Creates a vibrato around the delay `centre`, whose pitch rises by `swing` at its peak.
    ///
    /// `rate` is how many times a second. It has no feedback, and you hear the delayed sound alone.
    ///
    /// The pitch rises to `2^(swing / 1200)` times and falls by a little more. A swing or rate of
    /// zero gives a plain delay.
    ///
    /// The depth should not exceed `centre`, or the bottom of the swing is flattened, which
    /// distorts.
    ///
    /// # Errors
    ///
    /// - [`VibratoError::Rate`] for a `rate` that is not finite or is below zero.
    /// - [`VibratoError::Swing`] for a `swing` that is not finite or is below zero.
    ///
    /// # Examples
    ///
    /// The depth is `(2^(swing / 1200) - 1) / (2 pi rate)` seconds:
    ///
    /// ```
    /// use tutti_dsp_time_varying_delay::{Sweep, VibratoError};
    /// use tutti_units::{Cents, Hz, Seconds};
    ///
    /// let sweep = Sweep::vibrato(Seconds::new(0.002), Cents::new(50.0), Hz::new(5.0)).unwrap();
    /// let depth = (2f64.powf(50.0 / 1200.0) - 1.0) / (core::f64::consts::TAU * 5.0);
    /// assert!((sweep.depth.get() - depth).abs() < 1e-15);
    /// let still = Sweep::vibrato(Seconds::new(0.002), Cents::new(50.0), Hz::ZERO).unwrap();
    /// assert_eq!(still.depth, Seconds::ZERO);
    /// assert_eq!(
    ///     Sweep::vibrato(Seconds::new(0.002), Cents::new(50.0), Hz::new(-1.0)),
    ///     Err(VibratoError::Rate(Hz::new(-1.0)))
    /// );
    /// ```
    pub fn vibrato(centre: Seconds, swing: Cents, rate: Hz) -> Result<Self, VibratoError> {
        let (r, s) = (rate.get(), swing.get());
        if !(r.is_finite() && r >= 0.0) {
            return Err(VibratoError::Rate(rate));
        }
        if !(s.is_finite() && s >= 0.0) {
            return Err(VibratoError::Swing(swing));
        }
        Ok(Self::pitch_swing(centre, swing, rate))
    }

    /// Creates a vibrato like [`vibrato`](Self::vibrato), taking any swing and rate.
    ///
    /// A negative or NaN value reads as zero. An infinite swing is the largest depth, and an
    /// infinite rate is `f64::MAX` hertz, a depth of nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_time_varying_delay::Sweep;
    /// use tutti_units::{Cents, Hz, Seconds};
    ///
    /// let centre = Seconds::new(0.002);
    /// let swing = Cents::new(50.0);
    /// let sweep = Sweep::vibrato_clamped(centre, swing, Hz::new(5.0));
    /// assert_eq!(Ok(sweep), Sweep::vibrato(centre, swing, Hz::new(5.0)));
    /// assert_eq!(Sweep::vibrato_clamped(centre, swing, Hz::new(f64::NAN)).depth, Seconds::ZERO);
    /// assert_eq!(Sweep::vibrato_clamped(centre, Cents::new(-3.0), Hz::new(5.0)).depth, Seconds::ZERO);
    /// ```
    #[must_use]
    pub fn vibrato_clamped(centre: Seconds, swing: Cents, rate: Hz) -> Self {
        let (swing, rate) = Self::vibrato_domain(swing, rate);
        Self::pitch_swing(centre, swing, rate)
    }

    /// The `swing` and the `rate` that [`vibrato_clamped`](Self::vibrato_clamped) makes its sweep
    /// of.
    pub(crate) fn vibrato_domain(swing: Cents, rate: Hz) -> (Cents, Hz) {
        let (r, s) = (rate.get(), swing.get());
        let rate = Hz::new(if r > 0.0 { r.min(f64::MAX) } else { 0.0 });
        let swing = Cents::new(if s > 0.0 { s } else { 0.0 });
        (swing, rate)
    }

    /// The vibrato of a `swing` at least zero and a `rate` at least zero, neither a NaN.
    fn pitch_swing(centre: Seconds, swing: Cents, rate: Hz) -> Self {
        let r = rate.get();
        let rise = swing.to_pitch_ratio() - 1.0;
        let depth = if r > 0.0 {
            // A rise or a rate that takes the quotient past the float's range reads as its end.
            (rise / (core::f64::consts::TAU * r)).min(f64::MAX)
        } else {
            0.0
        };
        Self {
            centre,
            depth: Seconds::new(depth),
            rate,
            feedback: Feedback::NEUTRAL,
        }
    }
}

impl Default for Sweep {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests;
