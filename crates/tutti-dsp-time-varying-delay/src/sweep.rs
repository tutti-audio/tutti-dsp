use tutti_units::{Cents, Feedback, Hz, Seconds};

/// Why a [`Sweep::vibrato`] cannot be made.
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

/// What an LFO does to a delay: the delay it sweeps around, how far either side, how fast, and how
/// much of the delayed signal recirculates.
///
/// Flanging, chorus and vibrato are one structure, a delay line read at `delay(t) = centre + depth *
/// sin(2 pi rate t)`, told apart by the numbers:
///
/// - **Flanging** is the delayed signal added to the direct one at a short delay (a few
///   milliseconds), so the sum is a comb whose notches sit at odd multiples of `1 / (2 delay)` and
///   move with the sweep; feedback sharpens them. See [`FLANGER`](Self::FLANGER).
/// - **Chorus** is the same at a longer delay (10 to 30 ms), where the copy is heard as a second voice
///   and the sweep detunes it. See [`CHORUS`](Self::CHORUS).
/// - **Vibrato** is the delayed signal alone, with no feedback: a delay that moves is a pitch
///   change (the Doppler effect), and the pitch ratio is `1 - d(delay)/dt`. See
///   [`vibrato`](Self::vibrato).
///
/// So a chorus, a flanger and a vibrato are three values of one type and not three types; a
/// vibrato whose swing is moved frame by frame is a [`Vibrato`](crate::Vibrato), which keeps the
/// swing that a sweep has only turned into a depth. The
/// output of a [`ModulatedDelay`](crate::ModulatedDelay) is the delayed signal alone: the sum with
/// the direct signal that flanging and chorus are, is the caller's mix.
///
/// # Examples
///
/// A flanger's notches at a frozen delay of 1 ms, which is 48 frames at 48 kHz, sit at 500 Hz, 1.5 kHz,
/// and so on (`(2k + 1) / (2 * 1 ms)`):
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
/// // Nothing drives the controls.
/// let zeros = [0.0f64; 128];
/// let none = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = ModulatedDelaySignals { centre: none, depth: none, rate: none, feedback: none };
/// flanger.process(signals, &mut block).unwrap();
/// // The wet signal is the impulse 48 frames late, so the sum with the direct signal is `1 + z^-48`.
/// assert!((wet[48] - 1.0).abs() < 1e-12);
/// // Its gain is `|1 + e^(-j w 48)|`: nothing at 500 Hz and 1.5 kHz, 2 at 1 kHz.
/// let gain = |f: f64| {
///     let w = core::f64::consts::TAU * f / rate.get();
///     (1.0 + (w * 48.0).cos()).hypot((w * 48.0).sin())
/// };
/// assert!(gain(500.0) < 1e-9 && gain(1_500.0) < 1e-9);
/// assert!((gain(1_000.0) - 2.0).abs() < 1e-9);
/// ```
///
/// With the `serde` feature a sweep saves as its four fields, each checked by its own type on read.
/// A sweep has no other invariant: a value the effect cannot take is clamped or ignored when it is
/// applied.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sweep {
    /// The delay the LFO sweeps around. Clamped into the line the effect is built with; a value that
    /// is not finite is not taken, and the delay keeps its last.
    pub centre: Seconds,
    /// How far the delay moves either side of the centre: not a fraction of it, a time. A delay that
    /// would fall below none reads none, and one past the line reads the line's length. A depth
    /// under zero reads zero, and one that is not finite is not taken.
    pub depth: Seconds,
    /// How fast the delay sweeps. A negative rate runs the LFO backwards and a rate that is not
    /// finite is not taken ([`Lfo::retarget`](tutti_dsp_oscillator::Lfo::retarget) holds the step under
    /// half a cycle a frame).
    pub rate: Hz,
    /// How much of the delayed signal recirculates into the line, `0..=0.99`. Zero is a feedforward
    /// comb (a flanger with no regeneration, a chorus, a vibrato).
    ///
    /// The range has no negative side, so a flanger of negative feedback (where the comb's notches and
    /// peaks swap places) is not expressible.
    pub feedback: Feedback,
}

impl Sweep {
    /// A sweep that does nothing: zero delay, zero depth and no feedback. The rate is 1 Hz so that
    /// setting a depth makes it audible.
    pub const DEFAULT: Self = Self {
        centre: Seconds::ZERO,
        depth: Seconds::ZERO,
        rate: Hz::new(1.0),
        feedback: Feedback::NEUTRAL,
    };

    /// A chorus to start from: a 10 ms delay swept 5 ms either side at 1 Hz, with 0.3 feedback. Spread the channels a quarter cycle apart for width.
    pub const CHORUS: Self = Self {
        centre: Seconds::new(0.01),
        depth: Seconds::new(0.005),
        rate: Hz::new(1.0),
        feedback: Feedback::new(0.3).unwrap(),
    };

    /// A flanger to start from: a 1 ms delay swept 0.9 ms either side at 0.5 Hz, with 0.7
    /// recirculating, which sharpens the comb's notches into a resonant sweep. Spread the channels
    /// a half cycle apart for width.
    pub const FLANGER: Self = Self {
        centre: Seconds::new(0.001),
        depth: Seconds::new(0.0009),
        rate: Hz::new(0.5),
        feedback: Feedback::new(0.7).unwrap(),
    };

    /// A vibrato of the pitch swing `swing` at `rate`, around the delay `centre`, with no feedback:
    /// the swing is the peak rise of the pitch, `2^(swing / 1200)` times its own.
    ///
    /// A delay `d(t) = centre + D sin(2 pi r t)` reads the input at the rate `1 - d'(t) = 1 - 2 pi r
    /// D cos(2 pi r t)` (Smith, *Physical Audio Signal Processing*, "Doppler Effect"), so the pitch
    /// swings between the ratios `1 +- 2 pi r D`. The peak rise is `2^(swing / 1200) = 1 + 2 pi r D`,
    /// which gives `D = (2^(swing / 1200) - 1) / (2 pi r)` seconds; the pitch falls by slightly
    /// more, `1200 log2(2 - 2^(swing / 1200))` cents.
    ///
    /// The depth is at most `centre` for the delay to stay above none: the sweep is clamped to the
    /// line when it is read, and a depth past the centre flattens the bottom of the delay, which is a
    /// distorted pitch at its peak.
    ///
    /// A swing of zero or a rate of zero is a vibrato that does not bend the pitch: its depth is
    /// zero and the sweep is a plain delay at `centre`. A swing so large, or a rate so small, that
    /// the depth is past the float's range has the largest depth, which the line clamps.
    ///
    /// # Errors
    ///
    /// [`VibratoError::Rate`] for a `rate` that is not finite or is below zero, and
    /// [`VibratoError::Swing`] for a `swing` that is not finite or is below zero.
    /// [`vibrato_clamped`](Self::vibrato_clamped) takes those values instead of refusing them.
    ///
    /// # Examples
    ///
    /// The depth is `(2^(swing / 1200) - 1) / (2 pi rate)` seconds, and none for a zero swing or
    /// rate:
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

    /// As [`vibrato`](Self::vibrato) for every `swing` and `rate`, so none is refused: a swing
    /// that is NaN or below zero reads as zero, a rate that is NaN or below zero reads as zero
    /// (a plain delay), an infinite swing as the largest depth and an infinite rate as
    /// `f64::MAX` hertz (a depth of nothing). A pair that [`vibrato`](Self::vibrato) accepts
    /// gives the same sweep.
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
