//! [`DelayFilter`]: a comb or a Schroeder all-pass on one delay line.

use core::num::NonZeroUsize;

use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{AllPassCoefficient, Bipolar, Feedback, ReadPosition, Real, Samples, Tail};

use crate::ring_out::echo_train;
use crate::{DelayLine, InterpolationMode};

/// Which way a comb sums its delayed signal in (Julius O. Smith, *Physical Audio Signal
/// Processing*, "Comb Filters").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CombForm {
    /// The feedforward comb `y[n] = x[n] + g x[n - D]`, `H(z) = 1 + g z^-D`: a response `D`
    /// frames long, with notches at the odd multiples of `fs / 2D` where the two terms cancel to
    /// `1 - g`, and peaks of `1 + g` at the multiples of `fs / D`.
    Feedforward,
    /// The feedback comb `H(z) = z^-D / (1 - g z^-D)`: the delayed signal recirculates through
    /// the gain, an echo every `D` frames falling by `g`, with peaks of `1 / (1 - g)` at the
    /// multiples of `fs / D` and `1 / (1 + g)` halfway between. Its output is the delayed read
    /// of the loop, so it has no direct term and its first echo is at `D`. It takes a loop filter
    /// ([damping](DelayFilter::retarget_damping)).
    Feedback,
}

impl CombForm {
    /// Returns the coefficient of a comb of this form that a driven `gain` is clamped to: a feedforward
    /// comb's is inside `-1..=1` (`1 + g z^-D` is a filter of either sign, and a negative gain
    /// moves the notches to where the peaks were) and a feedback comb's inside
    /// `0..=`[`Feedback::MAX_STABLE`] (the loop must decay).
    #[must_use]
    pub fn clamp(self, gain: Bipolar) -> Bipolar {
        match self {
            Self::Feedforward => gain,
            Self::Feedback => gain.clamp(
                Bipolar::NEUTRAL,
                Bipolar::clamped(Feedback::MAX_STABLE.get()),
            ),
        }
    }
}

/// Which output a Schroeder all-pass takes from its loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AllPassForm {
    /// Schroeder's all-pass `H(z) = (z^-D - g) / (1 - g z^-D)`: unit magnitude at every
    /// frequency, with the impulse response `-g` at frame 0 and `(1 - g^2) g^(k-1)` at `k D`, and
    /// a group delay of `D (1 + g) / (1 - g)` frames at DC.
    Lattice,
    /// The all-pass used in Freeverb (Jezar's public-domain reverb): the lattice's loop with the output `v[n - D] - x[n]`,
    /// `H(z) = ((1 + g) z^-D - 1) / (1 - g z^-D)`. It is not of unit magnitude: the response is
    /// `-1` at frame 0 and `g^(k-1)` at `k D`.
    Freeverb,
}

/// What a [`DelayFilter`] realizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Realization {
    Comb(CombForm),
    AllPass(AllPassForm),
}

/// A comb or a Schroeder all-pass of `D` frames on one [`DelayLine`]: the one loop
/// `v[n] = x[n] + g v[n - D]` that the forms of [`CombForm`] and [`AllPassForm`] read their
/// output from (Julius O. Smith, *Physical Audio Signal Processing*, "Comb Filters" and
/// "Allpass Filters").
///
/// A feedback comb filters what it recirculates: the loop reads its delayed output through a
/// [`OnePole`], `s[n] = (1 - d) y[n] + d s[n - 1]`, so each trip loses highs, as in Freeverb's
/// lowpass-feedback comb. Without a [damping](Self::retarget_damping) it passes everything and the
/// comb is the plain one.
///
/// A filter that recirculates (a feedback comb or an all-pass) carries a NaN or an infinity
/// round its loop until it is reset. [`process`](Self::process) resets after a slice that wrote
/// one; a caller of [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its
/// block. A feedforward comb is not recursive and passes the poisoned frames on until they leave
/// its `D` frames.
///
/// Only the constructors allocate; every other method is allocation-free.
///
/// # Examples
///
/// A feedback comb of 4 frames and gain 0.5 echoes an impulse at 4, 8 and 12 frames, each half
/// the last:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_delay_line::{CombForm, DelayFilter};
/// use tutti_units::Bipolar;
///
/// let mut comb = DelayFilter::<f32>::comb(
///     CombForm::Feedback,
///     NonZeroUsize::new(4).unwrap(),
///     Bipolar::new(0.5).unwrap(),
/// );
/// let mut y = [0.0f32; 13];
/// y[0] = 1.0;
/// comb.process(&mut y);
/// assert_eq!((y[4], y[8], y[12]), (1.0, 0.5, 0.25));
/// ```
#[derive(Clone, Debug)]
pub struct DelayFilter<F> {
    realization: Realization,
    line: DelayLine<F>,
    gain: F,
    damping: OnePole<F>,
    store: OnePoleState<F>,
}

impl<F: Real> DelayFilter<F> {
    /// Creates a silent comb of `form`, its delay `delay` frames and its coefficient `gain` clamped
    /// to the form's range ([`CombForm::clamp`]), with no damping. Allocates, so call it when
    /// setting up and not from a real-time audio callback.
    #[must_use]
    pub fn comb(form: CombForm, delay: NonZeroUsize, gain: Bipolar) -> Self {
        Self::new(Realization::Comb(form), delay, form.clamp(gain).get())
    }

    /// Creates a silent all-pass of `form`, its delay `delay` frames and its coefficient `gain`,
    /// which is inside `-1..1` so the loop decays. Allocates, so call it when setting up and not
    /// from a real-time audio callback.
    #[must_use]
    pub fn allpass(form: AllPassForm, delay: NonZeroUsize, gain: AllPassCoefficient) -> Self {
        Self::new(Realization::AllPass(form), delay, gain.get())
    }

    fn new(realization: Realization, delay: NonZeroUsize, gain: f64) -> Self {
        Self {
            realization,
            // The loop reads before it pushes, so a delay of `D` frames is `D - 1` back.
            line: DelayLine::new(Samples::new(delay.get() - 1)),
            gain: F::from_design(gain),
            damping: OnePole::INSTANT,
            store: OnePoleState::ZERO,
        }
    }

    /// Returns the loop length in frames, as passed to the constructor. A length over
    /// [`MAX_CAPACITY`](crate::MAX_CAPACITY)` + 1` is shortened to that.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        NonZeroUsize::MIN.saturating_add(self.line.capacity().get())
    }

    /// Takes the coefficient `gain` of a comb, clamped to the range of its form
    /// ([`CombForm::clamp`]). The line and its contents are kept. An all-pass takes
    /// [`retarget_allpass`](Self::retarget_allpass) instead, so a call on one changes nothing.
    pub fn retarget_comb(&mut self, gain: Bipolar) {
        if let Realization::Comb(form) = self.realization {
            self.gain = F::from_design(form.clamp(gain).get());
        }
    }

    /// Takes the coefficient `gain` of an all-pass. The line and its contents are kept. A comb
    /// takes [`retarget_comb`](Self::retarget_comb) instead, so a call on one changes nothing.
    pub fn retarget_allpass(&mut self, gain: AllPassCoefficient) {
        if let Realization::AllPass(_) = self.realization {
            self.gain = F::from_design(gain.get());
        }
    }

    /// Takes the one-pole `damping` of the loop of a feedback comb ([`OnePole::INSTANT`] is
    /// none). The other realizations have no loop filter, so it changes nothing for them.
    pub fn retarget_damping(&mut self, damping: OnePole<F>) {
        self.damping = damping;
    }

    /// Silences the filter: the line, and the loop filter's state. The coefficient and the
    /// damping are kept.
    pub fn reset(&mut self) {
        self.line.reset();
        self.store = OnePoleState::ZERO;
    }

    /// Whether the loop holds only finite frames; a feedforward comb has no loop, so it always
    /// does. Asked at the end of a block, a `false` is answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        matches!(self.realization, Realization::Comb(CombForm::Feedforward))
            || self.line.is_finite()
    }

    /// One frame in, one out, at the filter's coefficient.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        self.tick_with(self.gain, x)
    }

    /// One frame in, one out, at `gain` in place of the filter's own coefficient: for a caller
    /// that moves the coefficient every frame.
    #[inline]
    pub(crate) fn tick_with(&mut self, gain: F, x: F) -> F {
        // The frame `D` steps before the one pushed now is `D - 1` back from the last push, the
        // line's capacity.
        let old = self.line.read_whole(self.line.capacity());
        self.step(gain, x, old)
    }

    /// One frame in, one out with the loop read at `delay` frames in place of
    /// [`delay`](Self::delay): a delay that moves, as the modulated all-pass of Dattorro's plate
    /// ("Effect Design, Part 1", 1997) or a flanger's comb. `delay` is the loop's period in frames
    /// and a fraction is filled as `mode` says, so a line built for `D + E` frames takes a delay
    /// of `D` frames moved by up to `E` either way. A `delay` past the one the filter was built with is that delay,
    /// the longest the line holds, and one under a frame reads the frame pushed last. With the whole delay the line was built
    /// with it is [`tick`](Self::tick), bit for bit.
    ///
    /// # Examples
    ///
    /// A lattice built for 9 frames and run at 4 is a lattice of 4:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassForm, DelayFilter, InterpolationMode};
    /// use tutti_units::{AllPassCoefficient, ReadPosition, Samples};
    ///
    /// let g = AllPassCoefficient::clamped(0.5);
    /// let mut roomy = DelayFilter::<f64>::allpass(AllPassForm::Lattice, NonZeroUsize::new(9).unwrap(), g);
    /// let mut exact = DelayFilter::<f64>::allpass(AllPassForm::Lattice, NonZeroUsize::new(4).unwrap(), g);
    /// let four = ReadPosition::from_samples(Samples::new(4));
    /// for n in 0..20 {
    ///     let x = if n == 0 { 1.0 } else { 0.0 };
    ///     assert_eq!(roomy.tick_at(x, four, InterpolationMode::Nearest), exact.tick(x));
    /// }
    /// ```
    #[inline]
    pub fn tick_at(&mut self, x: F, delay: ReadPosition, mode: InterpolationMode) -> F {
        // The loop's output `D` frames back is `D - 1` back from the last push, as in `tick`.
        let old = self.line.read(delay.saturating_sub(Samples::new(1)), mode);
        self.step(self.gain, x, old)
    }

    /// The frame of the recurrence, given the loop's `old` output `D` frames back.
    #[inline]
    fn step(&mut self, gain: F, x: F, old: F) -> F {
        match self.realization {
            Realization::Comb(CombForm::Feedforward) => {
                self.line.push(x);
                x + gain * old
            }
            Realization::Comb(CombForm::Feedback) => {
                let loop_out = self.damping.step(&mut self.store, old);
                self.line.push(x + gain * loop_out);
                old
            }
            Realization::AllPass(form) => {
                let v = x + gain * old;
                self.line.push(v);
                match form {
                    AllPassForm::Lattice => old - gain * v,
                    AllPassForm::Freeverb => old - x,
                }
            }
        }
    }

    /// A read tap inside the line: the loop signal `v` (`v[n] = x[n] + g v[n - D]`, which every
    /// form reads its output from) `delay` frames back from the last [`tick`](Self::tick),
    /// filling a fraction of a frame as `mode` says. The tank of a reverb reads its output taps
    /// from inside its lattices this way (Dattorro's table 2). A `delay` past the line's
    /// [capacity](DelayLine::capacity), one frame under [`delay`](Self::delay), reads the
    /// capacity.
    ///
    /// # Examples
    ///
    /// A lattice of 4 frames passes an impulse as `-g` at once and holds `v = 1` in its line, which
    /// the tap sees at the frame the impulse was pushed and 3 frames later at the end of the line:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassForm, DelayFilter, InterpolationMode};
    /// use tutti_units::{AllPassCoefficient, ReadPosition, Samples};
    ///
    /// let mut lattice = DelayFilter::<f64>::allpass(
    ///     AllPassForm::Lattice,
    ///     NonZeroUsize::new(4).unwrap(),
    ///     AllPassCoefficient::clamped(0.5),
    /// );
    /// let at = |frames| ReadPosition::from_samples(Samples::new(frames));
    /// assert_eq!(lattice.tick(1.0), -0.5);
    /// assert_eq!(lattice.read(at(0), InterpolationMode::Nearest), 1.0);
    /// for _ in 0..3 {
    ///     lattice.tick(0.0);
    /// }
    /// assert_eq!(lattice.read(at(3), InterpolationMode::Nearest), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.line.read(delay, mode)
    }

    /// Runs `block` through the filter in place, and resets the filter if a NaN or an infinity
    /// reached its loop: the block that wrote it is passed on, and the next one starts from
    /// silence.
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Returns how long the filter rings after its input stops, until it is
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) down. The result may be longer than the true
    /// ring-out but never shorter.
    ///
    /// A feedforward comb rings for its delay. A loop rings for its first echo and the trips to the
    /// floor at the coefficient it is aimed at, each as long as the loop (the delay plus, for a
    /// feedback comb, the group delay of its damping at DC, `ceil(p / (1 - p))` frames for a pole
    /// `p`) and the two frames a read spreads an echo over. The damping lowers the level of every
    /// trip but smears it in time, so it lengthens the ring-out where its pole is close to one.
    #[must_use]
    pub fn tail(&self) -> Tail {
        match self.realization {
            Realization::Comb(CombForm::Feedforward) => {
                Tail::Finite(Samples::new(self.delay().get()))
            }
            _ => Tail::Finite(echo_train(self.loop_frames(), self.gain.into())),
        }
    }

    /// The frames of one trip round the loop: the delay and, for a feedback comb, the group delay
    /// of the damping at DC.
    pub(crate) fn loop_frames(&self) -> usize {
        let damping = match self.realization {
            Realization::Comb(CombForm::Feedback) => damping_delay(self.damping.decay().into()),
            _ => 0,
        };
        self.delay().get().saturating_add(damping)
    }
}

/// The frames the one-pole of pole `p` delays DC by, rounded up: `ceil(p / (1 - p))`, saturating at
/// the longest count for a pole at or past one.
fn damping_delay(p: f64) -> usize {
    // `as` saturates, and a NaN is no delay.
    <f64 as Real>::ceil(p / (1.0 - p)) as usize
}

#[cfg(test)]
mod tests;
