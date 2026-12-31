use core::num::NonZeroUsize;
use tutti_dsp_processor::StatefulProcessor;

use tutti_units::{AllPassCoefficient, Db, Latency, ReadPosition, Real, Samples, Tail};

use crate::InterpolationMode;
use crate::loop_line::LoopLine;
use crate::ring_out::{echo_train_scaled, echo_train_to_input};

/// A loop of this delay is one [`AllPassFilter::process`] computes a trip of at once: its frames
/// read only the trip before. The spring's cascades are loops of it.
const SIDE_BY_SIDE: usize = 4;

/// Which of two all-pass filters an [`AllPassFilter`] computes.
///
/// Both share the same feedback loop. Use [`Lattice`](Self::Lattice) unless you are reproducing
/// Freeverb.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AllPassForm {
    /// Schroeder's all-pass, the textbook one.
    ///
    /// It passes every frequency at the same level. One click comes out as `-g` at frame 0 and
    /// `(1 - g^2) g^(k-1)` at frame `k D`.
    ///
    /// Its transfer function is `H(z) = (z^-D - g) / (1 - g z^-D)`. Its *group delay* (how late a
    /// frequency comes out) at 0 Hz is `D (1 + g) / (1 - g)` frames.
    Lattice,
    /// The variant used in Freeverb (Jezar's public-domain reverb).
    ///
    /// It is not truly all-pass: levels vary a little with frequency. One click comes out as -1 at
    /// frame 0 and `g^(k-1)` at frame `k D`.
    ///
    /// Its output is the delayed signal minus the input, with the transfer function
    /// `H(z) = ((1 + g) z^-D - 1) / (1 - g z^-D)`.
    Freeverb,
}

/// A Schroeder all-pass filter: it smears a sound in time and keeps every frequency's level.
///
/// An *all-pass* delays some frequencies more than others. A click comes out as a train of smaller
/// clicks `D` frames apart, and reverbs chain several to thicken their echoes.
///
/// The delay `D` is fixed. The coefficient `g`, between -1 and 1, sets how long the train goes on.
/// For audible echoes use a [`CombFilter`](crate::CombFilter). For a delay of a fraction of a
/// frame, see also [`ThiranAllPass`](crate::ThiranAllPass).
///
/// # Examples
///
/// A lattice of 4 frames and coefficient 0.5 turns a click into -0.5 at once and 0.75 four frames
/// later:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
/// use tutti_units::AllPassCoefficient;
///
/// let delay = NonZeroUsize::new(4).unwrap();
/// let g = AllPassCoefficient::new(0.5).unwrap();
/// let mut ap = AllPassFilter::<f32>::new(AllPassForm::Lattice, delay, g);
/// let mut y = [0.0f32; 5];
/// y[0] = 1.0;
/// ap.process(&mut y);
/// assert_eq!((y[0], y[4]), (-0.5, 0.75));
/// ```
///
/// # Changing the coefficient while playing
///
/// The [`Lattice`](AllPassForm::Lattice) form stays safe when `g` moves. The energy of its output
/// and line never exceeds what went in, to within rounding.
///
/// # Bad input
///
/// A NaN or an infinity circulates until the filter is reset. [`process`](Self::process) does that
/// after a block that received one. After [`tick`](Self::tick), check
/// [`is_finite`](Self::is_finite) at the end of each block.
///
/// # Algorithm
///
/// The loop is `v[n] = x[n] + g v[n - D]`. The lattice runs it in *normalized* form: the line holds
/// `s = c v`, with `c = sqrt(1 - g^2)`.
///
/// Each frame rotates the input `x` and the line's output `d`: `y = c d - g x` and
/// `s[n] = c x + g d`.
///
/// The matrix `[[-g, c], [c, g]]` is orthogonal, so `y^2 + s^2 = x^2 + d^2` whatever `g` does. A
/// form that keeps `v` itself in the line gains energy when `g` moves.
///
/// See Julius O. Smith, *Physical Audio Signal Processing*, "Allpass Filters".
///
/// # Real-time use
///
/// Only [`new`](Self::new) and cloning allocate.
#[derive(Clone, Debug)]
pub struct AllPassFilter<F> {
    form: AllPassForm,
    core: LoopLine<F>,
    /// `c = sqrt(1 - g^2)` and `1 / c` of the lattice, whose coefficient `g` is the loop's.
    complement: F,
    inverse: F,
}

/// `sqrt(1 - g^2)`, formed so that it keeps its precision near `|g| = 1`.
fn complement_of(g: f64) -> f64 {
    <f64 as Real>::sqrt((1.0 - g) * (1.0 + g))
}

impl<F: Real> AllPassFilter<F> {
    /// Creates a silent all-pass with a delay of `delay` frames and coefficient `gain`.
    ///
    /// It allocates, so call it while setting up and not from a real-time audio callback.
    ///
    /// See [`AllPassFilter`](Self#examples) for an example.
    #[must_use]
    pub fn new(form: AllPassForm, delay: NonZeroUsize, gain: AllPassCoefficient) -> Self {
        let complement = complement_of(gain.get());
        Self {
            form,
            core: LoopLine::new(delay, gain.get()),
            complement: F::from_design(complement),
            inverse: F::from_design(1.0 / complement),
        }
    }

    /// Returns the delay in frames.
    ///
    /// A request over [`MAX_CAPACITY`](crate::MAX_CAPACITY)` + 1` frames is shortened to that.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        self.core.delay()
    }

    /// Changes the coefficient at once. The stored signal is kept.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
    /// use tutti_units::AllPassCoefficient;
    ///
    /// let [half, quarter] = [0.5, 0.25].map(AllPassCoefficient::clamped);
    /// let mut ap = AllPassFilter::<f32>::new(AllPassForm::Freeverb, NonZeroUsize::MIN, half);
    /// ap.retarget(quarter);
    /// assert_eq!([ap.tick(1.0), ap.tick(0.0), ap.tick(0.0)], [-1.0, 1.0, 0.25]);
    /// ```
    pub fn retarget(&mut self, gain: AllPassCoefficient) {
        let ringing = !self.is_at_rest();
        self.core.retarget(gain.get(), ringing);
        let complement = complement_of(gain.get());
        self.complement = F::from_design(complement);
        self.inverse = F::from_design(1.0 / complement);
    }

    /// Silences the filter. The coefficient is kept.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// Returns `false` if a NaN or an infinity is stuck in the loop.
    ///
    /// Check it at the end of a block, and [`reset`](Self::reset) if it is `false`.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.core.is_finite()
    }

    /// Returns `true` if the line holds only zeros.
    ///
    /// Silent input then gives exactly silent output. A fading loop does get there: very quiet
    /// values are stored as 0 (see [`negligible`](tutti_dsp_section::negligible)).
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.core.is_at_rest()
    }

    /// Processes one frame and returns the output.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
    /// use tutti_units::AllPassCoefficient;
    ///
    /// let g = AllPassCoefficient::clamped(0.5);
    /// let mut ap = AllPassFilter::<f64>::new(AllPassForm::Freeverb, NonZeroUsize::MIN, g);
    /// assert_eq!([ap.tick(1.0), ap.tick(0.0), ap.tick(0.0)], [-1.0, 1.0, 0.5]);
    /// ```
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        let old = self.core.output();
        self.step(x, old)
    }

    /// Processes one frame with the loop `delay` frames long, in place of [`delay`](Self::delay).
    ///
    /// Use it for a delay that moves, as in the modulated all-pass of Dattorro's plate reverb
    /// ("Effect Design, Part 1", 1997). A fraction of a frame is read by linear interpolation.
    ///
    /// To sweep around `D` frames by up to `E`, build the filter with `D + E`. A longer `delay` is
    /// treated as the built length, and one under a frame reads the value pushed last.
    ///
    /// # Stability
    ///
    /// With a fixed coefficient, a swept delay cannot make the loop grow, because a linear read
    /// lies between two stored values. For an input of peak 1:
    ///
    /// - the loop signal `v` stays within `1 / (1 - |g|)`;
    /// - the lattice's output stays within `1 + 2 |g|`;
    /// - the Freeverb form's output stays within `1 + 1 / (1 - |g|)`.
    ///
    /// After the input stops, each `D` frames peak at most `|g|` times the one before, so
    /// [`tail`](Self::tail) still holds. Cubic and Lagrange reads give no such bound: for one,
    /// build the loop on a [`FeedbackLine`](crate::FeedbackLine).
    ///
    /// # Examples
    ///
    /// A lattice built for 9 frames and run at 4 behaves as a lattice of 4:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
    /// use tutti_units::{AllPassCoefficient, ReadPosition, Samples};
    ///
    /// let g = AllPassCoefficient::clamped(0.5);
    /// let [nine, four] = [9, 4].map(|d| NonZeroUsize::new(d).unwrap());
    /// let mut roomy = AllPassFilter::<f64>::new(AllPassForm::Lattice, nine, g);
    /// let mut exact = AllPassFilter::<f64>::new(AllPassForm::Lattice, four, g);
    /// let delay = ReadPosition::from_samples(Samples::new(4));
    /// for n in 0..20 {
    ///     let x = if n == 0 { 1.0 } else { 0.0 };
    ///     assert_eq!(roomy.tick_at(x, delay), exact.tick(x));
    /// }
    /// ```
    #[inline]
    pub fn tick_at(&mut self, x: F, delay: ReadPosition) -> F {
        let old = self.core.output_at(delay);
        self.step(x, old)
    }

    /// The frame of the recurrence, given the loop's `old` output `D` frames back.
    #[inline]
    fn step(&mut self, x: F, old: F) -> F {
        let (stored, out) = self.recurrence(x, old);
        self.core.push(stored);
        out
    }

    /// What a frame stores in the loop and what it puts out.
    #[inline]
    fn recurrence(&self, x: F, old: F) -> (F, F) {
        let gain = self.core.gain;
        match self.form {
            // The rotation of the input and the line's output by `g`, `c`.
            AllPassForm::Lattice => {
                let c = self.complement;
                (c * x + gain * old, c * old - gain * x)
            }
            AllPassForm::Freeverb => (x + gain * old, old - x),
        }
    }

    /// Returns the loop signal from inside the delay line, `delay` frames back from the last
    /// [`tick`](Self::tick).
    ///
    /// Reverbs take output *taps* from inside their all-passes like this (Dattorro's table 2). A
    /// fraction of a frame is filled as `mode` says.
    ///
    /// The loop signal is `v[n] = x[n] + g v[n - D]`. The capacity is [`delay`](Self::delay) minus
    /// 1, and a longer `delay` reads the capacity. The lattice's result is exact, to rounding, only
    /// while the coefficient stays put.
    ///
    /// # Examples
    ///
    /// A lattice of 4 frames passes a click on as `-g` at once and keeps `v = 1` in its line:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, InterpolationMode};
    /// use tutti_units::{AllPassCoefficient, ReadPosition, Samples};
    ///
    /// let mut lattice = AllPassFilter::<f64>::new(
    ///     AllPassForm::Lattice,
    ///     NonZeroUsize::new(4).unwrap(),
    ///     AllPassCoefficient::clamped(0.5),
    /// );
    /// let frames_back = |frames| ReadPosition::from_samples(Samples::new(frames));
    /// assert_eq!(lattice.tick(1.0), -0.5);
    /// assert_eq!(lattice.read(frames_back(0), InterpolationMode::Nearest), 1.0);
    /// for _ in 0..3 {
    ///     lattice.tick(0.0);
    /// }
    /// assert_eq!(lattice.read(frames_back(3), InterpolationMode::Nearest), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        let stored = self.core.read(delay, mode);
        match self.form {
            AllPassForm::Lattice => self.inverse * stored,
            AllPassForm::Freeverb => stored,
        }
    }

    /// Processes a block in place.
    ///
    /// If a NaN or an infinity got into the loop, the filter is reset afterwards. This block is
    /// passed on as it came out, and the next starts from silence.
    ///
    /// See the [type's example](AllPassFilter#examples).
    pub fn process(&mut self, block: &mut [F]) {
        if self.is_at_rest() {
            self.core.forget_gains();
        }
        if self.core.is_marked() {
            self.run::<true>(block);
        } else {
            self.run::<false>(block);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// The frames of a block. `MARKED` is what [`LoopLine::is_marked`] gave.
    #[inline]
    fn run<const MARKED: bool>(&mut self, block: &mut [F]) {
        let rest = if self.delay().get() != SIDE_BY_SIDE {
            block
        } else {
            let (groups, rest) = block.as_chunks_mut::<SIDE_BY_SIDE>();
            let (gain, c) = (self.core.gain, self.complement);
            // The steps of [`recurrence`](Self::recurrence), `SIDE_BY_SIDE` of them at once.
            match self.form {
                AllPassForm::Lattice => self.core.exchange::<_, MARKED>(groups, |old, x| {
                    (c * x + gain * old, c * old - gain * x)
                }),
                AllPassForm::Freeverb => self
                    .core
                    .exchange::<_, MARKED>(groups, |old, x| (x + gain * old, old - x)),
            }
            rest
        };
        for x in rest {
            let old = self.core.output_in::<MARKED>();
            let (stored, out) = self.recurrence(*x, old);
            self.core.push_in::<MARKED>(stored);
            *x = out;
        }
    }

    /// Returns how long the all-pass keeps sounding after its input stops.
    ///
    /// This is its *tail*. `floor` is the level it must fall to, in decibels below the input's
    /// peak; -60 dB is usual. The answer is always [`Tail::Finite`], maybe longer than the real
    /// tail, never shorter.
    ///
    /// A coefficient of greater magnitude used earlier still counts until the filter is
    /// [at rest](Self::is_at_rest) or reset.
    ///
    /// # Algorithm
    ///
    /// An input that stays on one side of zero adds up all the echoes. So the count runs until the
    /// echoes after the `n`th, in absolute value, sum to less than the floor.
    ///
    /// With `a = |g|`, that sum is `(1 + a) a^n` for the lattice and `a^n / (1 - a)` for the
    /// Freeverb form. The figure is `(1 + n)(D + 2)`.
    ///
    /// After a coefficient of greater magnitude `b`, the figure is at least that for `n` trips with
    /// `b^n / (1 - b)` at the floor. The line then holds at most `1 / (1 - b)` of the input's peak,
    /// and no later trip keeps more than `b` of it. Neither form outputs more than it reads.
    ///
    /// # Examples
    ///
    /// The lattice's echoes after the 11th sum to `1.5 * 0.5^11`, less than -60 dB:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
    /// use tutti_units::{AllPassCoefficient, Db, Samples, Tail};
    ///
    /// let delay = NonZeroUsize::new(4).unwrap();
    /// let g = AllPassCoefficient::clamped(0.5);
    /// let ap = AllPassFilter::<f32>::new(AllPassForm::Lattice, delay, g);
    /// assert_eq!(ap.tail(Db::new(-60.0)), Tail::Finite(Samples::new(12 * 6)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let (trip, gain) = (self.delay().get() as f64, self.core.gain.into());
        let own = match self.form {
            AllPassForm::Lattice => echo_train_scaled(trip, 2, gain, 1.0 + f64::abs(gain), floor),
            AllPassForm::Freeverb => echo_train_to_input(trip, 2, 1, gain, floor),
        };
        let earlier = if self.is_at_rest() {
            0.0
        } else {
            self.core.earlier()
        };
        Tail::Finite(if earlier > f64::abs(gain) {
            own.max(echo_train_to_input(trip, 2, 1, earlier, floor))
        } else {
            own
        })
    }
}

impl<F: Real> StatefulProcessor for AllPassFilter<F> {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.core.skip();
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
