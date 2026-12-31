use core::num::NonZeroUsize;
use tutti_dsp_processor::StatefulProcessor;

use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{Bipolar, Db, Feedback, Latency, ReadPosition, Real, Samples, Tail};

use crate::InterpolationMode;
use crate::loop_line::LoopLine;
use crate::ring_out::echo_train_damped;

/// Whether a comb filter adds a delayed copy of its input, or of its output.
///
/// A *comb filter* mixes a signal with a delayed copy. That boosts some frequencies and cuts
/// others, evenly spaced like the teeth of a comb.
///
/// With a delay of a few milliseconds it colors a sound. With a long one you hear an echo.
///
/// See Julius O. Smith, *Physical Audio Signal Processing*, "Comb Filters".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CombForm {
    /// Adds one delayed copy of the input to the input.
    ///
    /// The output stops `D` frames after the input does, `D` being the delay.
    ///
    /// With `x` the input and `g` the gain, `y[n] = x[n] + g x[n - D]`, and `H(z) = 1 + g z^-D`. At
    /// sample rate `fs`, a positive `g` boosts by `1 + g` at multiples of `fs / D` and cuts to
    /// `1 - g` halfway between. A negative `g` swaps the two.
    Feedforward,
    /// Feeds the delayed output back into the line, giving repeating echoes.
    ///
    /// There is an echo every `D` frames, each `g` times the last. The output is only the echoes,
    /// so the first is at frame `D`. A low-pass can sit
    /// [inside the loop](CombFilter::retarget_damping).
    ///
    /// Its transfer function is `z^-D / (1 - g z^-D)`. It boosts by `1 / (1 - g)` at multiples of
    /// `fs / D` and cuts to `1 / (1 + g)` halfway between.
    Feedback,
}

impl CombForm {
    /// Returns `gain` limited to what a comb of this form allows.
    ///
    /// A [`Feedforward`](Self::Feedforward) comb allows any gain in `-1..=1`. A
    /// [`Feedback`](Self::Feedback) comb is limited to `0..=`[`Feedback::MAX_STABLE`] (0.99), so
    /// that its echoes die away. A negative gain becomes 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::CombForm;
    /// use tutti_units::Bipolar;
    ///
    /// let gain = Bipolar::new(-0.5).unwrap();
    /// assert_eq!(CombForm::Feedforward.clamp(gain), gain);
    /// assert_eq!(CombForm::Feedback.clamp(gain).get(), 0.0);
    /// ```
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

/// A comb filter on one channel: echoes, or a repeating pattern of boosted and cut frequencies.
///
/// Choose [`CombForm::Feedforward`] for one echo added to the input, or [`CombForm::Feedback`] for
/// repeating echoes. The delay `D`, in frames, is fixed; the gain can change. Reverbs such as
/// Freeverb are built from feedback combs.
///
/// For several channels and a smooth gain use [`Comb`](crate::Comb). For an echo with a changeable
/// time in seconds use [`Delay`](crate::Delay).
///
/// # Examples
///
/// A feedback comb of 4 frames and gain 0.5 repeats a click, each time half as loud:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_delay_line::{CombFilter, CombForm};
/// use tutti_units::Bipolar;
///
/// let delay = NonZeroUsize::new(4).unwrap();
/// let gain = Bipolar::new(0.5).unwrap();
/// let mut comb = CombFilter::<f32>::new(CombForm::Feedback, delay, gain);
/// let mut y = [0.0f32; 13];
/// y[0] = 1.0;
/// comb.process(&mut y);
/// assert_eq!((y[4], y[8], y[12]), (1.0, 0.5, 0.25));
/// ```
///
/// # Damping and freezing
///
/// A feedback comb can filter what goes round with a low-pass, so each echo loses some treble:
/// [`retarget_damping`](Self::retarget_damping). It can also be [frozen](Self::set_frozen), to
/// repeat what it holds for ever. A feedforward comb has no loop, so neither does anything to it.
///
/// # Bad input
///
/// A NaN or an infinity circulates in a feedback comb until it is reset.
/// [`process`](Self::process) does that after a block that received one. After
/// [`tick`](Self::tick), check [`is_finite`](Self::is_finite) at the end of each block.
///
/// A feedforward comb passes a bad value on until it is `D` frames old.
///
/// # Real-time use
///
/// Only [`new`](Self::new) and cloning allocate.
#[derive(Clone, Debug)]
pub struct CombFilter<F> {
    form: CombForm,
    core: LoopLine<F>,
    damping: OnePole<F>,
    store: OnePoleState<F>,
    /// Whether the loop is frozen: gain one, no damping.
    frozen: bool,
    /// The largest input a frozen loop has taken, and the largest value it has written, since it
    /// was last silent; 0 for none.
    frozen_input: f64,
    frozen_peak: f64,
}

impl<F: Real> CombFilter<F> {
    /// Creates a silent comb with a delay of `delay` frames and no damping.
    ///
    /// `gain` is limited by [`CombForm::clamp`]. It allocates, so call it while setting up and not
    /// from a real-time audio callback.
    ///
    /// See [`CombFilter`](Self#examples) for an example.
    #[must_use]
    pub fn new(form: CombForm, delay: NonZeroUsize, gain: Bipolar) -> Self {
        Self {
            form,
            core: LoopLine::new(delay, form.clamp(gain).get()),
            damping: OnePole::INSTANT,
            store: OnePoleState::ZERO,
            frozen: false,
            frozen_input: 0.0,
            frozen_peak: 0.0,
        }
    }

    /// Returns the delay in frames.
    ///
    /// A request over [`MAX_CAPACITY`](crate::MAX_CAPACITY)` + 1` frames is shortened to that.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        self.core.delay()
    }

    /// Changes the gain at once, limited by [`CombForm::clamp`].
    ///
    /// The stored echoes are kept. [`Comb`](crate::Comb) glides instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::Bipolar;
    ///
    /// let half = Bipolar::new(0.5).unwrap();
    /// let mut comb = CombFilter::<f32>::new(CombForm::Feedback, NonZeroUsize::MIN, half);
    /// assert_eq!([comb.tick(1.0), comb.tick(0.0)], [0.0, 1.0]);
    /// comb.retarget(Bipolar::new(0.25).unwrap());
    /// // The 0.5 already stored comes out, then a quarter of it.
    /// assert_eq!([comb.tick(0.0), comb.tick(0.0)], [0.5, 0.125]);
    /// ```
    pub fn retarget(&mut self, gain: Bipolar) {
        let ringing = !self.is_at_rest();
        if !ringing {
            self.forget_frozen();
        }
        self.core.retarget(self.form.clamp(gain).get(), ringing);
    }

    /// Sets the low-pass in the loop of a feedback comb, from the next frame.
    ///
    /// The filter is `s[n] = (1 - d) y[n] + d s[n - 1]`, with `y` the delayed signal and `d` the
    /// *pole*. [`OnePole::INSTANT`] means no damping. A feedforward comb ignores it.
    ///
    /// # Limit
    ///
    /// The pole is kept at most [`Feedback::MAX_STABLE`] (0.99), and a heavier damping, including
    /// [`OnePole::HOLD`], is treated as that. At 1 the filter would feed back a constant for ever.
    ///
    /// At 0.99 the loop is as dark as it gets: a cutoff of 77 Hz at 48 kHz
    /// (`-ln(0.99) / 2 pi` of the sample rate).
    ///
    /// # Examples
    ///
    /// A comb as Freeverb runs one: 1116 frames, a gain of 0.84 and a pole of 0.2:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_dsp_section::OnePole;
    /// use tutti_units::Bipolar;
    ///
    /// let mut comb = CombFilter::<f32>::new(
    ///     CombForm::Feedback,
    ///     NonZeroUsize::new(1116).unwrap(),
    ///     Bipolar::new(0.84).unwrap(),
    /// );
    /// comb.retarget_damping(OnePole::from_coefficient(1.0 - 0.2));
    /// let mut y = vec![0.0f32; 2300];
    /// y[0] = 1.0;
    /// comb.process(&mut y);
    /// // The first echo is the click itself. The second has been through the loop.
    /// assert_eq!(y[1116], 1.0);
    /// assert!(y[2232] > 0.0 && y[2232] < 0.84);
    /// ```
    pub fn retarget_damping(&mut self, damping: OnePole<F>) {
        let least = 1.0 - Feedback::MAX_STABLE.get();
        self.damping = if damping.coefficient() < F::from_design(least) {
            OnePole::from_coefficient(least)
        } else {
            damping
        };
    }

    /// Freezes or unfreezes the loop of a feedback comb.
    ///
    /// A frozen loop has a gain of exactly 1 and no damping, so what it holds repeats for ever. It
    /// is the only way past a gain of 0.99. A feedforward comb has no loop, so nothing happens.
    ///
    /// This is Freeverb's freeze mode, except that muting the input is up to you: input added while
    /// frozen piles up. The [`tail`](Self::tail) of a frozen comb is [`Tail::Unbounded`].
    ///
    /// Gain and damping set while frozen apply on unfreezing. The damping filter follows the signal
    /// meanwhile, so nothing jumps.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::Bipolar;
    ///
    /// let delay = NonZeroUsize::new(4).unwrap();
    /// let gain = Bipolar::new(0.5).unwrap();
    /// let mut comb = CombFilter::<f32>::new(CombForm::Feedback, delay, gain);
    /// comb.set_frozen(true);
    /// let mut y = [0.0f32; 13];
    /// y[0] = 1.0;
    /// comb.process(&mut y);
    /// // The echoes no longer fade.
    /// assert_eq!((y[4], y[8], y[12]), (1.0, 1.0, 1.0));
    /// ```
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Returns what was last given to [`set_frozen`](Self::set_frozen).
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Silences the comb, including the damping filter. Gain, damping and freeze are kept.
    pub fn reset(&mut self) {
        self.core.reset();
        self.store = OnePoleState::ZERO;
        self.forget_frozen();
    }

    fn forget_frozen(&mut self) {
        self.frozen_input = 0.0;
        self.frozen_peak = 0.0;
    }

    /// Returns `false` if a NaN or an infinity is stuck in the loop.
    ///
    /// Check it at the end of a block, and [`reset`](Self::reset) if it is `false`. A feedforward
    /// comb has no loop, so this is always `true` for it.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.form == CombForm::Feedforward || self.core.is_finite()
    }

    /// Returns `true` if the line and the damping filter hold only zeros.
    ///
    /// Silent input then gives exactly silent output. A fading loop does get there, because very
    /// quiet values are [stored as 0](tutti_dsp_section::negligible). The check does not search the
    /// buffer.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.core.is_at_rest() && self.store == OnePoleState::ZERO
    }

    /// Processes one frame and returns the output.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::Bipolar;
    ///
    /// let delay = NonZeroUsize::new(2).unwrap();
    /// let gain = Bipolar::new(0.5).unwrap();
    /// let mut comb = CombFilter::<f32>::new(CombForm::Feedforward, delay, gain);
    /// let out = [1.0, 0.0, 0.0, 0.0].map(|x| comb.tick(x));
    /// assert_eq!(out, [1.0, 0.0, 0.5, 0.0]);
    /// ```
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        self.tick_with(self.core.gain, x)
    }

    /// One frame in, one out, at `gain` in place of the comb's own coefficient: for a caller that
    /// moves the coefficient every frame.
    #[inline]
    pub(crate) fn tick_with(&mut self, gain: F, x: F) -> F {
        let old = self.core.output();
        self.step(gain, x, old)
    }

    /// Processes one frame with the loop `delay` frames long, in place of [`delay`](Self::delay).
    ///
    /// Use it for a delay that moves, as in a flanger. A fraction of a frame is read by linear
    /// interpolation. With the built length it is the same as [`tick`](Self::tick).
    ///
    /// To sweep around `D` frames by up to `E`, build the comb with `D + E`. A longer `delay` is
    /// treated as the built length, and one under a frame reads the value pushed last.
    ///
    /// # Stability
    ///
    /// A swept delay cannot make the loop grow, because a linear read lies between two stored
    /// values. For an input of peak 1 the stored signal never exceeds `1 / (1 - g)`, damped or not.
    ///
    /// After the input stops it falls no more slowly than at the longest delay, so
    /// [`tail`](Self::tail) still holds. A frozen comb keeps its peak.
    ///
    /// Cubic and Lagrange reads give no such bound, so there is no mode to choose. For one, build
    /// the loop on a [`FeedbackLine`](crate::FeedbackLine).
    ///
    /// # Examples
    ///
    /// A comb built for 9 frames and run at 4 behaves as a comb of 4:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::{Bipolar, ReadPosition, Samples};
    ///
    /// let g = Bipolar::new(0.5).unwrap();
    /// let nine = NonZeroUsize::new(9).unwrap();
    /// let mut roomy = CombFilter::<f64>::new(CombForm::Feedback, nine, g);
    /// let mut exact = CombFilter::<f64>::new(CombForm::Feedback, NonZeroUsize::new(4).unwrap(), g);
    /// let four = ReadPosition::from_samples(Samples::new(4));
    /// for n in 0..20 {
    ///     let x = if n == 0 { 1.0 } else { 0.0 };
    ///     assert_eq!(roomy.tick_at(x, four), exact.tick(x));
    /// }
    /// ```
    #[inline]
    pub fn tick_at(&mut self, x: F, delay: ReadPosition) -> F {
        let old = self.core.output_at(delay);
        self.step(self.core.gain, x, old)
    }

    /// The frame of the recurrence, given the loop's `old` output `D` frames back.
    #[inline]
    fn step(&mut self, gain: F, x: F, old: F) -> F {
        let (stored, out) = self.recurrence(gain, x, old);
        self.core.push(stored);
        out
    }

    /// What a frame stores in the loop and what it puts out.
    #[inline]
    fn recurrence(&mut self, gain: F, x: F, old: F) -> (F, F) {
        match self.form {
            CombForm::Feedforward => (x, x + gain * old),
            CombForm::Feedback => {
                let written = if self.frozen {
                    let written = x + OnePole::INSTANT.step(&mut self.store, old);
                    self.frozen_input = self.frozen_input.max(f64::abs(x.into()));
                    self.frozen_peak = self.frozen_peak.max(f64::abs(written.into()));
                    written
                } else {
                    x + gain * self.damping.step(&mut self.store, old)
                };
                (written, old)
            }
        }
    }

    /// Returns a value from inside the delay line, `delay` frames back from the last
    /// [`tick`](Self::tick).
    ///
    /// Reverbs take extra output *taps* like this. A fraction of a frame is filled as `mode` says.
    ///
    /// A feedback comb stores the input plus what was fed back. A feedforward comb stores the
    /// input. The line's capacity is [`delay`](Self::delay) minus 1, and a longer `delay` reads the
    /// capacity.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm, InterpolationMode};
    /// use tutti_units::{Bipolar, ReadPosition};
    ///
    /// let delay = NonZeroUsize::new(4).unwrap();
    /// let gain = Bipolar::new(0.5).unwrap();
    /// let mut comb = CombFilter::<f32>::new(CombForm::Feedforward, delay, gain);
    /// comb.tick(1.0);
    /// assert_eq!(comb.read(ReadPosition::ZERO, InterpolationMode::Nearest), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.core.read(delay, mode)
    }

    /// Processes a block in place.
    ///
    /// If a NaN or an infinity got into the loop, the comb is reset afterwards. This block is
    /// passed on as it came out, and the next starts from silence.
    ///
    /// See the [type's example](CombFilter#examples).
    pub fn process(&mut self, block: &mut [F]) {
        if self.is_at_rest() {
            self.core.forget_gains();
            self.forget_frozen();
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
        for x in block {
            let old = self.core.output_in::<MARKED>();
            let (stored, out) = self.recurrence(self.core.gain, *x, old);
            self.core.push_in::<MARKED>(stored);
            *x = out;
        }
    }

    /// Returns how long the comb keeps sounding after its input stops.
    ///
    /// This is its *tail*. `floor` is the level it must fall to, in decibels below the input's
    /// peak; -60 dB is usual. The answer may be longer than the real tail, never shorter, for any
    /// input.
    ///
    /// - A feedforward comb returns [`Tail::Finite`] of its delay, at any floor.
    /// - A frozen feedback comb returns [`Tail::Unbounded`].
    /// - Any other feedback comb returns [`Tail::Finite`]. It returns [`Tail::Unknown`] only if a
    ///   frozen loop's stored level is not finite.
    ///
    /// A higher gain used earlier still counts until the comb is [at rest](Self::is_at_rest) or
    /// reset.
    ///
    /// # Algorithm
    ///
    /// An input that stays on one side of zero adds up all the echoes. So the count runs until the
    /// echoes after the `n`th sum to less than the floor: `g^n / (1 - g)`.
    ///
    /// Echo `k` is at frame `k D`, and the figure is `(1 + n)(D + 2)`. See
    /// [`echo_train_to_input`](crate::echo_train_to_input).
    ///
    /// Damping smears each echo in time. The figure is then the first frame where Chernoff's bound
    /// on the rest of the impulse response is under the floor. It holds for every input and is
    /// finite for every gain and pole the comb accepts.
    ///
    /// Input into a frozen comb piles up. Until the comb is at rest or reset, the floor is lowered
    /// by the largest value the frozen loop stored over the largest input it took. Freezing while
    /// feeding silence changes nothing.
    ///
    /// # Examples
    ///
    /// At gain 0.5 the echoes after the 11th add up to less than -60 dB:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::{Bipolar, Db, Samples, Tail};
    ///
    /// let delay = NonZeroUsize::new(100).unwrap();
    /// let gain = Bipolar::new(0.5).unwrap();
    /// let mut comb = CombFilter::<f32>::new(CombForm::Feedback, delay, gain);
    /// let floor = Db::new(-60.0);
    /// assert_eq!(comb.tail(floor), Tail::Finite(Samples::new(12 * 102)));
    /// comb.set_frozen(true);
    /// assert_eq!(comb.tail(floor), Tail::Unbounded);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        match self.form {
            CombForm::Feedforward => Tail::Finite(Samples::new(self.delay().get())),
            CombForm::Feedback if self.frozen => Tail::Unbounded,
            CombForm::Feedback => {
                let gain = f64::abs(self.core.gain.into());
                // At rest, nothing is left of a higher coefficient.
                let (earlier, piled) = if self.is_at_rest() {
                    (0.0, 1.0)
                } else if self.frozen_input > 0.0 {
                    // How far what a frozen loop piled up is past the input that made it.
                    let piled = f64::max(1.0, self.frozen_peak / self.frozen_input);
                    (self.core.earlier(), piled)
                } else {
                    (self.core.earlier(), 1.0)
                };
                if !piled.is_finite() {
                    return Tail::Unknown;
                }
                // The floor is that much further under what the loop holds.
                let floor = Db::new(floor.get() - 20.0 * <f64 as Real>::log10(piled));
                self.tail_at_gain(gain.max(earlier), floor)
            }
        }
    }

    /// The tail of a feedback comb with the damping it has at `gain`. The bound has a length for a
    /// gain and a pole under 1, as the comb's are; [`Tail::Unknown`] is its answer for any other.
    pub(crate) fn tail_at_gain(&self, gain: f64, floor: Db) -> Tail {
        match echo_train_damped(
            self.delay().get() as f64,
            gain,
            self.damping.decay().into(),
            floor,
        ) {
            Some(frames) => Tail::Finite(frames),
            None => Tail::Unknown,
        }
    }
}

impl<F: Real> StatefulProcessor for CombFilter<F> {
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
            self.store = OnePoleState::ZERO;
            self.forget_frozen();
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
