use core::num::NonZeroUsize;

use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{Bipolar, Db, Feedback, ReadPosition, Real, Samples, Tail};

use crate::InterpolationMode;
use crate::loop_line::LoopLine;
use crate::ring_out::echo_train_damped;

/// Which way a comb sums its delayed signal in (Julius O. Smith, *Physical Audio Signal
/// Processing*, "Comb Filters").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
    /// ([damping](CombFilter::retarget_damping)).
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

/// A comb of `D` frames on one delay line: the loop `v[n] = x[n] + g v[n - D]` that the forms of
/// [`CombForm`] read their output from (Julius O. Smith, *Physical Audio Signal Processing*,
/// "Comb Filters").
///
/// A feedback comb filters what it recirculates: the loop reads its delayed output through a
/// [`OnePole`], `s[n] = (1 - d) y[n] + d s[n - 1]`, so each trip loses highs, as in Freeverb's
/// lowpass-feedback comb. Without a [damping](Self::retarget_damping) it passes everything and the
/// comb is the plain one. A feedforward comb has no loop to filter, so its damping is ignored.
///
/// A feedback comb can be [frozen](Self::set_frozen): its loop then runs at gain exactly one with no
/// damping, so what it holds goes round for ever. The coefficient is clamped to
/// [`Feedback::MAX_STABLE`] ([`CombForm::clamp`]) and a freeze is the only way past it.
///
/// A feedback comb carries a NaN or an infinity round its loop until it is reset.
/// [`process`](Self::process) resets after a slice that wrote one; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. A feedforward
/// comb is not recursive and passes the poisoned frames on until they leave its `D` frames.
///
/// Only the constructor allocates; every other method is allocation-free.
///
/// # Examples
///
/// A feedback comb of 4 frames and gain 0.5 echoes an impulse at 4, 8 and 12 frames, each half
/// the last:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_delay_line::{CombFilter, CombForm};
/// use tutti_units::Bipolar;
///
/// let mut comb = CombFilter::<f32>::new(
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
pub struct CombFilter<F> {
    form: CombForm,
    core: LoopLine<F>,
    damping: OnePole<F>,
    store: OnePoleState<F>,
    /// Whether the loop is frozen: gain one, no damping.
    frozen: bool,
    /// The largest input a frozen loop has taken, and the largest value it has written, since it was
    /// last silent; 0 for none.
    frozen_input: f64,
    frozen_peak: f64,
}

impl<F: Real> CombFilter<F> {
    /// Creates a silent comb of `form`, its delay `delay` frames and its coefficient `gain` clamped
    /// to the form's range ([`CombForm::clamp`]), with no damping. Allocates, so call it when
    /// setting up and not from a real-time audio callback.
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

    /// Returns the loop length in frames, as passed to the constructor. A length over
    /// [`MAX_CAPACITY`](crate::MAX_CAPACITY)` + 1` is shortened to that.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        self.core.delay()
    }

    /// Takes the coefficient `gain`, clamped to the range of the comb's form
    /// ([`CombForm::clamp`]). The line and its contents are kept.
    pub fn retarget(&mut self, gain: Bipolar) {
        let ringing = !self.is_at_rest();
        if !ringing {
            self.forget_frozen();
        }
        self.core.retarget(self.form.clamp(gain).get(), ringing);
    }

    /// Takes the one-pole `damping` of the loop of a feedback comb ([`OnePole::INSTANT`] is
    /// none). A feedforward comb has no loop filter, so it changes nothing for it.
    ///
    /// **The pole is at most [`Feedback::MAX_STABLE`]** (0.99), the same ceiling as the loop's gain:
    /// a damping with a higher pole, or one that [holds](OnePole::HOLD), is taken as that pole. The
    /// filter is `s[n] = (1 - d) y[n] + d s[n - 1]`, so at `d = 1` it takes nothing in and keeps
    /// `s` for ever: the loop would write the constant `g s` into the line, in silence, and step
    /// when the damping moved again. At the end of its range the damping is therefore the darkest
    /// loop, a cutoff of `-ln(0.99) / 2 pi` of the sample rate (77 Hz at 48 kHz): what the filter
    /// holds leaves it by 1% a frame, with no step.
    pub fn retarget_damping(&mut self, damping: OnePole<F>) {
        let least = 1.0 - Feedback::MAX_STABLE.get();
        self.damping = if damping.coefficient() < F::from_design(least) {
            OnePole::from_coefficient(least)
        } else {
            damping
        };
    }

    /// Freezes the loop of a feedback comb or thaws it. A frozen loop runs at gain exactly one and
    /// with no damping, a lossless loop that repeats what it holds for ever (the freeze mode of
    /// Jezar's Freeverb: every comb's feedback one and damping zero, and the input muted, which is
    /// the caller's, as the comb's input is the caller's). It is the only way to a gain past
    /// [`Feedback::MAX_STABLE`]. The coefficient and the damping that [`retarget`](Self::retarget)
    /// and [`retarget_damping`](Self::retarget_damping) take while frozen are kept and apply when it
    /// thaws, and the loop filter's state follows the signal while frozen, so the thaw starts from
    /// it. A frozen comb's [`tail`](Self::tail) is [`Tail::Unbounded`]. A feedforward comb has no
    /// loop, so a freeze changes nothing for it.
    ///
    /// # Examples
    ///
    /// A frozen comb of 4 frames repeats an impulse for ever, at the gain it was built with or not:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::Bipolar;
    ///
    /// let mut comb = CombFilter::<f32>::new(
    ///     CombForm::Feedback,
    ///     NonZeroUsize::new(4).unwrap(),
    ///     Bipolar::new(0.5).unwrap(),
    /// );
    /// comb.set_frozen(true);
    /// let mut y = [0.0f32; 13];
    /// y[0] = 1.0;
    /// comb.process(&mut y);
    /// assert_eq!((y[4], y[8], y[12]), (1.0, 1.0, 1.0));
    /// ```
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Whether the loop is frozen: what [`set_frozen`](Self::set_frozen) was given.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Silences the comb: the line, and the loop filter's state. The coefficient and the damping
    /// are kept.
    pub fn reset(&mut self) {
        self.core.reset();
        self.store = OnePoleState::ZERO;
        self.forget_frozen();
    }

    fn forget_frozen(&mut self) {
        self.frozen_input = 0.0;
        self.frozen_peak = 0.0;
    }

    /// Whether the loop holds only finite frames; a feedforward comb has no loop, so it always
    /// does. Asked at the end of a block, a `false` is answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.form == CombForm::Feedforward || self.core.is_finite()
    }

    /// Whether every state the next frame reads is exactly 0, so that silent input gives exactly 0 out
    /// for ever: the line and the loop filter. One comparison and the filter's state, with no scan;
    /// a damped loop that fades ends here, the line writing what is under
    /// [`negligible`](tutti_dsp_section::negligible) as 0 and the one-pole taking its state to 0.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.core.is_at_rest() && self.store == OnePoleState::ZERO
    }

    /// One frame in, one out, at the comb's coefficient.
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

    /// One frame in, one out with the loop read at `delay` frames in place of
    /// [`delay`](Self::delay): a delay that moves, as a flanger's comb. `delay` is the loop's
    /// period in frames and a fraction is read linearly, so a line built for `D + E`
    /// frames takes a delay of `D` frames moved by up to `E` either way. A `delay` past the one the
    /// comb was built with is that delay, the longest the line holds, and one under a frame reads
    /// the frame pushed last. With the whole delay the comb was built with it is
    /// [`tick`](Self::tick), bit for bit.
    ///
    /// **A swept delay cannot make the loop grow.** The read is linear, so it answers a value
    /// between two stored frames, whatever `delay` does from frame to frame: in a feedback comb,
    /// with an input of peak 1, `|v|` never passes `1 / (1 - g)` (the damping is a weighted mean of
    /// what the loop has read, and keeps within the same figure), and once the input stops the loop
    /// falls no slower than at its longest delay, so [`tail`](Self::tail) holds for a swept delay
    /// too. A frozen comb keeps its peak. A feedforward comb has no loop. A read of negative
    /// weights (cubic, or Lagrange of order 2 and up) has no such bound, so this takes no mode: a
    /// loop that needs one is composed on a [`FeedbackLine`](crate::FeedbackLine), which limits
    /// what it feeds back.
    ///
    /// # Examples
    ///
    /// A feedback comb built for 9 frames and run at 4 is a comb of 4:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{CombFilter, CombForm};
    /// use tutti_units::{Bipolar, ReadPosition, Samples};
    ///
    /// let g = Bipolar::new(0.5).unwrap();
    /// let mut roomy = CombFilter::<f64>::new(CombForm::Feedback, NonZeroUsize::new(9).unwrap(), g);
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
        match self.form {
            CombForm::Feedforward => {
                self.core.push(x);
                x + gain * old
            }
            CombForm::Feedback => {
                let (gain, damping) = if self.frozen {
                    (F::ONE, OnePole::INSTANT)
                } else {
                    (gain, self.damping)
                };
                let loop_out = damping.step(&mut self.store, old);
                let written = x + gain * loop_out;
                if self.frozen {
                    self.frozen_input = self.frozen_input.max(f64::abs(x.into()));
                    self.frozen_peak = self.frozen_peak.max(f64::abs(written.into()));
                }
                self.core.push(written);
                old
            }
        }
    }

    /// A read tap inside the line: the loop signal `v` (`v[n] = x[n] + g v[n - D]`) `delay` frames
    /// back from the last [`tick`](Self::tick), filling a fraction of a frame as `mode` says. A
    /// `delay` past the line's capacity, one frame under [`delay`](Self::delay), reads the
    /// capacity.
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.core.read(delay, mode)
    }

    /// Runs `block` through the comb in place, and resets it if a NaN or an infinity reached its
    /// loop: the block that wrote it is passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F]) {
        if self.is_at_rest() {
            self.core.forget();
            self.forget_frozen();
        }
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Returns how long the comb rings after its input stops, until it is `floor` down the peak of
    /// its input, whatever the input (`tutti-dsp-lti`'s `TAIL_FLOOR`, -60 dB, is the
    /// usual figure). The result may be longer than the true ring-out but never shorter.
    ///
    /// What the loop holds was fed round at the coefficients it has had, so a feedback comb's figure
    /// is at the greatest of them since it was last [at rest](Self::is_at_rest) or reset: a lower one
    /// shortens it once the loop has fallen silent. Input fed to a
    /// [frozen](Self::set_frozen) comb is added to a loop that loses nothing and piles up there, so
    /// until the loop is at rest or reset the floor is counted from the largest value the frozen loop
    /// wrote, over the peak of the input it took. A freeze fed silence only turns what the loop
    /// holds, and leaves the figure as it was.
    ///
    /// A feedforward comb rings for its delay, at any floor: its response ends there. A feedback comb rings for its first echo and the
    /// trips to the floor at the coefficient it is aimed at. An input of one sign adds every echo (a
    /// full-scale step reads `1 / (1 - g)`), so the trips are counted to the floor of the echoes past
    /// them, `g^n / (1 - g)` at `g^k` each ([`echo_train_to_input`](crate::echo_train_to_input)); the
    /// echo `k` is at frame `k D`, so the frames past `(1 + n) D` hold only echoes past the `n`th, and
    /// the figure is `(1 + n)(D + 2)`. A damping smears every echo in time, by the law of a sum of
    /// geometric variables, and the figure is then the least frame where Chernoff's bound on that sum
    /// puts the response's absolute sum past it at the floor, which is proven for every input and
    /// longer than the undamped figure where the pole is close to one. Such a frame exists for every
    /// gain and pole the comb takes, both at most 0.99 (Chernoff's sum converges for `z` near enough
    /// 1), so a damped comb has a finite figure at every damping. A frozen feedback comb never
    /// stops: [`Tail::Unbounded`].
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

#[cfg(test)]
mod tests;
