use core::num::NonZeroUsize;

use tutti_units::{AllPassCoefficient, Db, ReadPosition, Real, Tail};

use crate::InterpolationMode;
use crate::loop_line::LoopLine;
use crate::ring_out::{echo_train_scaled, echo_train_to_input};

/// A loop of this delay is one [`AllPassFilter::process`] computes a trip of at once: its frames
/// read only the trip before. The spring's cascades are loops of it.
const SIDE_BY_SIDE: usize = 4;

/// Which output a Schroeder all-pass takes from its loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

/// A Schroeder all-pass of `D` frames on one delay line: the loop `v[n] = x[n] + g v[n - D]` that
/// the forms of [`AllPassForm`] read their output from (Julius O. Smith, *Physical Audio Signal
/// Processing*, "Allpass Filters").
///
/// **The lattice is passive while its coefficient moves.** It runs in the normalized form, the line
/// holding `s = c v` with `c = sqrt(1 - g^2)`, and each frame rotates the input and the line's
/// output `d`: `y = c d - g x`, `s[n] = c x + g d`. At a constant `g` that is the transfer function
/// above. The matrix `[[-g, c], [c, g]]` is orthogonal, so `y^2 + s^2 = x^2 + d^2` at every frame
/// whatever `g` does: the energy of the output and of the line never passes that of the input, to
/// the rounding of `F`. The loop form, with `v` in the line, gains energy when `g` moves.
///
/// The loop recirculates, so a NaN or an infinity stays round it until the filter is reset.
/// [`process`](Self::process) resets after a slice that wrote one; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Only the constructor allocates; every other method is allocation-free.
///
/// # Examples
///
/// A lattice of 4 frames and coefficient 0.5 passes an impulse as `-0.5` at once and `0.75` four
/// frames later:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
/// use tutti_units::AllPassCoefficient;
///
/// let mut ap = AllPassFilter::<f32>::new(
///     AllPassForm::Lattice,
///     NonZeroUsize::new(4).unwrap(),
///     AllPassCoefficient::new(0.5).unwrap(),
/// );
/// let mut y = [0.0f32; 5];
/// y[0] = 1.0;
/// ap.process(&mut y);
/// assert_eq!((y[0], y[4]), (-0.5, 0.75));
/// ```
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
    /// Creates a silent all-pass of `form`, its delay `delay` frames and its coefficient `gain`,
    /// which is inside `-1..1` so the loop decays. Allocates, so call it when setting up and not
    /// from a real-time audio callback.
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

    /// Returns the loop length in frames, as passed to the constructor. A length over
    /// [`MAX_CAPACITY`](crate::MAX_CAPACITY)` + 1` is shortened to that.
    #[must_use]
    pub fn delay(&self) -> NonZeroUsize {
        self.core.delay()
    }

    /// Takes the coefficient `gain`. The line and its contents are kept.
    pub fn retarget(&mut self, gain: AllPassCoefficient) {
        let ringing = !self.is_at_rest();
        self.core.retarget(gain.get(), ringing);
        let complement = complement_of(gain.get());
        self.complement = F::from_design(complement);
        self.inverse = F::from_design(1.0 / complement);
    }

    /// Silences the all-pass: the line. The coefficient is kept.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// Whether the loop holds only finite frames. Asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.core.is_finite()
    }

    /// Whether every state the next frame reads is exactly 0, so that silent input gives exactly 0 out
    /// for ever: the line is all zeros, which a loop that fades reaches (the line writes what is under
    /// [`negligible`](tutti_dsp_section::negligible) as 0).
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.core.is_at_rest()
    }

    /// One frame in, one out, at the all-pass's coefficient.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        let old = self.core.output();
        self.step(x, old)
    }

    /// One frame in, one out with the loop read at `delay` frames in place of
    /// [`delay`](Self::delay): a delay that moves, as the modulated all-pass of Dattorro's plate
    /// ("Effect Design, Part 1", 1997). `delay` is the loop's period in frames and a fraction is
    /// read linearly, so a line built for `D + E` frames takes a delay of `D` frames moved
    /// by up to `E` either way. A `delay` past the one the all-pass was built with is that delay,
    /// the longest the line holds, and one under a frame reads the frame pushed last. With the
    /// whole delay it was built with it is [`tick`](Self::tick), bit for bit.
    ///
    /// **At a constant coefficient a swept delay cannot make the loop grow.** The read is linear,
    /// so it answers a value between two stored frames, whatever `delay` does from frame to frame:
    /// with an input of peak 1, `v[n] = x[n] + g r` with `|r|` at most the largest `|v|` of the
    /// last `D` frames, so `|v|` never passes `1 / (1 - |g|)`; the lattice's output,
    /// `(1 - g^2) r - g x`, never passes `1 + 2 |g|`, and the Freeverb form's, `r - x`,
    /// `1 + 1 / (1 - |g|)`. Once the input stops the peak of every `D` frames is at most `|g|` of
    /// the one before, so [`tail`](Self::tail) holds for a swept delay too. A read of negative
    /// weights (cubic, or Lagrange of order 2 and up) has no such bound, so this takes no mode: a
    /// loop that needs one is composed on a [`FeedbackLine`](crate::FeedbackLine), which limits
    /// what it feeds back.
    ///
    /// # Examples
    ///
    /// A lattice built for 9 frames and run at 4 is a lattice of 4:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
    /// use tutti_units::{AllPassCoefficient, ReadPosition, Samples};
    ///
    /// let g = AllPassCoefficient::clamped(0.5);
    /// let mut roomy = AllPassFilter::<f64>::new(AllPassForm::Lattice, NonZeroUsize::new(9).unwrap(), g);
    /// let mut exact = AllPassFilter::<f64>::new(AllPassForm::Lattice, NonZeroUsize::new(4).unwrap(), g);
    /// let four = ReadPosition::from_samples(Samples::new(4));
    /// for n in 0..20 {
    ///     let x = if n == 0 { 1.0 } else { 0.0 };
    ///     assert_eq!(roomy.tick_at(x, four), exact.tick(x));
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
        let gain = self.core.gain;
        match self.form {
            // The rotation of the input and the line's output by `g`, `c`.
            AllPassForm::Lattice => {
                let c = self.complement;
                self.core.push(c * x + gain * old);
                c * old - gain * x
            }
            AllPassForm::Freeverb => {
                self.core.push(x + gain * old);
                old - x
            }
        }
    }

    /// A read tap inside the line: the loop signal `v` (`v[n] = x[n] + g v[n - D]`, which every
    /// form reads its output from) `delay` frames back from the last [`tick`](Self::tick),
    /// filling a fraction of a frame as `mode` says. The tank of a reverb reads its output taps
    /// from inside its lattices this way (Dattorro's table 2). The lattice keeps `c v` in its line
    /// and reads it over `c` of the coefficient in force, so the tap is `v` to the rounding of `F`
    /// at a constant coefficient. A `delay` past the line's
    /// capacity, one frame under [`delay`](Self::delay), reads the capacity.
    ///
    /// # Examples
    ///
    /// A lattice of 4 frames passes an impulse as `-g` at once and holds `v = 1` in its line, which
    /// the tap sees at the frame the impulse was pushed and 3 frames later at the end of the line:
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

    /// Runs `block` through the all-pass in place, and resets it if a NaN or an infinity reached
    /// its loop: the block that wrote it is passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F]) {
        if self.is_at_rest() {
            self.core.forget();
        }
        let rest = if self.delay().get() != SIDE_BY_SIDE {
            block
        } else {
            let (groups, rest) = block.as_chunks_mut::<SIDE_BY_SIDE>();
            let (gain, c) = (self.core.gain, self.complement);
            // The steps of [`step`](Self::step), `SIDE_BY_SIDE` of them at once.
            match self.form {
                AllPassForm::Lattice => self
                    .core
                    .exchange(groups, |old, x| (c * x + gain * old, c * old - gain * x)),
                AllPassForm::Freeverb => self
                    .core
                    .exchange(groups, |old, x| (x + gain * old, old - x)),
            }
            rest
        };
        for x in rest {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Returns how long the all-pass rings after its input stops, until it is `floor` down the peak
    /// of its input, whatever the input (`tutti-dsp-lti`'s `TAIL_FLOOR`, -60 dB, is the
    /// usual figure). The result may be longer than the true ring-out but never shorter: its first echo and the trips to
    /// the floor at the coefficient it is aimed at, each as long as the loop and the two frames a read
    /// spreads an echo over.
    ///
    /// An input of one sign adds every echo, so the floor is read against what the echoes past the
    /// `n`th sum to, which is the tail of the impulse response's absolute values (the most the output
    /// holds past it for an input of peak 1). With `a = |g|`, the lattice's echoes are `(1 - g^2)
    /// a^(k - 1)` at `k D`, which sum past the `n`th trip to `(1 - a^2) a^n / (1 - a) = (1 + a) a^n`;
    /// the Freeverb form's are `a^(k - 1)`, which sum to `a^n / (1 - a)`. The figure is `(1 + n)(D + 2)`
    /// for the least `n` where that is at the floor, and since the echo `k` is at frame `k D` the frames
    /// past `(1 + n) D` hold only echoes past the `n`th.
    ///
    /// What the loop holds was fed round at the coefficients it has had. After a coefficient of a
    /// greater magnitude `b`, until the loop is [at rest](Self::is_at_rest) or reset, the figure is
    /// at least that of `n` trips with `b^n / (1 - b)` at the floor: the line holds at most
    /// `1 / (1 - b)` of the input's peak (the lattice's `s` at most `sqrt((1 + b) / (1 - b))`,
    /// which is less), no trip after the input keeps more than `b` of it, and the output of either
    /// form is then no more than what it reads.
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

#[cfg(test)]
mod tests;
