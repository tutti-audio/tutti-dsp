use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{ReadPosition, Real, Samples, Tail};

use crate::AllPass;

/// The most frames the impulse response is rendered for when the tail is measured: past it the
/// all-pass is taken not to fall to the floor and its tail is [`Tail::Unbounded`].
const MEASURED_FRAMES: usize = 1 << 22;

/// One level of the nest: the line that holds the level's `s = c v`, the coefficient `g` and
/// `c = sqrt(1 - g^2)`: the normalized lattice of `AllPassFilter`.
#[derive(Clone, Debug)]
struct Level<F> {
    line: DelayLine<F>,
    /// The loop's delay, as the line holds it.
    read: ReadPosition,
    gain: F,
    complement: F,
}

impl<F: Real> Level<F> {
    fn new(level: &AllPass) -> Self {
        let line = DelayLine::new(Samples::new(level.delay.get()));
        Self {
            read: ReadPosition::from_samples(line.capacity()),
            line,
            gain: F::from_design(level.gain.get()),
            complement: F::from_design(<f64 as Real>::sqrt(
                (1.0 - level.gain.get()) * (1.0 + level.gain.get()),
            )),
        }
    }

    /// The level's `s[n - D]`, read before the frame is pushed.
    #[inline]
    fn tap(&self) -> F {
        self.line.loop_tap(self.read, InterpolationMode::Nearest)
    }
}

// A nested all-pass: a Schroeder all-pass whose delay line is followed by another all-pass, which holds
// another, and so on (the structure is named in William G. Gardner, "A realtime multichannel room simulator", JASA
// 92(4), 1992); the transfer function below is derived here from the structure.
//
// A level of delay `D` and coefficient `g` is the lattice all-pass `H(z) = (P(z) - g) / (1 - g P(z))` with
// the delay `P = z^-D` of the lattice replaced by `P = z^-D A(z)`, `A` the next level (the last level
// keeps `P = z^-D`). A delay in series with an all-pass has unit magnitude, and `(P - g) / (1 - g P)` of
// a `P` of unit magnitude has it too, so the nest is an all-pass whatever the depth: `|H| = 1` at every
// frequency. Its impulse response starts at `-g` of the outermost level and, for the first `2 D`
// frames of that level, is `(1 - g^2)` times the delayed impulse response of the inner nest.
//
// A nest of one level is [`AllPassFilter`](tutti_dsp_delay_line::AllPassFilter) in its lattice
// form, and every level is computed as it is, in the normalized form. The loop recirculates, so a
// NaN or an infinity stays in it until [`reset`](Self::reset); [`process`](Self::process) resets
// after a block that wrote one.
/// A *diffuser*: it smears a click into a burst of echoes without changing the tone.
///
/// It is an all-pass whose delay holds another all-pass, and so on. Put one before a reverb to make
/// it sound dense sooner. Its level is the same at every frequency, so it colors nothing.
///
/// # Examples
///
/// An outer all-pass of 7 frames with one of 3 frames inside:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_reverb::{AllPass, NestedAllPass};
/// use tutti_units::AllPassCoefficient;
///
/// let level = |delay, gain| AllPass {
///     delay: NonZeroUsize::new(delay).unwrap(),
///     gain: AllPassCoefficient::new(gain).unwrap(),
/// };
/// let mut diffuser = NestedAllPass::<f64>::new(level(7, 0.5), &[level(3, 0.25)]);
/// let response: Vec<f64> = (0..8)
///     .map(|n| diffuser.tick(if n == 0 { 1.0 } else { 0.0 }))
///     .collect();
/// // `-gain` at once; then the outer delay, and the inner all-pass's direct term.
/// assert_eq!(response[0], -0.5);
/// assert!((response[7] - 0.75 * -0.25).abs() < 1e-15);
/// ```
///
/// # Details
///
/// A NaN or an infinity stays in the loop until [`reset`](Self::reset); [`process`](Self::process)
/// resets after a block that has one. Only [`new`](Self::new) allocates.
///
/// The structure is named in William G. Gardner, "A realtime multichannel room simulator", JASA
/// 92(4), 1992.
#[derive(Clone, Debug)]
pub struct NestedAllPass<F> {
    /// The levels, outermost first: at least one.
    levels: Box<[Level<F>]>,
    tail: Tail,
}

impl<F: Real> NestedAllPass<F> {
    // Renders the impulse response once, in `f64`, to measure the [`tail`](Self::tail), so it takes a
    // time of the order of the tail times the number of levels. Allocates, so call it when setting up
    // and not from a real-time audio callback.
    /// Creates a silent nest of `outer` with the all-passes of `inner` inside it, each in the one
    /// before.
    ///
    /// A delay longer than [`MAX_CAPACITY`](tutti_dsp_delay_line::MAX_CAPACITY) is shortened to it.
    ///
    /// It also measures the [`tail`](Self::tail) by running the echoes once, so it can take a
    /// while, and it allocates. Call it while setting up.
    ///
    /// See [`NestedAllPass`](Self#examples) for an example.
    #[must_use]
    pub fn new(outer: AllPass, inner: &[AllPass]) -> Self {
        let levels: Vec<AllPass> = core::iter::once(outer)
            .chain(inner.iter().copied())
            .collect();
        let tail = measure_tail(&levels);
        Self {
            levels: levels.iter().map(Level::new).collect(),
            tail,
        }
    }

    /// Processes one frame.
    ///
    /// See [`NestedAllPass`](Self#examples) for an example.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        // The innermost level's `P` is its delay alone, `s[n - D]`; every level outside it takes the
        // output of the level inside as its `P`, and that level's input is the outer one's `s[n - D]`.
        let Some(last) = self.levels.last() else {
            return x;
        };
        let mut p = last.tap();
        for k in (0..self.levels.len()).rev() {
            let input = if k == 0 { x } else { self.levels[k - 1].tap() };
            let level = &mut self.levels[k];
            let (g, c) = (level.gain, level.complement);
            level.line.push(c * input + g * p);
            p = c * p - g * input;
        }
        p
    }

    /// Processes a block in place, and resets if a NaN or an infinity reached the loop.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_reverb::{AllPass, NestedAllPass};
    /// use tutti_units::AllPassCoefficient;
    ///
    /// let outer = AllPass {
    ///     delay: NonZeroUsize::new(7).unwrap(),
    ///     gain: AllPassCoefficient::new(0.5).unwrap(),
    /// };
    /// let mut diffuser = NestedAllPass::<f64>::new(outer, &[]);
    /// let mut block = [1.0, 0.0, 0.0];
    /// diffuser.process(&mut block);
    /// assert_eq!(block, [-0.5, 0.0, 0.0]);
    /// assert_eq!(diffuser.depth(), 1);
    /// ```
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Silences the all-pass. The coefficients are kept.
    pub fn reset(&mut self) {
        for level in &mut self.levels {
            level.line.reset();
        }
    }

    /// Returns `true` if no NaN or infinity is in the loop.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.levels.iter().all(|l| l.line.is_finite())
    }

    /// Returns the number of all-passes, the outer one included.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.levels.len()
    }

    // Returns how long the all-pass rings after its input stops, until it is
    // [`TAIL_FLOOR`] down. The result may be longer than the true ring-out
    // but never shorter: the last frame of the unit impulse response (rendered at construction) that
    // is above the floor under its largest echo, and one trip of every level after it, which covers the gap between two echoes.
    // [`Tail::Unbounded`] for a response still above the floor after 4,194,304 frames.
    /// Returns how long the all-pass rings after its input stops, until it is [`TAIL_FLOOR`] down.
    ///
    /// It may be longer than the truth, never shorter. [`Tail::Unbounded`] if it is still above the
    /// floor after 4,194,304 frames.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.tail
    }
}

/// The tail of the nest of `levels`: see [`NestedAllPass::tail`].
fn measure_tail(levels: &[AllPass]) -> Tail {
    let mut probe = NestedAllPass::<f64> {
        levels: levels.iter().map(Level::new).collect(),
        tail: Tail::None,
    };
    let trips: usize = probe.levels.iter().map(|l| l.line.capacity().get()).sum();
    let floor = TAIL_FLOOR.to_amplitude().get();
    // The floor is under the largest echo, as an all-pass's other tails count it: the direct term does
    // not set it, and a coefficient near one spreads the echoes thin and long.
    let (mut last, mut peak) = (0, 0.0f64);
    for n in 0..MEASURED_FRAMES {
        let y = <f64 as Real>::abs(probe.tick(if n == 0 { 1.0 } else { 0.0 }));
        if n > 0 {
            peak = peak.max(y);
        }
        if n > 0 && y >= floor * peak {
            last = n;
        }
    }
    if last + trips >= MEASURED_FRAMES {
        return Tail::Unbounded;
    }
    Tail::Finite(Samples::new(last + 1 + trips))
}

#[cfg(test)]
mod tests;
