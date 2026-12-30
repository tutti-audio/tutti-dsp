use alloc::boxed::Box;
use alloc::vec::Vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_units::{Db, Latency, ReadPosition, Real, Samples, Tail};

use crate::AllPass;

/// The most frames the impulse response is rendered for when the tail is measured: past it the
/// all-pass is taken not to die away and its tail is [`Tail::Unbounded`].
const MEASURED_FRAMES: usize = 5 << 20;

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
    /// The tail at each step of the floor, or `None` if the response does not die away.
    tail: Option<[usize; STEPS]>,
}

impl<F: Real> NestedAllPass<F> {
    // Renders the impulse response twice, in `f64`, to measure the [`tail`](Self::tail), so it takes a
    // time of the order of the tail times the number of levels. Allocates, so call it when setting up
    // and not from a real-time audio callback.
    /// Creates a silent nest of `outer` with the all-passes of `inner` inside it, each in the one
    /// before.
    ///
    /// A delay longer than [`MAX_CAPACITY`](tutti_dsp_delay_line::MAX_CAPACITY) is shortened to it.
    ///
    /// It also measures the [`tail`](Self::tail) by running the echoes twice, so it can take a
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

    /// Returns how long the all-pass can still sound after its input stops: the frames until it is
    /// under `floor`, relative to full scale, whatever input within full scale it was given.
    ///
    /// The figure is where the magnitudes of the rest of the impulse response add up to no more
    /// than the floor, taken at the 6 dB step at or under `floor`, so it depends on no state.
    /// [`Tail::Unbounded`] if the response does not die away in 5,242,880 frames, and
    /// [`Tail::Unknown`] for a floor under -144 dB.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let Some(tail) = &self.tail else {
            return Tail::Unbounded;
        };
        // The first step at or under the floor, counting the steps from 1.
        let step = <f64 as Real>::ceil(floor.get() / STEP.get()).max(1.0) as usize;
        tail.get(step - 1)
            .map_or(Tail::Unknown, |&frames| Tail::Finite(Samples::new(frames)))
    }
}

/// The steps of the floor a tail is measured at.
const STEP: Db = Db::new(-6.0);
/// The number of those steps, down to -144 dB.
const STEPS: usize = 24;

/// A sum of magnitudes that keeps what each addition rounds off. The tail is read from the
/// difference of two such sums, and at a low floor that difference is far smaller than what a plain
/// sum of millions of terms loses, which made a tail too short.
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    lost: f64,
}

impl Sum {
    fn add(&mut self, term: f64) {
        let sum = self.sum + term;
        // Exact for the larger term first; the sum of magnitudes is that one from the second term on.
        self.lost += if self.sum >= term {
            (self.sum - sum) + term
        } else {
            (term - sum) + self.sum
        };
        self.sum = sum;
    }
}

/// For each step of the floor, the frames after which the magnitudes of the rest of the impulse
/// response add up to no more than it, or `None` if the response does not die away: see
/// [`NestedAllPass::tail`].
fn measure_tail(levels: &[AllPass]) -> Option<[usize; STEPS]> {
    let probe = || NestedAllPass::<f64> {
        levels: levels.iter().map(Level::new).collect(),
        tail: None,
    };
    let trips: usize = probe().levels.iter().map(|l| l.line.capacity().get()).sum();
    // Far under the lowest step: the response is taken as over once a whole round of it is under this.
    let over = Db::new(-300.0).to_amplitude().get();
    let (mut nest, mut total, mut frames, mut quiet) = (probe(), Sum::default(), 0, 0);
    while quiet <= trips {
        if frames == MEASURED_FRAMES {
            return None;
        }
        let y = <f64 as Real>::abs(nest.tick(if frames == 0 { 1.0 } else { 0.0 }));
        total.add(y);
        quiet = if y < over { quiet + 1 } else { 0 };
        frames += 1;
    }
    // What is left past the frames rendered: under `over` a frame, falling by 300 dB in no more than
    // those frames, so less than `over` for each of them.
    let unrendered = over * frames as f64;
    let mut tail = [frames; STEPS];
    let (mut nest, mut before, mut step) = (probe(), Sum::default(), 0);
    for n in 0..frames {
        // What the frames from `n` on add up to.
        let rest = (total.sum - before.sum) + (total.lost - before.lost) + unrendered;
        while step < STEPS {
            let floor = Db::new(STEP.get() * (step + 1) as f64);
            if rest > floor.to_amplitude().get() {
                break;
            }
            tail[step] = n;
            step += 1;
        }
        before.add(<f64 as Real>::abs(nest.tick(if n == 0 {
            1.0
        } else {
            0.0
        })));
    }
    Some(tail)
}

impl<F: Real + Send> StatefulProcessor for NestedAllPass<F> {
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
        self.levels.iter().all(|level| level.line.is_at_rest())
    }

    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            for level in &mut self.levels {
                level.line.forget();
            }
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
