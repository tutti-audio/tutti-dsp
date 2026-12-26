use tutti_units::{Gain, PhaseStep, RunningPhase, Samples};

use crate::lfo::PulseWidth;
use crate::oscillator::OscillatorStep;
use crate::unison::{Unison, UnisonCopies};

/// The length of the arrays: the most copies.
const COPIES: usize = Unison::MAX_COPIES;

/// The cycle fraction of one count of a 32-bit phase, `2^-32`.
const COUNT: f32 = 1.0 / 4_294_967_296.0;

/// The phase count of the half cycle.
const HALF: u32 = 1 << 31;

/// The shape a [`UnisonOscillator`] is read as.
///
/// All shapes read the same phases, so changing the shape keeps them. More may be added, so a
/// `match` needs a wildcard arm. `p` is each copy's phase in cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UnisonWave {
    /// `sin(2πp)`, computed by a polynomial.
    Sine,
    /// `2p - 1`, smoothed like [`OscillatorWave::Saw`](crate::OscillatorWave::Saw).
    Saw,
    /// A pulse of the width `w` set by [`UnisonTarget`], less its average: `2 - 2w` for the first
    /// `w` of a cycle and `-2w` for the rest.
    ///
    /// It has no average at any width, so its peaks come near 2 at a narrow one. A width of 0 or 1
    /// is silent. A [`PulseOscillator`](crate::PulseOscillator) stays in -1 to 1 and keeps its
    /// average.
    Pulse,
    /// `1 - 4|p - 1/2|`, smoothed like
    /// [`OscillatorWave::Triangle`](crate::OscillatorWave::Triangle).
    Triangle,
}

/// The settings of a [`UnisonOscillator`], given to [`set`](UnisonOscillator::set) or
/// [`ramp_to`](UnisonOscillator::ramp_to).
///
/// Element `i` of each array is copy `i`; elements past the oscillator's count are ignored. The
/// [`Default`] is stopped and silent, with a width of one half.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnisonTarget {
    /// How far each copy's phase moves a sample. A step backwards stops the copy.
    pub steps: [OscillatorStep<f32>; Unison::MAX_COPIES],
    /// Each copy's volume in the left output, and in
    /// [`mix_mono_into`](UnisonOscillator::mix_mono_into)'s output.
    pub left: [Gain; Unison::MAX_COPIES],
    /// Each copy's volume in the right output.
    pub right: [Gain; Unison::MAX_COPIES],
    /// The width of [`UnisonWave::Pulse`], the same for every copy.
    pub width: PulseWidth,
}

impl Default for UnisonTarget {
    fn default() -> Self {
        let stopped = OscillatorStep {
            step: PhaseStep::ZERO,
            cycles: 0.0,
        };
        Self {
            steps: [stopped; COPIES],
            left: [Gain::SILENT; COPIES],
            right: [Gain::SILENT; COPIES],
            width: PulseWidth::HALF,
        }
    }
}

/// The values that ramp, in the forms the sample loop takes.
#[derive(Clone, Copy, Debug)]
struct Values {
    /// The phase counts a frame of each copy, at most half a cycle.
    step: [u32; COPIES],
    left: [f32; COPIES],
    right: [f32; COPIES],
    /// The pulse's width in phase counts: where its falling edge is.
    edge: u32,
}

impl Values {
    const STOPPED: Self = Self {
        step: [0; COPIES],
        left: [0.0; COPIES],
        right: [0.0; COPIES],
        edge: HALF,
    };

    /// `target` for an oscillator of `copies` copies: the rest are stopped and silent.
    fn new(target: &UnisonTarget, copies: usize) -> Self {
        let mut values = Self::STOPPED;
        for i in 0..copies {
            // The nearest 32-bit count. A forward step is at most `2^63`, so it does not wrap.
            values.step[i] = ((target.steps[i].forward().step.get() + (1 << 31)) >> 32) as u32;
            values.left[i] = target.left[i].get() as f32;
            values.right[i] = target.right[i].get() as f32;
        }
        // The nearest count; a width within half a count of 1 is the widest.
        let edge = (target.width.counts() >> 31).div_ceil(2);
        values.edge = edge.min(u64::from(u32::MAX)) as u32;
        values
    }

    /// The change a frame that takes `self` to `goal` in `frames` frames. The counts are rounded
    /// towards zero, so a ramp does not pass its goal; its end sets the goal itself.
    fn change(&self, goal: &Self, frames: usize) -> Self {
        let count = |from: u32, to: u32| ((i64::from(to) - i64::from(from)) / frames as i64) as u32;
        let gain = |from: f32, to: f32| (to - from) / frames as f32;
        Self {
            step: core::array::from_fn(|i| count(self.step[i], goal.step[i])),
            left: core::array::from_fn(|i| gain(self.left[i], goal.left[i])),
            right: core::array::from_fn(|i| gain(self.right[i], goal.right[i])),
            edge: count(self.edge, goal.edge),
        }
    }
}

/// A change of nothing.
const STEADY: Values = Values {
    step: [0; COPIES],
    left: [0.0; COPIES],
    right: [0.0; COPIES],
    edge: 0,
};

/// One over each step in counts, which gives a copy's distance from an edge in samples. It is
/// infinite for a stopped copy, whose corrections are then 0.
fn inverses(steps: impl Fn(usize) -> f32) -> [f32; COPIES] {
    core::array::from_fn(|i| 1.0 / steps(i))
}

/// Up to eight detuned copies of one oscillator, mixed into a left and a right output.
///
/// Each copy has its own phase, pitch and volumes. [`Unison`] works out the pitches and volumes of
/// a note's copies.
///
/// # Examples
///
/// Seven saws around 220 Hz:
///
/// ```
/// use tutti_dsp_oscillator::{
///     OscillatorStep, Unison, UnisonOscillator, UnisonTarget, UnisonWave,
/// };
/// use tutti_units::{Cents, Hz, Normalized, SampleRate};
///
/// let unison = Unison::supersaw();
/// let half = Normalized::new(0.5).unwrap();
/// let mut target = UnisonTarget::default();
/// for (i, copy) in unison.at(Cents::new(30.0), half, half).iter().enumerate() {
///     let frequency = copy.ratio * Hz::new(220.0);
///     target.steps[i] = OscillatorStep::new(frequency, SampleRate::HZ_48000);
///     // No panning here: multiply your pan law in.
///     (target.left[i], target.right[i]) = (copy.gain, copy.gain);
/// }
/// let mut saws = UnisonOscillator::new(unison.copies());
/// saws.set(&target);
/// let (mut left, mut right) = ([0.0; 64], [0.0; 64]);
/// saws.mix_into(UnisonWave::Saw, &mut left, &mut right);
/// assert!(left.iter().any(|x| *x != 0.0));
/// ```
///
/// # Setting and ramping
///
/// [`set`](Self::set) takes new settings at once. [`ramp_to`](Self::ramp_to) moves to them in
/// straight lines over a number of frames. The output does not depend on how frames are split into
/// calls.
///
/// [`mix_into`](Self::mix_into) adds to its outputs, so several oscillators mix into one pair.
///
/// The oscillator is `Copy` and holds everything inline. A copy made before a call reads the same
/// phases again, so a change of shape can crossfade from the copy's old shape to the new one.
///
/// # Accuracy
///
/// The phases are 32-bit counts of `2^-32` cycles and the samples are `f32`, so that eight copies
/// compute side by side. A pitch is off by at most `2^-33` of the sample rate: 2.3e-5 Hz at 192 kHz
/// (0.002 cent at 20 Hz), and 5.6e-6 Hz at 48 kHz. The phase does not drift beyond that.
///
/// A sine, saw or triangle sample is within 3e-7 (-130 dB) of the band-limited wave at its own
/// phase. The pulse's falling edge is at the nearest count, an error of up to `2^-32` of the
/// samples in a cycle: 1.2e-6 at 20 Hz and 192 kHz.
///
/// Against an [`Oscillator`](crate::Oscillator) in `f64` with its 64-bit phase, the two drift
/// apart. After one second at 20 Hz and 192 kHz the gap is 1.9e-5 cycle, 0.18 of a sample. Sine
/// then differs by 1.2e-4 and triangle by 8e-5 of full scale. A saw differs by up to 0.32 on the
/// samples of its jump, where so small a shift moves the value that far, and by 4e-5 elsewhere. At
/// 20 Hz and 48 kHz the sine differs by 2e-5.
///
/// The shapes are smoothed with the PolyBLEP and PolyBLAMP of
/// [`Oscillator`](crate::Oscillator#antialiasing).
#[derive(Clone, Copy, Debug)]
pub struct UnisonOscillator {
    copies: UnisonCopies,
    phase: [u32; COPIES],
    /// The values of the next frame.
    now: Values,
    /// The change a frame while `remaining` is not 0.
    change: Values,
    /// Where the ramp ends.
    goal: Values,
    /// The inverse steps the corrections use: those of the middle of a ramp while it runs.
    inverse: [f32; COPIES],
    /// The frames left of the ramp.
    remaining: usize,
}

impl UnisonOscillator {
    /// Creates an oscillator of `copies` copies at phase 0, stopped and silent.
    ///
    /// See [`UnisonOscillator`] for an example.
    #[must_use]
    pub fn new(copies: UnisonCopies) -> Self {
        Self {
            copies,
            phase: [0; COPIES],
            now: Values::STOPPED,
            change: STEADY,
            goal: Values::STOPPED,
            inverse: inverses(|_| 0.0),
            remaining: 0,
        }
    }

    /// Returns the number of copies.
    #[must_use]
    pub const fn copies(&self) -> UnisonCopies {
        self.copies
    }

    /// Sets the phase of each copy, rounded down to `2^-32` of a cycle: the start of a note.
    ///
    /// Pitches, volumes, width and a ramp under way stay as they are.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Unison, UnisonCopies, UnisonOscillator};
    /// use tutti_units::{Phase, RunningPhase};
    ///
    /// let mut two = UnisonOscillator::new(UnisonCopies::new(2).unwrap());
    /// let mut phases = [RunningPhase::ZERO; Unison::MAX_COPIES];
    /// phases[1] = RunningPhase::at(Phase::wrapped(0.5).unwrap());
    /// two.restart(phases);
    /// ```
    pub fn restart(&mut self, phases: [RunningPhase; Unison::MAX_COPIES]) {
        self.phase = phases.map(|phase| (phase.get() >> 32) as u32);
    }

    /// Takes the settings in `target` from the next frame on, ending a ramp.
    ///
    /// See [`UnisonOscillator`] for an example.
    pub fn set(&mut self, target: &UnisonTarget) {
        self.goal = Values::new(target, usize::from(self.copies.get()));
        self.arrive();
    }

    /// Moves pitches, volumes and width to `target` over `frames` frames.
    ///
    /// The ramp starts from what the next frame would have had, whether or not a ramp was under
    /// way. A ramp of 0 frames is [`set`](Self::set).
    ///
    /// In a ramp of `N` frames from `a` to `b`, frame `n` (from 0) has `a + n (b - a) / N`, and
    /// frame `N` and after have `b`. So the first frame still has `a`. A step or width changes by a
    /// whole number of `2^-32` cycles a frame, rounded towards zero, and a volume adds up in `f32`.
    /// A frame's phase is the starting phase plus the steps of the frames before it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{UnisonCopies, UnisonOscillator, UnisonTarget};
    /// use tutti_units::{Gain, Samples};
    ///
    /// let mut one = UnisonOscillator::new(UnisonCopies::new(1).unwrap());
    /// let mut target = UnisonTarget::default();
    /// target.left[0] = Gain::UNITY;
    /// one.ramp_to(&target, Samples::new(480)); // fade in over 10 ms at 48 kHz
    /// ```
    pub fn ramp_to(&mut self, target: &UnisonTarget, frames: Samples) {
        self.goal = Values::new(target, usize::from(self.copies.get()));
        let frames = frames.get();
        if frames == 0 {
            self.arrive();
            return;
        }
        self.change = self.now.change(&self.goal, frames);
        self.inverse = inverses(|i| 0.5 * (self.now.step[i] as f32 + self.goal.step[i] as f32));
        self.remaining = frames;
    }

    /// Takes the goal's values and stops ramping.
    fn arrive(&mut self) {
        self.now = self.goal;
        self.change = STEADY;
        self.inverse = inverses(|i| self.goal.step[i] as f32);
        self.remaining = 0;
    }

    /// Adds the next frames of `wave` to `left` and `right` and moves on.
    ///
    /// Each frame adds every copy times its volume for that side. It writes as many frames as the
    /// shorter slice holds.
    ///
    /// See [`UnisonOscillator`] for an example.
    pub fn mix_into(&mut self, wave: UnisonWave, left: &mut [f32], right: &mut [f32]) {
        let frames = left.len().min(right.len());
        let (left, right) = (&mut left[..frames], &mut right[..frames]);
        if self.copies.get() == 1 {
            self.stereo::<1>(wave, left, right);
        } else {
            self.stereo::<COPIES>(wave, left, right);
        }
    }

    /// Adds the next frames of `wave` to `out`, each copy times its
    /// [`left`](UnisonTarget::left) volume, and moves on. This is the single output for one copy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{UnisonCopies, UnisonOscillator, UnisonWave};
    ///
    /// let mut one = UnisonOscillator::new(UnisonCopies::new(1).unwrap());
    /// let mut out = [0.25f32; 4];
    /// one.mix_mono_into(UnisonWave::Sine, &mut out);
    /// assert_eq!(out, [0.25; 4]); // silent until set, and it adds
    /// ```
    pub fn mix_mono_into(&mut self, wave: UnisonWave, out: &mut [f32]) {
        if self.copies.get() == 1 {
            self.mono::<1>(wave, out);
        } else {
            self.mono::<COPIES>(wave, out);
        }
    }

    fn stereo<const N: usize>(&mut self, wave: UnisonWave, left: &mut [f32], right: &mut [f32]) {
        let mut done = 0;
        // At most two spans: the rest of a ramp and what follows it.
        while done < left.len() {
            let span = self.span(left.len() - done);
            let frames = left[done..done + span]
                .iter_mut()
                .zip(&mut right[done..done + span]);
            self.kernel::<N, _>(wave, frames, |(l, r), y, now| {
                *l += sum::<N>(core::array::from_fn(|i| y[i] * now.left[i]));
                *r += sum::<N>(core::array::from_fn(|i| y[i] * now.right[i]));
            });
            done += span;
            self.spend(span);
        }
    }

    fn mono<const N: usize>(&mut self, wave: UnisonWave, out: &mut [f32]) {
        let mut done = 0;
        while done < out.len() {
            let span = self.span(out.len() - done);
            let frames = out[done..done + span].iter_mut();
            self.kernel::<N, _>(wave, frames, |o, y, now| {
                *o += sum::<N>(core::array::from_fn(|i| y[i] * now.left[i]));
            });
            done += span;
            self.spend(span);
        }
    }

    /// How many of `frames` frames have one change a frame.
    fn span(&self, frames: usize) -> usize {
        if self.remaining == 0 {
            frames
        } else {
            frames.min(self.remaining)
        }
    }

    /// Counts `frames` frames of the ramp off, and ends it at its last.
    fn spend(&mut self, frames: usize) {
        if self.remaining != 0 {
            self.remaining -= frames;
            if self.remaining == 0 {
                self.arrive();
            }
        }
    }

    /// The match on the wave is here, once a span: each arm is a loop of its own with no branch on
    /// the wave.
    #[inline]
    fn kernel<const N: usize, T>(
        &mut self,
        wave: UnisonWave,
        frames: impl Iterator<Item = T>,
        emit: impl FnMut(T, &[f32; N], &Values),
    ) {
        match wave {
            UnisonWave::Sine => self.frames(sine, frames, emit),
            UnisonWave::Saw => self.frames(saw, frames, emit),
            UnisonWave::Pulse => self.frames(pulse, frames, emit),
            UnisonWave::Triangle => self.frames(triangle, frames, emit),
        }
    }

    /// Computes the first `N` copies of `sample` for each frame, gives them to `emit` with the
    /// frame's values, and advances.
    #[inline(always)]
    fn frames<const N: usize, T>(
        &mut self,
        sample: impl Fn(u32, u32, f32, u32) -> f32,
        frames: impl Iterator<Item = T>,
        mut emit: impl FnMut(T, &[f32; N], &Values),
    ) {
        // Locals, so that they stay in registers through the loop.
        let (mut phase, mut now) = (self.phase, self.now);
        let (change, inverse) = (self.change, self.inverse);
        for frame in frames {
            let y: [f32; N] =
                core::array::from_fn(|i| sample(phase[i], now.step[i], inverse[i], now.edge));
            emit(frame, &y, &now);
            for i in 0..N {
                phase[i] = phase[i].wrapping_add(now.step[i]);
                now.step[i] = now.step[i].wrapping_add(change.step[i]);
                now.left[i] += change.left[i];
                now.right[i] += change.right[i];
            }
            now.edge = now.edge.wrapping_add(change.edge);
        }
        self.phase = phase;
        self.now = now;
    }
}

/// The sum in a fixed order, by halves.
#[inline(always)]
fn sum<const N: usize>(mut values: [f32; N]) -> f32 {
    let mut half = N / 2;
    while half > 0 {
        for i in 0..half {
            values[i] += values[i + half];
        }
        half /= 2;
    }
    values[0]
}

/// PolyBLEP's correction of a jump of height 2 up, halved: `(x + 1)^2 / 2` before the jump and
/// `-(1 - x)^2 / 2` after, for a distance of `x` samples in `-1..1`, and 0 farther away. Both
/// sides are one expression, and the bounds are a selection, which also takes the NaN of a stopped
/// copy at its jump to 0.
#[inline(always)]
fn blep(distance: u32, inverse: f32) -> f32 {
    let x = distance as i32 as f32 * inverse;
    let a = 1.0 - x.abs();
    let a = if a > 0.0 { a } else { 0.0 };
    (0.5 * a * a).copysign(-x)
}

/// PolyBLAMP's correction of a corner: `(1 - |x|)^3 / 6` within a sample of it.
#[inline(always)]
fn blamp(distance: u32, inverse: f32) -> f32 {
    let x = distance as i32 as f32 * inverse;
    let a = 1.0 - x.abs();
    let a = if a > 0.0 { a } else { 0.0 };
    a * a * a * (1.0 / 6.0)
}

/// `sin(2πp)`: the phase, folded to the quarter cycle either side of 0, in an odd polynomial of
/// degree 9 in `u`, the minimax fit to `sin(πu/2)` on `-1..=1` with its first term taken as `π/2`,
/// which it is within 4e-8 of.
#[inline(always)]
fn sine(phase: u32, _step: u32, _inverse: f32, _edge: u32) -> f32 {
    let q = phase as i32;
    let folded = if (q ^ q.wrapping_shl(1)) < 0 {
        i32::MIN.wrapping_sub(q)
    } else {
        q
    };
    // The quarter cycle as 1.
    let u = folded as f32 * (4.0 * COUNT);
    let u2 = u * u;
    u * (core::f32::consts::FRAC_PI_2
        + u2 * (-0.645_963_4 + u2 * (0.079_688_48 + u2 * (-0.004_672_228 + u2 * 0.000_150_820_57))))
}

#[inline(always)]
fn saw(phase: u32, _step: u32, inverse: f32, _edge: u32) -> f32 {
    // `2p - 1` as a signed count from the half cycle.
    let naive = (phase ^ HALF) as i32 as f32 * (2.0 * COUNT);
    naive - 2.0 * blep(phase, inverse)
}

#[inline(always)]
fn pulse(phase: u32, _step: u32, inverse: f32, edge: u32) -> f32 {
    let naive = if phase < edge { 1.0 } else { -1.0 };
    let mean = edge as f32 * (2.0 * COUNT) - 1.0;
    naive - mean + 2.0 * blep(phase, inverse) - 2.0 * blep(phase.wrapping_sub(edge), inverse)
}

#[inline(always)]
fn triangle(phase: u32, step: u32, inverse: f32, _edge: u32) -> f32 {
    // `1 - 4|p - 1/2|` is `4|t| - 1` for the signed phase `t` in `-1/2..1/2`.
    let naive = (phase as i32 as f32).abs() * (4.0 * COUNT) - 1.0;
    // The slope changes by 8 a cycle at each corner, 8 times the step's cycles a sample. Half
    // the step converts as a signed count.
    let rise = (step >> 1) as i32 as f32 * (16.0 * COUNT);
    naive + rise * (blamp(phase, inverse) - blamp(phase.wrapping_sub(HALF), inverse))
}

#[cfg(test)]
mod tests;
