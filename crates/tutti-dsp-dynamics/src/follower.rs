use core::marker::PhantomData;
use core::ops::Range;

use tutti_buffers::{Float, Planes};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_section::{OnePole, OnePoleState, ring};
use tutti_units::{Ballistics, Db, Real, SampleRate, SampleSpan, Samples, Seconds, Tail};

use crate::common::moved;
use crate::dynamics::instant;
use crate::key_levels;

/// An envelope follower: a one-pole smoother with one time constant when its target is above the
/// value (the attack) and another when it is below (the release), as in a level meter or a compressor's
/// level detector.
///
/// The choice of pole depends on the state, so the follower is nonlinear and is not a filter
/// section: the response to a sum of two inputs is not the sum of the responses.
/// Each pole is a [`OnePole`], so a time constant covers `1 - 1/e` of the distance to a constant
/// target in that many seconds.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::Follower;
/// use tutti_dsp_section::OnePoleState;
/// use tutti_units::{Ballistics, SampleRate, Seconds};
///
/// let times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap();
/// let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
/// let mut level = OnePoleState::ZERO;
/// // A burst of loudness is followed up quickly and let go slowly.
/// let up = follower.step(&mut level, 1.0);
/// let down = follower.step(&mut level, 0.0);
/// // One frame of a 100 ms release is a small step, here under 2% of the value.
/// assert!(up > 0.0 && up - down < 0.02 * up);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follower<F> {
    attack: OnePole<F>,
    release: OnePole<F>,
}

impl<F: Real> Follower<F> {
    /// A follower that never moves the value: a processor's field until its first `retarget`.
    pub(crate) const HOLD: Self = Self {
        attack: OnePole::HOLD,
        release: OnePole::HOLD,
    };

    /// The follower with the attack and release times of `times`, stepped once per frame at
    /// `rate`. A time of zero jumps to the target in that direction (see
    /// [`OnePole::from_time_constant`]).
    #[must_use]
    pub fn new(times: Ballistics, rate: SampleRate) -> Self {
        Self {
            attack: OnePole::from_time_constant(Some(times.attack()), rate),
            release: OnePole::from_time_constant(Some(times.release()), rate),
        }
    }

    /// Moves `state` one step toward `target` and returns the new value. The attack pole is used
    /// when `target` is above the value, the release pole otherwise (including when they are
    /// equal). A target that is not finite is ignored, as [`OnePole::step`] ignores it.
    #[inline]
    pub fn step(&self, state: &mut OnePoleState<F>, target: F) -> F {
        let pole = if target > state.get() {
            self.attack
        } else {
            self.release
        };
        pole.step(state, target)
    }
}

impl<F: Real> Follower<F> {
    /// The frames the value takes, stepping toward a constant target with the attack pole, to
    /// cover all but `floor` of its distance to it: see [`pole_tail`].
    pub(crate) fn attack_tail(&self, floor: Db) -> Tail {
        pole_tail(self.attack, floor)
    }

    /// As [`attack_tail`](Self::attack_tail) for the release pole.
    pub(crate) fn release_tail(&self, floor: Db) -> Tail {
        pole_tail(self.release, floor)
    }
}

impl<F: Real> Follower<F> {
    /// The follower of the two poles.
    pub(crate) fn from_poles(attack: OnePole<F>, release: OnePole<F>) -> Self {
        Self { attack, release }
    }

    pub(crate) fn attack_pole(&self) -> OnePole<F> {
        self.attack
    }

    pub(crate) fn release_pole(&self) -> OnePole<F> {
        self.release
    }
}

/// One pole of a follower under per-frame offsets of its time constant. The design of the last
/// offset is kept, so an offset that repeats costs a compare. It lives for one call, over one signal.
pub(crate) struct DrivenPole<F> {
    /// The pole and the seconds of the time the offsets are added to.
    base: OnePole<F>,
    time: f64,
    /// The shortest time a moved frame reads.
    shortest: f64,
    rate: SampleRate,
    /// The bits of the offset `last` was designed for.
    bits: u64,
    last: OnePole<F>,
}

impl<F: Real> DrivenPole<F> {
    /// `pole`, the design of `time`, whose moved frames read at least `shortest`.
    pub(crate) fn new(
        pole: OnePole<F>,
        time: Seconds,
        shortest: Seconds,
        rate: SampleRate,
    ) -> Self {
        Self {
            base: pole,
            time: time.get(),
            shortest: shortest.get(),
            rate,
            bits: 0.0f64.to_bits(),
            last: pole,
        }
    }

    /// The pole of frame `i`: the design of the time plus the offset of `signal`, or the base pole
    /// where the offset moves nothing.
    #[inline]
    pub(crate) fn pole_at<G: Float>(&mut self, signal: &Modulation<'_, G>, i: usize) -> OnePole<F> {
        let bits = signal.offset(i).to_bits();
        if bits != self.bits {
            self.bits = bits;
            self.last = moved(signal, self.time, i, self.shortest, f64::MAX)
                .map_or(self.base, |time| {
                    OnePole::from_time_constant(Some(Seconds::new(time)), self.rate)
                });
        }
        self.last
    }
}

/// The frames a one-pole `pole` takes to leave `floor` of its distance to a constant target:
/// `ceil(ln(floor) / ln(decay))` (the time constant in frames times the natural log of the floor's
/// amplitude ratio) and one frame more, so that the step that crosses `floor` is inside it.
/// [`Tail::None`] for a pole that jumps to its target, [`Tail::Unbounded`] for one that never
/// moves. Unlike [`Section::tail`](tutti_dsp_section::Section::tail), which bounds the sum of an impulse
/// response that may peak some frames in, a follower's distance falls from the first step.
pub(crate) fn pole_tail<F: Real>(pole: OnePole<F>, floor: Db) -> Tail {
    let span = ring(pole.decay().into(), floor);
    if span == SampleSpan::MAX {
        return Tail::Unbounded;
    }
    match span.to_samples_ceil().get() {
        0 => Tail::None,
        frames => Tail::Finite(Samples::new(frames.saturating_add(1))),
    }
}

impl<F: Real> Follower<F> {
    /// As [`step`](Self::step) for a value that moves from 0 either way (a gain change in dB, a cut or a
    /// lift): the attack pole is used when `target` is farther from 0 than the value, the release
    /// pole otherwise. For a value that is at most 0 this is `step` of its negation.
    #[inline]
    pub(crate) fn step_by_depth(&self, state: &mut OnePoleState<F>, target: F) -> F {
        let pole = if target.abs() > state.get().abs() {
            self.attack
        } else {
            self.release
        };
        pole.step(state, target)
    }
}

/// The [`Ballistics`] of `attack` and `release`, each moved into its range, so no pair is refused:
/// a time that is negative or NaN reads as 0 (instant) and one that is infinite as the longest
/// finite time. [`Ballistics::new`] returns `None` for the same values.
///
/// This is the clamped form of a constructor of `tutti-units`, which owns the type; it lives here
/// until that crate has its own.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::clamped_ballistics;
/// use tutti_units::{Ballistics, Seconds};
///
/// let times = clamped_ballistics(Seconds::new(f64::NAN), Seconds::new(0.2));
/// assert_eq!(times, Ballistics::new(Seconds::ZERO, Seconds::new(0.2)).unwrap());
/// ```
#[must_use]
pub fn clamped_ballistics(attack: Seconds, release: Seconds) -> Ballistics {
    let time = |t: Seconds| {
        Seconds::new(if t.get() > 0.0 {
            t.get().min(f64::MAX)
        } else {
            0.0
        })
    };
    // Both times are finite and not negative, so `new` is never `None`; the fallback is instant.
    Ballistics::new(time(attack), time(release)).unwrap_or_else(instant)
}

/// A function from a sample to the quantity a [`Detector`] smooths.
///
/// A trait because [`Detector`] is generic over it; the two measures are the unit types [`Peak`]
/// and [`MeanSquare`].
pub trait Measure {
    /// `x` converted to the quantity being followed.
    fn measure<F: Real>(x: F) -> F;
}

/// The magnitude `|x|`: a [`Detector`] of it follows the peak level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Peak;

impl Measure for Peak {
    #[inline]
    fn measure<F: Real>(x: F) -> F {
        x.abs()
    }
}

/// The square `x * x`: a [`Detector`] of it follows the mean square, whose root is the RMS level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MeanSquare;

impl Measure for MeanSquare {
    #[inline]
    fn measure<F: Real>(x: F) -> F {
        x * x
    }
}

/// Follows the level of a signal with a [`Follower`]: each sample is passed through the
/// [`Measure`] `M` ([`Peak`]: `|x|`; [`MeanSquare`]: `x * x`) and smoothed with an attack and a
/// release, as the rectifier and the smoother of a meter or a compressor's detector do. A sample
/// whose measure is not finite or overflows leaves the level where it was, as the follower ignores
/// a target that is not finite.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::PeakDetector;
/// use tutti_units::{Ballistics, SampleRate, Seconds};
///
/// let times = Ballistics::new(Seconds::ZERO, Seconds::new(0.5)).unwrap();
/// let mut detector = PeakDetector::<f32>::new(times, SampleRate::HZ_48000);
/// // An instant attack reaches the peak at once, the release lets it go slowly.
/// assert_eq!(detector.step(-0.8), 0.8);
/// assert!(detector.step(0.0) > 0.79);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detector<F, M> {
    follower: Follower<F>,
    state: OnePoleState<F>,
    measure: PhantomData<M>,
}

/// A [`Detector`] of the [`Peak`] level.
pub type PeakDetector<F> = Detector<F, Peak>;

/// A [`Detector`] of the [`MeanSquare`] level.
pub type MeanSquareDetector<F> = Detector<F, MeanSquare>;

impl<F: Real, M: Measure> Detector<F, M> {
    /// A detector at level 0 with the attack and release of `times` at `rate`.
    #[must_use]
    pub fn new(times: Ballistics, rate: SampleRate) -> Self {
        Self {
            follower: Follower::new(times, rate),
            state: OnePoleState::ZERO,
            measure: PhantomData,
        }
    }

    /// Takes the attack and release of `times` at `rate`; the level is kept.
    pub fn retarget(&mut self, times: Ballistics, rate: SampleRate) {
        self.follower = Follower::new(times, rate);
    }

    /// Back to level 0.
    pub fn reset(&mut self) {
        self.state = OnePoleState::ZERO;
    }

    /// The level now.
    #[must_use]
    pub fn level(&self) -> F {
        self.state.get()
    }

    /// Follows the measure of `x` one frame and returns the new level.
    #[inline]
    pub fn step(&mut self, x: F) -> F {
        self.follower.step(&mut self.state, M::measure(x))
    }
}

impl<F: Real> MeanSquareDetector<F> {
    /// The RMS level: the root of the mean square.
    #[must_use]
    pub fn rms(&self) -> F {
        self.level().sqrt()
    }
}

impl<F: Float, M: Measure> Detector<F, M> {
    /// Follows the loudest channel of `key` over `frames` (see [`key_levels`]): writes the
    /// detector's level at each frame into `out`. A key sample that is not finite reads as quiet,
    /// so the level stays finite.
    ///
    /// `out` is as long as `frames`, as for [`key_levels`].
    ///
    /// # Panics
    ///
    /// If `frames` is not within the key's frames.
    pub fn follow_key(&mut self, key: &Planes<'_, F>, frames: Range<usize>, out: &mut [F]) {
        key_levels(key, frames, out);
        for level in out.iter_mut() {
            *level = self.step(*level);
        }
    }
}

#[cfg(test)]
mod tests;
