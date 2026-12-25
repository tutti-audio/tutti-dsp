use core::marker::PhantomData;
use core::ops::Range;

use tutti_buffers::{Float, Planes};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_section::{OnePole, OnePoleState, ring};
use tutti_units::{
    Amplitude, Ballistics, Db, Real, SampleRate, SampleSpan, Samples, Seconds, Tail,
};

use crate::common::moved;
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
    /// cover all but `floor` of its distance to it, `floor` as an amplitude ratio:
    /// `ceil(ln(floor) / ln(decay))` (the time constant in frames times the natural log of the
    /// ratio) and one frame more, so that the step that crosses `floor` is inside it. A bound on
    /// the count, from any value toward any target on that side of it. [`Tail::None`] for a time
    /// of 0, which jumps there, [`Tail::Unbounded`] for a time so long that the value never moves.
    ///
    /// The fraction is of the followed quantity's distance. A follower of a gain in dB leaves that
    /// gain off by more than `floor` of itself when the distance is above `20 / ln 10` dB.
    #[must_use]
    pub fn attack_tail(&self, floor: Db) -> Tail {
        pole_tail(self.attack, floor)
    }

    /// As [`attack_tail`](Self::attack_tail) with the release pole, the one a value above its
    /// target takes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::Follower;
    /// use tutti_units::{Ballistics, Db, SampleRate, Seconds, Tail};
    ///
    /// let times = Ballistics::new(Seconds::ZERO, Seconds::new(0.01)).unwrap();
    /// let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
    /// // 480 frames to the time constant, and `ln(0.001)` of them to 60 dB down.
    /// assert!(matches!(follower.release_tail(Db::new(-60.0)), Tail::Finite(_)));
    /// assert_eq!(follower.attack_tail(Db::new(-60.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn release_tail(&self, floor: Db) -> Tail {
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

/// The floor a follower of a gain in dB counts to, so that the gain it stands for comes within
/// `floor` of the input's peak of where it goes. The follower's count is of the fraction `f` of its
/// distance that is left. A distance of `travel` dB leaves a gain off by at most `f travel ln 10 /
/// 20` of itself, and `gain` dB, where over 0, multiplies that: the makeup or the lift the output has
/// at rest. Where the two together are under 1 the count is to `floor` itself.
pub(crate) fn gain_floor(floor: Db, travel: f64, gain: f64) -> Db {
    let weight = travel.max(0.0) * core::f64::consts::LN_10 / 20.0;
    let over = Db::from_amplitude(Amplitude::clamped(weight)).get() + gain.max(0.0);
    Db::new(floor.get() - over.max(0.0))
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

    /// The frames of silence after which the level is at most `floor`, as an amplitude ratio, of
    /// what it was when they began: the release pole's
    /// [count](Follower::release_tail), whatever the level. `floor` is read against
    /// [`level`](Self::level), the followed quantity: a mean-square detector's RMS is its root, so
    /// is down to `floor` after the count for twice the decibels.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.follower.release_tail(floor)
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
