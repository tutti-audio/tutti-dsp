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

/// A smoother that rises at one speed and falls at another, as the needle of a level meter does.
///
/// It follows a *target*, a value you give it each frame. While the target is above the value it
/// moves at the *attack* time, and otherwise at the *release* time. A time constant is the time to
/// cover about 63 % of the distance.
///
/// # Examples
///
/// A burst is followed up quickly and let go slowly:
///
/// ```
/// use tutti_dsp_dynamics::Follower;
/// use tutti_dsp_section::OnePoleState;
/// use tutti_units::{Ballistics, SampleRate, Seconds};
///
/// let times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap();
/// let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
/// let mut level = OnePoleState::ZERO;
/// let up = follower.step(&mut level, 1.0); // the attack: 1 ms
/// let down = follower.step(&mut level, 0.0); // the release: 100 ms
/// assert!(up > 0.0 && up - down < 0.02 * up);
/// ```
///
/// The follower holds no value itself: you keep the [`OnePoleState`], so one follower can serve
/// many signals. Each step is a [`OnePole`] filter, but the choice between two of them makes the
/// follower nonlinear: the response to a sum of inputs is not the sum of the responses.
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

    /// Creates a follower with the times of `times`, to be stepped once per frame at `rate`.
    ///
    /// A time of 0 jumps to the target in that direction.
    ///
    /// See [`Follower`] for an example.
    #[must_use]
    pub fn new(times: Ballistics, rate: SampleRate) -> Self {
        Self {
            attack: OnePole::from_time_constant(Some(times.attack()), rate),
            release: OnePole::from_time_constant(Some(times.release()), rate),
        }
    }

    /// Moves `state` one frame toward `target` and returns the new value.
    ///
    /// The attack time is used when `target` is above the value, and the release time otherwise. A
    /// target that is not finite is ignored.
    ///
    /// See [`Follower`] for an example.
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
    /// Returns how many frames the attack takes to get within `floor` of a constant target.
    ///
    /// `floor` is the fraction of the distance that is left, given in dB: -60 dB is a thousandth.
    /// It returns [`Tail::None`] for a time of 0 and [`Tail::Unbounded`] for one so long that the
    /// value never moves.
    ///
    /// It is a fraction of the followed quantity. A follower of a gain in dB can be off by more
    /// than `floor` in amplitude, if the distance is over about 9 dB.
    ///
    /// See [`release_tail`](Self::release_tail) for an example.
    #[must_use]
    // `ceil(ln(floor) / ln(decay))` frames and one more, so that the step which crosses `floor` is
    // inside the count. It bounds the count from any value toward any target on that side of it.
    pub fn attack_tail(&self, floor: Db) -> Tail {
        pole_tail(self.attack, floor)
    }

    /// Returns how many frames the release takes to get within `floor` of a constant target.
    ///
    /// It is [`attack_tail`](Self::attack_tail) for the release time.
    ///
    /// # Examples
    ///
    /// A 10 ms release takes about 70 ms to come within a thousandth:
    ///
    /// ```
    /// use tutti_dsp_dynamics::Follower;
    /// use tutti_units::{Ballistics, Db, SampleRate, Seconds, Tail};
    ///
    /// let times = Ballistics::new(Seconds::ZERO, Seconds::new(0.01)).unwrap();
    /// let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
    /// // 480 frames to the time constant, and 6.9 of them to 60 dB down.
    /// assert!(matches!(follower.release_tail(Db::new(-60.0)), Tail::Finite(_)));
    /// let Tail::Finite(frames) = follower.release_tail(Db::new(-60.0)) else { panic!() };
    /// assert!((3300..3330).contains(&frames.get()));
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
/// offset is kept, so an offset that repeats costs a compare. It lives for one call, over one
/// signal.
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
/// distance that is left. A distance of `travel` dB leaves a gain off by at most
/// `f travel ln 10 / 20` of itself, and `gain` dB, where over 0, multiplies that: the makeup or the
/// lift the output has at rest. Where the two together are under 1 the count is to `floor` itself.
pub(crate) fn gain_floor(floor: Db, travel: f64, gain: f64) -> Db {
    let weight = travel.max(0.0) * core::f64::consts::LN_10 / 20.0;
    let over = Db::from_amplitude(Amplitude::clamped(weight)).get() + gain.max(0.0);
    Db::new(floor.get() - over.max(0.0))
}

/// The frames a one-pole `pole` takes to leave `floor` of its distance to a constant target:
/// `ceil(ln(floor) / ln(decay))` (the time constant in frames times the natural log of the floor's
/// amplitude ratio) and one frame more, so that the step that crosses `floor` is inside it.
/// [`Tail::None`] for a pole that jumps to its target, [`Tail::Unbounded`] for one that never
/// moves. Unlike [`Section::tail`](tutti_dsp_section::Section::tail), which bounds the sum of an
/// impulse response that may peak some frames in, a follower's distance falls from the first step.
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
    /// As [`step`](Self::step) for a value that moves from 0 either way (a gain change in dB, a cut
    /// or a lift): the attack pole is used when `target` is farther from 0 than the value, the
    /// release pole otherwise. For a value that is at most 0 this is `step` of its negation.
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

/// How a [`Detector`] turns a sample into the number it smooths.
///
/// The two measures are [`Peak`] and [`MeanSquare`].
pub trait Measure {
    /// Returns the quantity to be followed for the sample `x`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{MeanSquare, Measure, Peak};
    ///
    /// assert_eq!(Peak::measure(-0.5f64), 0.5);
    /// assert_eq!(MeanSquare::measure(-0.5f64), 0.25);
    /// ```
    fn measure<F: Real>(x: F) -> F;
}

/// The size of a sample, `|x|`: a [`Detector`] of it follows the peak level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Peak;

impl Measure for Peak {
    #[inline]
    fn measure<F: Real>(x: F) -> F {
        x.abs()
    }
}

/// The square of a sample, `x * x`: a [`Detector`] of it follows the mean square.
///
/// Its root is the *RMS* level (root mean square), which is close to how loud a sound seems.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MeanSquare;

impl Measure for MeanSquare {
    #[inline]
    fn measure<F: Real>(x: F) -> F {
        x * x
    }
}

/// A level meter: it follows how loud a signal is, with an attack and a release.
///
/// `M` says what is measured: [`Peak`] or [`MeanSquare`]. A sample that is not finite, or whose
/// square overflows, leaves the level where it was.
///
/// # Examples
///
/// An instant attack catches a peak, and a slow release lets it go:
///
/// ```
/// use tutti_dsp_dynamics::PeakDetector;
/// use tutti_units::{Ballistics, SampleRate, Seconds};
///
/// let times = Ballistics::new(Seconds::ZERO, Seconds::new(0.5)).unwrap();
/// let mut detector = PeakDetector::<f32>::new(times, SampleRate::HZ_48000);
/// assert_eq!(detector.step(-0.8), 0.8); // loud: at once
/// assert!(detector.step(0.0) > 0.79); // quiet: still high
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
    /// Creates a detector at level 0 with the attack and release of `times` at `rate`.
    ///
    /// See [`Detector`] for an example.
    #[must_use]
    pub fn new(times: Ballistics, rate: SampleRate) -> Self {
        Self {
            follower: Follower::new(times, rate),
            state: OnePoleState::ZERO,
            measure: PhantomData,
        }
    }

    /// Changes the attack and release to those of `times` at `rate`. The level is kept.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::PeakDetector;
    /// use tutti_units::{Ballistics, SampleRate, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let slow = Ballistics::new(Seconds::ZERO, Seconds::new(1.0)).unwrap();
    /// let fast = Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap();
    /// let mut meter = PeakDetector::<f32>::new(slow, rate);
    /// meter.step(0.5);
    /// meter.retarget(fast, rate);
    /// assert_eq!(meter.level(), 0.5); // kept
    /// assert_eq!(meter.step(0.0), 0.0); // an instant release now
    /// ```
    pub fn retarget(&mut self, times: Ballistics, rate: SampleRate) {
        self.follower = Follower::new(times, rate);
    }

    /// Sets the level back to 0.
    pub fn reset(&mut self) {
        self.state = OnePoleState::ZERO;
    }

    /// Returns the level now, without a new sample.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    #[must_use]
    pub fn level(&self) -> F {
        self.state.get()
    }

    /// Returns how many frames of silence bring the level down to `floor` times what it is.
    ///
    /// It is the [`release_tail`](Follower::release_tail), whatever the level. `floor` applies to
    /// [`level`](Self::level). For a mean-square detector the RMS is its root, so give twice the
    /// decibels you want in the RMS.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::PeakDetector;
    /// use tutti_units::{Ballistics, Db, SampleRate, Seconds, Tail};
    ///
    /// let times = Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap();
    /// let meter = PeakDetector::<f32>::new(times, SampleRate::HZ_48000);
    /// assert_eq!(meter.tail(Db::new(-60.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.follower.release_tail(floor)
    }

    /// Takes the next sample `x` and returns the new level.
    ///
    /// See [`Detector`] for an example.
    #[inline]
    pub fn step(&mut self, x: F) -> F {
        self.follower.step(&mut self.state, M::measure(x))
    }
}

impl<F: Real> MeanSquareDetector<F> {
    /// Returns the RMS level, the root of the mean square.
    ///
    /// # Examples
    ///
    /// A square wave of amplitude 0.5 has an RMS of 0.5:
    ///
    /// ```
    /// use tutti_dsp_dynamics::MeanSquareDetector;
    /// use tutti_units::{Ballistics, SampleRate, Seconds};
    ///
    /// let times = Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap();
    /// let mut meter = MeanSquareDetector::<f64>::new(times, SampleRate::HZ_48000);
    /// meter.step(-0.5);
    /// assert_eq!(meter.level(), 0.25);
    /// assert_eq!(meter.rms(), 0.5);
    /// ```
    #[must_use]
    pub fn rms(&self) -> F {
        self.level().sqrt()
    }
}

impl<F: Float, M: Measure> Detector<F, M> {
    /// Follows the loudest channel of `key` over `frames`, writing the level at each frame into
    /// `out`.
    ///
    /// A key sample that is not finite reads as quiet, so the level stays finite. `out` is as long
    /// as `frames`, as for [`key_levels`].
    ///
    /// # Panics
    ///
    /// Panics if `frames` is not within the key's frames.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::Planes;
    /// use tutti_dsp_dynamics::PeakDetector;
    /// use tutti_units::{Ballistics, SampleRate, Seconds};
    ///
    /// let times = Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap();
    /// let mut meter = PeakDetector::<f32>::new(times, SampleRate::HZ_48000);
    /// let key = [0.5f32, -1.0, 0.25];
    /// let mut levels = [0.0; 3];
    /// meter.follow_key(&Planes::mono(&key), 0..3, &mut levels);
    /// assert_eq!(levels, [0.5, 1.0, 0.25]);
    /// ```
    pub fn follow_key(&mut self, key: &Planes<'_, F>, frames: Range<usize>, out: &mut [F]) {
        key_levels(key, frames, out);
        for level in out.iter_mut() {
            *level = self.step(*level);
        }
    }
}

#[cfg(test)]
mod tests;
