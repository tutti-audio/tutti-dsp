//! [`TransientDetector`], which reports the position of each attack in a signal to the sample.

use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::Float;
use tutti_dsp_section::OnePoleState;
use tutti_units::{Amplitude, Ballistics, Real, SampleRate, Samples, Seconds, Unit};

use crate::Follower;
use crate::error::{ControlsError, within};
use crate::key::level;

/// How many fast time constants back the steepest rise is looked for: a one-pole closes `1 - e^-5`
/// (99.3 %) of a step in five time constants, so a step that has pushed the difference over the
/// threshold began within them.
const LOOKBACK_TIME_CONSTANTS: f64 = 5.0;

/// The share of the threshold the difference must fall under before a new attack counts.
const REARM: f64 = 0.5;

/// How far the fast envelope must stand above the slow one for an attack: finite and above zero,
/// in the signal's own scale (a full-scale sample is `1.0`).
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::TransientThreshold;
/// use tutti_units::Amplitude;
///
/// assert!(TransientThreshold::new(Amplitude::new(0.05).unwrap()).is_some());
/// assert_eq!(TransientThreshold::new(Amplitude::new(0.0).unwrap()), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite and above 0",
    valid = |raw| raw.get().is_finite() && raw.get() > 0.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct TransientThreshold(Amplitude);

/// The time constant of one of the two envelopes of a [`TransientDetector`]: from 0.1 ms to 1 s.
///
/// The floor is 0.1 ms, a deliberate limit and not an accident of the range: it is the period of a
/// 10 kHz tone and under five frames at 48 kHz, so an envelope with a shorter time follows the
/// waveform of the signal and not its level, and its coefficient approaches the one of a follower
/// that takes the input as it is. A caller that passes a configuration on from another
/// implementation must clamp a shorter time to the floor first; [`new`](Self::new) refuses it.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::TransientTime;
/// use tutti_units::Seconds;
///
/// assert!(TransientTime::new(Seconds::new(0.001)).is_some());
/// assert_eq!(TransientTime::new(Seconds::new(2.0)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "from 0.1 ms to 1 s",
    valid = |raw| raw.get() >= 1e-4 && raw.get() <= 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct TransientTime(Seconds);

/// The error from [`TransientTimes::new`] when the fast time is not shorter than the slow time.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("the fast envelope time {fast} is not below the slow envelope time {slow}")]
pub struct TransientTimesError {
    /// The fast envelope's time constant; not below `slow`.
    pub fast: Seconds,
    /// The slow envelope's time constant.
    pub slow: Seconds,
}

/// The time constants of the fast and the slow envelope of a [`TransientDetector`], the fast one
/// strictly the shorter: a pair that is not so cannot be built.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::{TransientTime, TransientTimes};
/// use tutti_units::Seconds;
///
/// let time = |s| TransientTime::new(Seconds::new(s)).unwrap();
/// assert!(TransientTimes::new(time(0.001), time(0.03)).is_ok());
/// assert!(TransientTimes::new(time(0.03), time(0.03)).is_err());
/// ```
///
/// With the `serde` feature the times save as their `fast` and `slow` and are read back through
/// [`new`](Self::new), which refuses a fast time that is not below the slow one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "TransientTimesForm", try_from = "TransientTimesForm")
)]
pub struct TransientTimes {
    fast: TransientTime,
    slow: TransientTime,
}

impl TransientTimes {
    /// The pair of `fast` and `slow`.
    ///
    /// # Errors
    ///
    /// [`TransientTimesError`] when `fast` is not below `slow`.
    pub fn new(fast: TransientTime, slow: TransientTime) -> Result<Self, TransientTimesError> {
        if fast.get() < slow.get() {
            Ok(Self { fast, slow })
        } else {
            Err(TransientTimesError {
                fast: fast.get(),
                slow: slow.get(),
            })
        }
    }

    /// The fast envelope's time constant: the shorter it is, the shorter an attack it sees and the
    /// more of a low tone's ripple it follows.
    #[must_use]
    pub fn fast(&self) -> TransientTime {
        self.fast
    }

    /// The slow envelope's time constant: the level an attack is measured against, and the slope of
    /// a fade it tolerates.
    #[must_use]
    pub fn slow(&self) -> TransientTime {
        self.slow
    }
}

impl Default for TransientTimes {
    /// 1 ms fast and 30 ms slow.
    fn default() -> Self {
        Self {
            fast: TransientTime(Seconds::new(0.001)),
            slow: TransientTime(Seconds::new(0.03)),
        }
    }
}

/// The follower of one envelope: both its attack and its release are `time`.
pub(crate) fn envelope_follower<F: Real>(time: TransientTime, rate: SampleRate) -> Follower<F> {
    // A time within 0.1 ms to 1 s is finite and not negative, so the pair is always built.
    let times = Ballistics::new(time.get(), time.get())
        .expect("a transient time is finite and not negative");
    Follower::new(times, rate)
}

/// The controls of a [`TransientDetector`]. They are fixed when it is built: the fast time sets the
/// length of the ring the detector looks back through.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransientDetectorDesign {
    /// How far the fast envelope must stand above the slow one, and rise within the lookback.
    pub threshold: TransientThreshold,
    /// The time constants of the two envelopes.
    pub times: TransientTimes,
    /// The least spacing between two reported positions, at least 0.
    pub min_gap: Seconds,
}

impl Default for TransientDetectorDesign {
    /// A threshold of 0.05, the default [`TransientTimes`] and a minimum gap of 50 ms.
    fn default() -> Self {
        Self {
            threshold: TransientThreshold(Amplitude::new(0.05).expect("0.05 is an amplitude")),
            times: TransientTimes::default(),
            min_gap: Seconds::new(0.05),
        }
    }
}

/// Finds where notes begin in a signal, to the exact sample: an attack detector over one channel,
/// fed a sample at a time.
///
/// The detector follows the magnitude `|x|` of the signal with two one-pole envelopes of time
/// constants `tau_fast < tau_slow` (the envelopes of a [`TransientShaper`](crate::TransientShaper)),
/// `f` and `s` at each frame, and calls a frame an attack when both hold, with `T` the threshold:
///
/// ```text
///   f - s > T                         the fast envelope stands above the slow one, and
///   f - min(f over the last L) > T    the fast envelope has risen by more than T in the lookback,
/// ```
///
/// where the lookback `L` is `ceil(5 tau_fast * rate) + 1` frames, cut short at the last
/// detection. After a step from silence to level `A`, `f - s` is
/// `A ((1 - c_s)^(m + 1) - (1 - c_f)^(m + 1))` at the `m`-th frame after it, with
/// `c = 1 - e^(-1 / (tau * rate))` the coefficient of a one-pole, so a step is found at the first
/// frame at which that passes `T`. The second condition keeps the ripple of a periodic signal, and
/// the slow envelope's catching up after an attack, from reading as a new attack: a rectified sine of
/// amplitude `A` and frequency `f_0` ripples the fast envelope by about
/// `0.84 A / sqrt(1 + (4 pi f_0 tau_fast)^2)` peak to peak, which must stay under `T`. A slow rise is
/// not an attack: a ramp of slope `g` per frame keeps `f - s` near `g (tau_slow - tau_fast) rate` and
/// moves the fast envelope by `g L` in the lookback.
///
/// **The position** is not the frame at which the conditions were met, which is some frames after the
/// attack began: it is the frame of the steepest rise of the fast envelope in the lookback, the frame
/// at which `f` gained most (a step to a level has its largest rise at its first frame). The earliest
/// of equal rises wins.
///
/// **Gaps.** A detection disarms the detector until `f - s` falls under half the threshold, and no
/// two positions are closer than the minimum gap: an attack inside the gap of the last position is
/// consumed, not reported later.
///
/// The position [`push`](Self::push) returns is in frames since the first sample pushed (or the last
/// reset), and is at or before the sample just pushed.
///
/// A NaN sample reads as quiet and an infinite one as the largest `f32` level, so the envelopes
/// stay finite and nothing latches. The detector has no latency and no tail: it passes no signal. The
/// ring is allocated when it is built and nothing after that allocates.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::{TransientDetector, TransientDetectorDesign};
/// use tutti_units::{SampleRate, Samples};
///
/// let controls = TransientDetectorDesign::default();
/// let mut detector = TransientDetector::<f64>::new(SampleRate::HZ_48000, &controls).unwrap();
/// let mut found = Vec::new();
/// for n in 0..2_000 {
///     // Silence, then a step to 0.5 at frame 1000.
///     let x = if n < 1_000 { 0.0 } else { 0.5 };
///     found.extend(detector.push(x));
/// }
/// assert_eq!(found, [Samples::new(1_000)]);
/// ```
#[derive(Clone, Debug)]
pub struct TransientDetector<F: Float> {
    fast: Follower<F>,
    slow: Follower<F>,
    fast_level: OnePoleState<F>,
    slow_level: OnePoleState<F>,
    threshold: F,
    /// The difference under which a disarmed detector arms again.
    rearm: F,
    min_gap: usize,
    /// The fast envelope at each of the last frames, as a ring of the lookback plus one.
    recent: Box<[F]>,
    /// The ring's next slot to write.
    head: usize,
    /// How many of the newest ring slots count: the frames since the last detection, the detecting
    /// frame included, up to the ring's length.
    filled: usize,
    armed: bool,
    last: Option<usize>,
    /// The frames pushed since the reset.
    frames: usize,
}

impl<F: Float> TransientDetector<F> {
    /// A detector at `rate` with `controls`. Allocates the lookback ring. Do not call it from the audio
    /// thread.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for a minimum gap that is not
    /// finite or is negative.
    pub fn new(
        rate: SampleRate,
        controls: &TransientDetectorDesign,
    ) -> Result<Self, ControlsError> {
        let gap = within(
            "min_gap",
            controls.min_gap.get(),
            0.0,
            f64::MAX,
            "finite and at least 0",
        )?;
        let times = controls.times;
        let lookback_frames = LOOKBACK_TIME_CONSTANTS * times.fast().get().get() * rate.get();
        let lookback = lookback_frames.ceil() as usize + 1;
        let threshold = controls.threshold.get();
        Ok(Self {
            fast: envelope_follower(times.fast(), rate),
            slow: envelope_follower(times.slow(), rate),
            fast_level: OnePoleState::ZERO,
            slow_level: OnePoleState::ZERO,
            threshold: F::from_unit(threshold),
            rearm: F::from_unit(threshold) * F::lit(REARM),
            min_gap: Seconds::new(gap).to_samples(rate).get(),
            recent: vec![F::ZERO; lookback + 1].into_boxed_slice(),
            head: 0,
            filled: 0,
            armed: true,
            last: None,
            frames: 0,
        })
    }

    /// Back to silence: both envelopes at 0, armed, no position kept, and the next sample is frame
    /// 0 again. Allocates nothing.
    pub fn reset(&mut self) {
        self.fast_level = OnePoleState::ZERO;
        self.slow_level = OnePoleState::ZERO;
        self.recent.fill(F::ZERO);
        self.head = 0;
        self.filled = 0;
        self.armed = true;
        self.last = None;
        self.frames = 0;
    }

    /// Takes the next sample; returns the position, counted in frames from the first sample pushed
    /// since the build or the last [`reset`](Self::reset), of the attack this sample confirmed. The
    /// position is at or before this sample. Allocates nothing.
    pub fn push(&mut self, x: F) -> Option<Samples> {
        let key = level(x);
        let fast = self.fast.step(&mut self.fast_level, key);
        let slow = self.slow.step(&mut self.slow_level, key);
        let at = self.frames;
        self.frames += 1;

        self.recent[self.head] = fast;
        self.head = (self.head + 1) % self.recent.len();
        self.filled = (self.filled + 1).min(self.recent.len());

        let excess = fast - slow;
        if !self.armed {
            if excess < self.rearm {
                self.armed = true;
            }
            return None;
        }
        let attack = excess > self.threshold && fast - self.lowest() > self.threshold;
        if !attack {
            return None;
        }
        self.armed = false;
        let spaced = self.last.is_none_or(|last| at - last >= self.min_gap);
        let position = self.steepest(at);
        self.filled = 1;
        if !spaced {
            return None;
        }
        self.last = Some(position);
        Some(Samples::new(position))
    }

    /// The `i`-th newest fast envelope value, 0 the newest.
    fn newest(&self, i: usize) -> F {
        let len = self.recent.len();
        self.recent[(self.head + len - 1 - i) % len]
    }

    /// The lowest fast envelope value among the counted frames.
    fn lowest(&self) -> F {
        (0..self.filled)
            .map(|i| self.newest(i))
            .fold(self.newest(0), |low, v| if v < low { v } else { low })
    }

    /// The frame of the largest rise of the fast envelope among the counted frames, the frame `at`
    /// being the newest; the earliest of equal rises. `at` itself when one frame counts.
    fn steepest(&self, at: usize) -> usize {
        let mut best = at;
        let mut best_rise = None;
        for back in (0..self.filled.saturating_sub(1)).rev() {
            let rise = self.newest(back) - self.newest(back + 1);
            if best_rise.is_none_or(|b| rise > b) {
                best_rise = Some(rise);
                best = at - back;
            }
        }
        best
    }
}

/// The saved form of [`TransientTimes`]: the arguments of [`TransientTimes::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "TransientTimes")]
struct TransientTimesForm {
    fast: TransientTime,
    slow: TransientTime,
}

#[cfg(feature = "serde")]
impl From<TransientTimes> for TransientTimesForm {
    fn from(times: TransientTimes) -> Self {
        Self {
            fast: times.fast,
            slow: times.slow,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<TransientTimesForm> for TransientTimes {
    type Error = TransientTimesError;

    fn try_from(form: TransientTimesForm) -> Result<Self, TransientTimesError> {
        Self::new(form.fast, form.slow)
    }
}

#[cfg(test)]
mod tests;
