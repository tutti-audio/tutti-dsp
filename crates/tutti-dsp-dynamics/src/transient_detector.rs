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

/// How far the fast envelope must stand above the slow one for an attack to be found.
///
/// It is finite and above 0, in the signal's own scale (a full-scale sample is 1.0).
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

/// The time constant of one envelope of a [`TransientDetector`], from 0.1 ms to 1 s.
///
/// A shorter time would follow the shape of the wave and not its level: 0.1 ms is one period of a
/// 10 kHz tone. [`new`](Self::new) refuses it, so clamp a value from elsewhere first.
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

/// The error from [`TransientTimes::new`] when the fast time is not shorter than the slow one.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("the fast envelope time {fast} is not below the slow envelope time {slow}")]
pub struct TransientTimesError {
    /// The fast time given, which is not shorter than `slow`.
    pub fast: Seconds,
    /// The slow time given.
    pub slow: Seconds,
}

/// The times of the fast and the slow envelope, the fast one strictly shorter.
///
/// The default is 1 ms and 30 ms.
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
/// With the `serde` feature the times save as `fast` and `slow` and are read back through
/// [`new`](Self::new).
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
    /// Creates the pair of `fast` and `slow`.
    ///
    /// # Errors
    ///
    /// Returns [`TransientTimesError`] if `fast` is not shorter than `slow`.
    ///
    /// See [`TransientTimes`] for an example.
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

    /// Returns the fast time.
    ///
    /// The shorter it is, the shorter an attack it sees, and the more of a low note's ripple it
    /// follows.
    #[must_use]
    pub fn fast(&self) -> TransientTime {
        self.fast
    }

    /// Returns the slow time: the level an attack is compared with.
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

/// The settings of a [`TransientDetector`], fixed when it is built.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransientDetectorDesign {
    /// How far the fast envelope must stand above the slow one, and have risen.
    pub threshold: TransientThreshold,
    /// The times of the two envelopes.
    pub times: TransientTimes,
    /// The least time between two reported attacks, 0 or more.
    pub min_gap: Seconds,
}

impl Default for TransientDetectorDesign {
    /// A threshold of 0.05, the default times and a gap of 50 ms.
    fn default() -> Self {
        Self {
            threshold: TransientThreshold(Amplitude::new(0.05).expect("0.05 is an amplitude")),
            times: TransientTimes::default(),
            min_gap: Seconds::new(0.05),
        }
    }
}

/// Finds the sample where each note starts, in one channel.
///
/// Use it to cut a drum loop into hits, or to line events up with the beat. You give it samples one
/// at a time, and it returns the position of an attack once it is sure, a few frames after it
/// began. The position is that of the attack, not of the answer.
///
/// # Examples
///
/// Silence, then a step up at frame 1000:
///
/// ```
/// use tutti_dsp_dynamics::{TransientDetector, TransientDetectorDesign};
/// use tutti_units::{SampleRate, Samples};
///
/// let design = TransientDetectorDesign::default();
/// let mut detector = TransientDetector::<f64>::new(SampleRate::HZ_48000, &design).unwrap();
/// let mut found = Vec::new();
/// for n in 0..2_000 {
///     let x = if n < 1_000 { 0.0 } else { 0.5 };
///     found.extend(detector.push(x));
/// }
/// assert_eq!(found, [Samples::new(1_000)]);
/// ```
///
/// # How it decides
///
/// It follows the size of the signal with a fast envelope `f` and a slow one `s`. An attack is
/// found when both of these hold, with `T` the threshold:
///
/// ```text
/// f - s > T                         the fast envelope stands above the slow one
/// f - min(f over the last L) > T    and it rose by more than T in the lookback
/// ```
///
/// The *lookback* `L` is five fast time constants. The second condition keeps the wobble of a
/// steady tone from reading as new attacks. A slow swell is not an attack.
///
/// The position reported is the frame of the steepest rise in the lookback. After one attack, the
/// detector waits until `f - s` falls under `T / 2`, and reports no two closer than the minimum
/// gap. An attack inside the gap is dropped.
///
/// A NaN sample reads as quiet. There is no latency and no tail, since no signal passes through.
/// Only [`new`](Self::new) and cloning allocate.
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
    /// Creates a detector at `rate` with the settings of `controls`.
    ///
    /// It allocates, so do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] if the minimum gap is
    /// not finite or is negative.
    ///
    /// See [`TransientDetector`] for an example.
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

    /// Forgets everything, so the next sample is frame 0 again. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{TransientDetector, TransientDetectorDesign};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let design = TransientDetectorDesign::default();
    /// let mut detector = TransientDetector::<f64>::new(SampleRate::HZ_48000, &design).unwrap();
    /// for _ in 0..500 {
    ///     detector.push(0.0);
    /// }
    /// detector.reset();
    /// // The count starts again: 100 frames of silence, then a step.
    /// let found: Vec<Samples> = (0..1_000)
    ///     .filter_map(|n| detector.push(if n < 100 { 0.0 } else { 0.5 }))
    ///     .collect();
    /// assert_eq!(found, [Samples::new(100)]);
    /// ```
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

    /// Takes the next sample, and returns the position of an attack that this sample confirmed.
    ///
    /// The position counts frames from the first sample since the detector was built or
    /// [`reset`](Self::reset), and is at or before this sample. It does not allocate.
    ///
    /// See [`TransientDetector`] for an example.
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
