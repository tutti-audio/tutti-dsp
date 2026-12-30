use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Gain, Hz, Latency, Real, SampleRate, Samples, Seconds, Tail};

/// The pitch and loudness of one kind of click.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClickTone {
    /// The frequency of the sine.
    ///
    /// Above half the sample rate it is limited to that. A negative, NaN or infinite value gives
    /// silence.
    pub frequency: Hz,
    /// The peak of the sine, as a multiplier. NaN or infinite gives silence.
    pub level: Gain,
}

/// How a [`Click`] sounds: two tones, and the volume shape they share.
///
/// The volume rises in a straight line over `attack`, stays at 1, then falls in a straight line
/// over the last `release` of `length`. From `length` on it is 0. If the rise and the fall overlap,
/// they meet where the two lines cross.
///
/// A time that is negative, NaN or infinite counts as zero, and a `length` of zero is no click.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClickControls {
    /// The tone of [`ClickKind::Accent`].
    pub accent: ClickTone,
    /// The tone of [`ClickKind::Normal`].
    pub normal: ClickTone,
    /// How long the volume takes to rise.
    pub attack: Seconds,
    /// How long the fall takes. It is the last part of `length`.
    pub release: Seconds,
    /// How long the whole click lasts.
    pub length: Seconds,
}

impl ClickControls {
    /// A 30 ms click that rises in 1 ms and falls in 10 ms.
    ///
    /// The accent is at 1200 Hz and full level, the normal click at 1000 Hz and 0.7.
    pub const DEFAULT: Self = Self {
        accent: ClickTone {
            frequency: Hz::new(1_200.0),
            level: Gain::UNITY,
        },
        normal: ClickTone {
            frequency: Hz::new(1_000.0),
            level: Gain::new(0.7),
        },
        attack: Seconds::new(0.001),
        release: Seconds::new(0.01),
        length: Seconds::new(0.03),
    };
}

impl Default for ClickControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Which of a metronome's two clicks to play.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClickKind {
    /// The click of the first beat of a bar.
    Accent,
    /// The click of every other beat.
    Normal,
}

/// A time in seconds, or none for one that is negative, NaN or infinite.
fn seconds(time: Seconds) -> f64 {
    let time = time.get();
    if time.is_finite() && time > 0.0 {
        time
    } else {
        0.0
    }
}

/// The click that is sounding, designed from the controls at its trigger.
#[derive(Clone, Copy, Debug)]
struct Sounding {
    sine: Oscillator,
    step: OscillatorStep<f64>,
    level: f64,
    attack: f64,
    release: f64,
    length: f64,
    /// The frames the click lasts.
    frames: Samples,
    /// The frames of it already passed, below `frames`.
    position: usize,
}

/// A metronome's click: a short beep, in an accented or a normal tone.
///
/// Call [`trigger`](Self::trigger) on a beat; the click starts at the next sample you ask for. To
/// start it partway into a block, process up to that point, trigger, then process the rest.
///
/// One click sounds at a time. Triggering while one sounds replaces it from the first frame, and
/// nothing of the old one is mixed in.
///
/// For a metronome that follows a transport inside an audio graph, see `tutti-nodes-metronome`.
///
/// # Examples
///
/// An accent that starts at sample 100 of a block of 512:
///
/// ```
/// use tutti_dsp_synthesis::{Click, ClickControls, ClickKind};
/// use tutti_units::{SampleRate, Samples, Tail};
///
/// let mut click = Click::new(SampleRate::HZ_48000, ClickControls::DEFAULT);
/// // 30 ms at 48 kHz.
/// assert_eq!(click.tail(tutti_units::Db::new(-60.0)), Tail::Finite(Samples::new(1_440)));
///
/// let mut block = [0.0f32; 512];
/// let (before, after) = block.split_at_mut(100);
/// click.process(before);
/// click.trigger(ClickKind::Accent);
/// click.process(after);
/// assert!(block[..=100].iter().all(|&y| y == 0.0)); // the beep's first sample is 0
/// assert!(block[101] > 0.0);
/// ```
///
/// # Algorithm
///
/// Frame `n` is `level * env(n / rate) * sin(2π f n / rate)`, with the shape of [`ClickControls`].
/// It is exactly 0 from [`tail`](Self::tail) frames on. Nothing allocates.
#[derive(Clone, Debug)]
pub struct Click {
    rate: SampleRate,
    controls: ClickControls,
    sounding: Option<Sounding>,
}

impl Click {
    /// Creates a silent click player at `rate`.
    ///
    /// See [`Click`] for an example.
    #[must_use]
    pub const fn new(rate: SampleRate, controls: ClickControls) -> Self {
        Self {
            rate,
            controls,
            sounding: None,
        }
    }

    /// Sets the settings used from the next [`trigger`](Self::trigger).
    ///
    /// A click that is already sounding finishes as it started.
    ///
    /// See [`Click`] for an example of the settings in use.
    pub fn retarget(&mut self, controls: &ClickControls) {
        self.controls = *controls;
    }

    /// Starts a click of `kind` at the next frame, replacing one that is sounding.
    ///
    /// See [`Click`] for an example.
    pub fn trigger(&mut self, kind: ClickKind) {
        let tone = match kind {
            ClickKind::Accent => self.controls.accent,
            ClickKind::Normal => self.controls.normal,
        };
        let level = tone.level.get();
        let frames = self.length();
        self.sounding = (!frames.is_zero()).then(|| Sounding {
            sine: Oscillator::new(OscillatorWave::Sine),
            step: OscillatorStep::new(tone.frequency, self.rate),
            level: if level.is_finite() { level } else { 0.0 },
            attack: seconds(self.controls.attack),
            release: seconds(self.controls.release),
            length: seconds(self.controls.length),
            frames,
            position: 0,
        });
    }

    /// The frames of a click of the current controls.
    fn length(&self) -> Samples {
        self.controls.length.to_samples_ceil(self.rate)
    }

    /// Returns how many frames a click sounds, counted from its trigger.
    ///
    /// It is the longer of the length in the current settings and that of a click still sounding.
    /// Every frame after it is exactly 0.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        let sounding = self.sounding.map_or(Samples::ZERO, |click| click.frames);
        let frames = self.length().get().max(sounding.get());
        if frames == 0 {
            Tail::None
        } else {
            Tail::Finite(Samples::new(frames))
        }
    }

    /// Returns the next sample: of the sounding click, or 0.
    #[inline]
    pub fn tick<F: Real>(&mut self) -> F {
        F::from_design(self.next())
    }

    fn next(&mut self) -> f64 {
        let Some(click) = &mut self.sounding else {
            return 0.0;
        };
        let time = click.position as f64 / self.rate.get();
        let left = click.length - time;
        let rise = if time < click.attack {
            time / click.attack
        } else {
            1.0
        };
        let fall = if left < click.release {
            left / click.release
        } else {
            1.0
        };
        let y = click.sine.tick(click.step) * rise.min(fall) * click.level;
        click.position += 1;
        if click.position >= click.frames.get() {
            self.sounding = None;
        }
        y
    }

    /// Fills `out` with the next samples, replacing what was in it.
    ///
    /// See [`Click`] for an example.
    pub fn process<F: Real>(&mut self, out: &mut [F]) {
        for frame in out {
            *frame = self.tick();
        }
    }

    /// Skips `frames` frames without computing them.
    ///
    /// What follows is what would follow that many calls of [`tick`](Self::tick). It takes the same
    /// time for any count.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{Click, ClickControls, ClickKind};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut played = Click::new(SampleRate::HZ_48000, ClickControls::DEFAULT);
    /// played.trigger(ClickKind::Normal);
    /// let mut skipped = played.clone();
    /// for _ in 0..100 {
    ///     played.tick::<f32>();
    /// }
    /// skipped.advance(Samples::new(100));
    /// assert_eq!(skipped.tick::<f32>(), played.tick::<f32>());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let Some(click) = &mut self.sounding else {
            return;
        };
        click.position = click.position.saturating_add(frames.get());
        if click.position >= click.frames.get() {
            self.sounding = None;
        } else {
            click.sine.advance(click.step, frames);
        }
    }

    /// Silences a sounding click. The settings stay.
    pub fn reset(&mut self) {
        self.sounding = None;
    }
}

impl StatefulProcessor for Click {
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
        self.sounding.is_none()
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
