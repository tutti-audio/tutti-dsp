use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Gain, Hz, Real, SampleRate, Samples, Seconds, Tail};

/// The pitch and level of one kind of click.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClickTone {
    /// The frequency of the sine. One above half the sample rate is limited to it, and one that is
    /// negative, NaN or infinite stops the sine, which is silence.
    pub frequency: Hz,
    /// The peak of the sine. A NaN or infinite gain is silence.
    pub level: Gain,
}

/// What a [`Click`] plays: a tone for each [`ClickKind`] and the envelope the two share.
///
/// The envelope rises in a straight line over `attack`, stays at 1, falls in a straight line over
/// the last `release` of `length`, and is 0 from `length` on. An attack and a release that overlap
/// meet where their lines cross. A time that is negative, NaN or infinite is none, and a `length`
/// of none is no click.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClickControls {
    /// The tone of [`ClickKind::Accent`].
    pub accent: ClickTone,
    /// The tone of [`ClickKind::Normal`].
    pub normal: ClickTone,
    /// The time of the rise.
    pub attack: Seconds,
    /// The time of the fall, the last part of `length`.
    pub release: Seconds,
    /// The time of the whole click.
    pub length: Seconds,
}

impl ClickControls {
    /// A 30 ms click with a 1 ms attack and a 10 ms release: the accent at 1200 Hz and unity, the
    /// normal click at 1000 Hz and 0.7.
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

/// Which of the two clicks of a metronome to sound.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClickKind {
    /// The click of a bar's first beat.
    Accent,
    /// The click of any other beat.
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

/// A metronome's click: a short sine burst under a linear attack and release, in one of two tones,
/// started by [`trigger`](Self::trigger).
///
/// The click starts at the first frame produced after the trigger. To start one at a frame offset
/// within a block, process the frames before the offset, trigger, and process the rest. Its frame
/// `n` is `level * env(n / rate) * sin(2π f n / rate)`, with the envelope of [`ClickControls`], so
/// its first frame is 0 and it is exactly 0 from [`tail`](Self::tail) frames on.
///
/// The voice plays one click at a time. A trigger while a click sounds **retriggers**: the new
/// click replaces the old one from its first frame, and nothing of the old one is added to it.
///
/// Nothing allocates.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{Click, ClickControls, ClickKind};
/// use tutti_units::{SampleRate, Samples, Tail};
///
/// let mut click = Click::new(SampleRate::HZ_48000, ClickControls::DEFAULT);
/// assert_eq!(click.tail(), Tail::Finite(Samples::new(1_440)));
///
/// // An accent at frame 100 of a block of 512.
/// let mut block = [0.0f32; 512];
/// let (before, after) = block.split_at_mut(100);
/// click.process(before);
/// click.trigger(ClickKind::Accent);
/// click.process(after);
/// assert!(block[..=100].iter().all(|&y| y == 0.0));
/// assert!(block[101] > 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct Click {
    rate: SampleRate,
    controls: ClickControls,
    sounding: Option<Sounding>,
}

impl Click {
    /// A silent voice at `rate` that plays `controls`.
    #[must_use]
    pub const fn new(rate: SampleRate, controls: ClickControls) -> Self {
        Self {
            rate,
            controls,
            sounding: None,
        }
    }

    /// Takes `controls` from the next [`trigger`](Self::trigger). A click that is sounding finishes
    /// as it was triggered.
    pub fn retarget(&mut self, controls: &ClickControls) {
        self.controls = *controls;
    }

    /// Starts the click of `kind` at the next frame, replacing one that is sounding.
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

    /// How many frames a click sounds, counted from its trigger: the longer of the current
    /// controls' length and that of a click still sounding. Every frame after them is exactly 0.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let sounding = self.sounding.map_or(Samples::ZERO, |click| click.frames);
        let frames = self.length().get().max(sounding.get());
        if frames == 0 {
            Tail::None
        } else {
            Tail::Finite(Samples::new(frames))
        }
    }

    /// The next frame: of the sounding click, or 0.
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

    /// Writes the next `out.len()` frames to `out`, over its former contents.
    pub fn process<F: Real>(&mut self, out: &mut [F]) {
        for frame in out {
            *frame = self.tick();
        }
    }

    /// Passes `frames` frames without computing them, in constant time: what follows is what
    /// follows `frames` calls of [`tick`](Self::tick).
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

    /// Silences a sounding click. The controls stay.
    pub fn reset(&mut self) {
        self.sounding = None;
    }
}

#[cfg(test)]
mod tests;
