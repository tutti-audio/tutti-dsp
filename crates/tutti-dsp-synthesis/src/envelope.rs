use tutti_buffers::BlockMismatch;
use tutti_dsp_interpolation::{Law, Modulation, Offset};
use tutti_units::{Amplitude, Db, Normalized, Real, SampleRate, SampleSpan, Samples, Seconds};

/// The frames under which a time is none: one that short has no frame to reach its end in, and a
/// slope over it would not be finite.
const NO_FRAME: f64 = 1e-12;

/// `time` at `rate` as a count of frames, exactly and so possibly fractional; a negative or
/// non-finite time is none.
pub(crate) fn exact_frames(time: Seconds, rate: SampleRate) -> f64 {
    SampleSpan::from_seconds(time, rate).map_or(0.0, SampleSpan::get)
}

/// A relative tolerance on a leg's length: a leg whose elapsed frames are within it of its
/// length has ended, so a rounding error in a product never costs a frame.
pub(crate) const END_TOLERANCE: f64 = 1e-12;

/// The frames a rewritten stage takes over the whole scale at the least, and the time a sustain
/// level moves to a new one: 5 ms.
pub(crate) const GLIDE: Seconds = Seconds::new(0.005);

/// A gate or a trigger frame at or above this is high, and one below it is low.
const THRESHOLD: f64 = 0.5;

/// The shape of a decay or a release: a [`Law`] in amplitude (a straight line, or a curve), or a
/// straight line in decibels.
///
/// # Serde
///
/// With the `serde` feature a curve saves as `{"Amplitude": law}` or `{"Db": depth}` and is read
/// back through [`shaped`](Self::shaped) and [`db_linear`](Self::db_linear), so a depth that is not
/// finite and above zero is refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeCurve {
    shape: Shape,
}

/// What an [`EnvelopeCurve`] holds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// The level moves from its start to its end along the law, in amplitude.
    Amplitude(Law),
    /// The level falls this many decibels over the whole scale, in a straight line in decibels.
    Db(Db),
}

impl EnvelopeCurve {
    /// A straight line in amplitude.
    pub const LINEAR: Self = Self::shaped(Law::Linear);

    /// The level moves from the stage's start to its end along `law` in amplitude: the law shapes
    /// the way, never the end level. [`Law::Linear`] is [`LINEAR`](Self::LINEAR).
    ///
    /// At [`EnvelopePace::Stage`] the law runs whole between the two levels, over the stage's
    /// time. At [`EnvelopePace::FullScale`] the law is that of the fall over the whole scale,
    /// `1 - g(t / time)`, and a shorter fall is the part of it between its two levels, taking the
    /// time of that part.
    #[must_use]
    pub const fn shaped(law: Law) -> Self {
        Self {
            shape: Shape::Amplitude(law),
        }
    }

    /// A straight line in decibels: the level falls `depth` over the stage time. `None` for a
    /// depth that is not finite and above zero, which is no fall.
    #[must_use]
    pub const fn db_linear(depth: Db) -> Option<Self> {
        if depth.get().is_finite() && depth.get() > 0.0 {
            Some(Self {
                shape: Shape::Db(depth),
            })
        } else {
            None
        }
    }
}

/// The saved form of an [`EnvelopeCurve`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "EnvelopeCurve")]
enum EnvelopeCurveForm {
    Amplitude(Law),
    Db(Db),
}

#[cfg(feature = "serde")]
impl serde::Serialize for EnvelopeCurve {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.shape {
            Shape::Amplitude(law) => EnvelopeCurveForm::Amplitude(law),
            Shape::Db(depth) => EnvelopeCurveForm::Db(depth),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for EnvelopeCurve {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match EnvelopeCurveForm::deserialize(deserializer)? {
            EnvelopeCurveForm::Amplitude(law) => Ok(Self::shaped(law)),
            EnvelopeCurveForm::Db(depth) => Self::db_linear(depth).ok_or_else(|| {
                serde::de::Error::custom("a decibel fall has a depth that is finite and above zero")
            }),
        }
    }
}

/// What a decay or release time measures.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EnvelopePace {
    /// The time of a fall over the whole scale; a shorter fall takes the time that fall spends
    /// between its two levels, which for a straight line is proportionally less.
    FullScale,
    /// The time the stage takes, from any start level to its end level.
    Stage,
}

/// The stages of an envelope, in units: the control-side description
/// [`EnvelopeDesign::new`] turns into frames.
///
/// # Serde
///
/// With the `serde` feature the stages save as their times, levels, curves and paces. The
/// [`EnvelopeDesign`] they turn into at a rate is not saved: it is made again with
/// [`EnvelopeDesign::new`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeStages {
    delay: Seconds,
    attack: Seconds,
    hold: Seconds,
    decay: Seconds,
    sustain: Normalized,
    release: Seconds,
    attack_curve: Law,
    decay_curve: EnvelopeCurve,
    release_curve: EnvelopeCurve,
    start: Normalized,
    decay_pace: EnvelopePace,
    release_pace: EnvelopePace,
}

impl EnvelopeStages {
    /// Creates the stages of an ADSR envelope: the `attack` and `decay` times, the `sustain` level
    /// (a fraction of the peak, 0 to 1) and the `release` time.
    ///
    /// There is no delay and no hold, the attack starts from silence, the attack, decay and release
    /// are straight lines in amplitude, and decay and release times measure a fall across the whole
    /// scale ([`EnvelopePace::FullScale`]). The other methods change those.
    #[must_use]
    pub const fn new(
        attack: Seconds,
        decay: Seconds,
        sustain: Normalized,
        release: Seconds,
    ) -> Self {
        Self {
            delay: Seconds::new(0.0),
            attack,
            hold: Seconds::new(0.0),
            decay,
            sustain,
            release,
            attack_curve: Law::Linear,
            decay_curve: EnvelopeCurve::LINEAR,
            release_curve: EnvelopeCurve::LINEAR,
            start: Normalized::MIN,
            decay_pace: EnvelopePace::FullScale,
            release_pace: EnvelopePace::FullScale,
        }
    }

    /// Silence for `delay` before the attack.
    #[must_use]
    pub const fn with_delay(mut self, delay: Seconds) -> Self {
        self.delay = delay;
        self
    }

    /// Unity for `hold` between the attack and the decay.
    #[must_use]
    pub const fn with_hold(mut self, hold: Seconds) -> Self {
        self.hold = hold;
        self
    }

    /// The attack's [`Law`]: the level rises from where it starts to unity along it, in the
    /// attack's time. A decibel line cannot rise from silence, so an attack takes a law only.
    #[must_use]
    pub const fn with_attack_curve(mut self, law: Law) -> Self {
        self.attack_curve = law;
        self
    }

    /// The decay's curve.
    #[must_use]
    pub const fn with_decay_curve(mut self, curve: EnvelopeCurve) -> Self {
        self.decay_curve = curve;
        self
    }

    /// The release's curve.
    #[must_use]
    pub const fn with_release_curve(mut self, curve: EnvelopeCurve) -> Self {
        self.release_curve = curve;
        self
    }

    /// The level an attack from silence starts at, a fraction of the peak. It rises from there to
    /// unity over the whole attack time, so at 1 the level stays at unity for the attack time.
    #[must_use]
    pub const fn with_start(mut self, start: Normalized) -> Self {
        self.start = start;
        self
    }

    /// What the decay time measures.
    #[must_use]
    pub const fn with_decay_pace(mut self, pace: EnvelopePace) -> Self {
        self.decay_pace = pace;
        self
    }

    /// What the release time measures.
    #[must_use]
    pub const fn with_release_pace(mut self, pace: EnvelopePace) -> Self {
        self.release_pace = pace;
        self
    }
}

/// Where an envelope is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EnvelopeStage {
    /// Silence before the attack.
    Delay,
    /// The rise to unity.
    Attack,
    /// Unity, for the hold time.
    Hold,
    /// The fall from unity to the sustain level.
    Decay,
    /// The sustain level, until the release.
    Sustain,
    /// The fall to silence.
    Release,
    /// Silence after the release.
    Idle,
}

impl EnvelopeStage {
    /// The stage after this one when its leg ends; the sustain and the idle stage have none
    /// and stay.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Delay => Self::Attack,
            Self::Attack => Self::Hold,
            Self::Hold => Self::Decay,
            Self::Decay => Self::Sustain,
            Self::Release => Self::Idle,
            Self::Sustain => Self::Sustain,
            Self::Idle => Self::Idle,
        }
    }
}

/// How a leg's level moves from one frame to the next, in `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Motion {
    Constant,
    /// `level += per_frame`.
    Linear {
        per_frame: f64,
    },
    /// `level *= exp(ln_per_frame)`.
    DbLinear {
        ln_per_frame: f64,
    },
    /// `level = start + (end - start) * law(elapsed / frames)`: the law is read at a progress, so a
    /// frame costs one evaluation of it.
    Curved {
        law: Law,
        per_frame: f64,
    },
    /// `level = 1 - law(at + elapsed * per_frame)`: the part of a whole-scale fall from the
    /// progress `at` to `last`.
    Fall {
        law: Law,
        per_frame: f64,
        at: f64,
        last: f64,
    },
}

/// One frame's move of a leg's level in the float `F`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnvelopeStep<F> {
    /// The level stays.
    Constant,
    /// The level gains this each frame.
    Add(F),
    /// The level is multiplied by this each frame.
    Mul(F),
    /// The level is read from a progress that starts at `progress`, gains `per_frame` each frame
    /// and ends the leg at `last`: `start + (end - start) * law.eval_in(progress)`. A bank keeps
    /// the progress where the other steps keep the level.
    ///
    /// `progress` is 0 and `last` 1 except in a fall at [`EnvelopePace::FullScale`], which runs
    /// the part of the whole-scale curve between its two levels.
    Curve {
        /// The shape between the two levels.
        law: Law,
        /// The level at progress 0.
        start: F,
        /// The level at progress 1.
        end: F,
        /// The progress the leg begins at.
        progress: F,
        /// The progress the leg ends at.
        last: F,
        /// The progress one frame adds.
        per_frame: F,
    },
}

/// What one stage does from its start: the level it starts at and ends at, how many frames it
/// lasts, and the motion between.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeLeg {
    stage: EnvelopeStage,
    start: f64,
    end: f64,
    motion: Motion,
    frames: f64,
}

impl EnvelopeLeg {
    fn hold(stage: EnvelopeStage, level: f64, frames: f64) -> Self {
        Self {
            stage,
            start: level,
            end: level,
            motion: Motion::Constant,
            frames,
        }
    }

    /// The stage the leg is.
    #[must_use]
    pub const fn stage(&self) -> EnvelopeStage {
        self.stage
    }

    /// The level the leg starts at.
    #[must_use]
    pub fn start_level(&self) -> Amplitude {
        Amplitude::clamped(self.start)
    }

    /// The level the leg ends at, and the next leg starts from.
    #[must_use]
    pub fn end_level(&self) -> Amplitude {
        Amplitude::clamped(self.end)
    }

    /// The time the leg lasts at `rate`; a sustain or an idle leg never ends.
    #[must_use]
    pub fn duration(&self, rate: SampleRate) -> Seconds {
        Seconds::new(self.frames / rate.get())
    }

    /// Whether `elapsed` frames end the leg.
    fn is_ended_by(&self, elapsed: f64) -> bool {
        elapsed >= self.frames * (1.0 - END_TOLERANCE)
    }

    /// Whether the level rises over the leg.
    #[must_use]
    pub fn is_rising(&self) -> bool {
        self.end > self.start
    }

    /// Whether the level falls over the leg.
    #[must_use]
    pub fn is_falling(&self) -> bool {
        self.end < self.start
    }

    /// The level `elapsed` frames into the leg, in closed form; the leg's end level from
    /// its last frame on.
    #[must_use]
    pub fn level_at(&self, elapsed: Samples) -> Amplitude {
        Amplitude::clamped(self.level_after(elapsed.get() as f64))
    }

    fn level_after(&self, elapsed: f64) -> f64 {
        if self.is_ended_by(elapsed) {
            return self.end;
        }
        match self.motion {
            Motion::Constant => self.start,
            Motion::Linear { per_frame } => self.start + per_frame * elapsed,
            Motion::DbLinear { ln_per_frame } => self.start * Real::exp(ln_per_frame * elapsed),
            Motion::Curved { law, per_frame } => {
                self.start + (self.end - self.start) * law.eval_in(elapsed * per_frame)
            }
            // The first frame is the level the leg was entered at, to the bit.
            Motion::Fall { .. } if elapsed == 0.0 => self.start,
            Motion::Fall {
                law, per_frame, at, ..
            } => 1.0 - law.eval_in(at + elapsed * per_frame),
        }
    }

    /// The leg with `part` of its frames, to the same levels.
    fn shortened(mut self, part: f64) -> Self {
        self.frames *= part;
        match &mut self.motion {
            Motion::Constant => {}
            Motion::Linear { per_frame } => *per_frame /= part,
            Motion::DbLinear { ln_per_frame } => *ln_per_frame /= part,
            Motion::Curved { per_frame, .. } | Motion::Fall { per_frame, .. } => *per_frame /= part,
        }
        self
    }

    /// The law as one per-frame move in the float `F`, designed in `f64` and crossed once.
    #[must_use]
    pub fn step<F: Real>(&self) -> EnvelopeStep<F> {
        match self.motion {
            Motion::Constant => EnvelopeStep::Constant,
            Motion::Linear { per_frame } => EnvelopeStep::Add(F::from_design(per_frame)),
            Motion::DbLinear { ln_per_frame } => {
                EnvelopeStep::Mul(F::from_design(Real::exp(ln_per_frame)))
            }
            Motion::Curved { law, per_frame } => EnvelopeStep::Curve {
                law,
                start: F::from_design(self.start),
                end: F::from_design(self.end),
                progress: F::ZERO,
                last: F::ONE,
                per_frame: F::from_design(per_frame),
            },
            Motion::Fall {
                law,
                per_frame,
                at,
                last,
            } => EnvelopeStep::Curve {
                law,
                start: F::ONE,
                end: F::ZERO,
                progress: F::from_design(at),
                last: F::from_design(last),
                per_frame: F::from_design(per_frame),
            },
        }
    }
}

/// A decay or release resolved to frames: its curve and the frames a full-scale fall takes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fall {
    /// Frames of a fall over the whole scale.
    frames: f64,
    /// The decibels of the whole scale, or `None` for a law in amplitude.
    depth: Option<Db>,
    /// The law of an amplitude fall; unused with a `depth`.
    law: Law,
    /// What the time measures.
    pace: EnvelopePace,
}

impl Fall {
    fn new(time: Seconds, curve: EnvelopeCurve, pace: EnvelopePace, rate: SampleRate) -> Self {
        let (depth, law) = match curve.shape {
            Shape::Amplitude(law) => (None, law),
            Shape::Db(depth) => (Some(depth), Law::Linear),
        };
        Self {
            frames: exact_frames(time, rate),
            depth,
            law,
            pace,
        }
    }

    /// The lowest level the fall reaches: silence, or `depth` below unity.
    fn floor(&self) -> f64 {
        self.depth
            .map_or(0.0, |depth| Db::new(-depth.get()).to_amplitude().get())
    }

    /// The leg of `stage` from `from` down to `to`, where `to` is at or above the floor.
    fn leg(&self, stage: EnvelopeStage, from: f64, to: f64) -> EnvelopeLeg {
        let hold = |level| EnvelopeLeg::hold(stage, level, 0.0);
        let (span, whole) = match self.depth {
            None => (from - to, 1.0),
            Some(depth) => {
                if depth.get() == 0.0 || to <= 0.0 {
                    return hold(to);
                }
                (Real::ln(from / to), depth.nepers())
            }
        };
        if span <= 0.0 || self.frames < NO_FRAME {
            return hold(to);
        }
        // A curve at the full-scale pace is the part of the whole-scale fall between the two
        // levels, so its time is that part's and not the share of the scale a line would take.
        if self.depth.is_none() && self.law != Law::Linear && self.pace == EnvelopePace::FullScale {
            let at = self.law.inverse_in(1.0 - from);
            let last = self.law.inverse_in(1.0 - to);
            let frames = (last - at) * self.frames;
            if frames < NO_FRAME {
                return hold(to);
            }
            return EnvelopeLeg {
                stage,
                start: from,
                end: to,
                motion: Motion::Fall {
                    law: self.law,
                    per_frame: 1.0 / self.frames,
                    at,
                    last,
                },
                frames,
            };
        }
        let (frames, per_frame) = match self.pace {
            EnvelopePace::FullScale => (span / whole * self.frames, whole / self.frames),
            EnvelopePace::Stage => (self.frames, span / self.frames),
        };
        let motion = match (self.depth, self.law) {
            (None, Law::Linear) => Motion::Linear {
                per_frame: -per_frame,
            },
            (None, law) => Motion::Curved {
                law,
                per_frame: 1.0 / frames,
            },
            (Some(_), _) => Motion::DbLinear {
                ln_per_frame: -per_frame,
            },
        };
        EnvelopeLeg {
            stage,
            start: from,
            end: to,
            motion,
            frames,
        }
    }
}

/// The stages of an envelope at a sample rate, in frames and `f64` levels: the one place the
/// timing and the curves are decided.
///
/// One design of stage timing and curves is read by a per-chunk runner ([`Envelope`]) and, as
/// per-frame increments, by a bank of voices that keeps its own levels.
///
/// The envelope is a separate generator from the table it shapes, as in Julius O. Smith, *Spectral
/// Audio Signal Processing*, "Wavetable Synthesis"; the stages are the delay, attack, hold, decay,
/// sustain and release of a synthesizer's envelope generator.
///
/// # Stages
///
/// An envelope is delay, attack, hold, decay, sustain and release ([`EnvelopeStage`]), then
/// idle. The delay holds silence, the attack rises to unity (from the start level of
/// [`EnvelopeStages::with_start`], where it starts from silence), the hold stays at unity, the
/// decay falls from unity to the sustain level, the sustain holds, and the release falls to
/// silence from wherever the level is when the key goes up. A retrigger attacks from the
/// current level.
///
/// # Curves and time
///
/// The attack is a straight line in amplitude, or any [`Law`]
/// ([`EnvelopeStages::with_attack_curve`]). A decay and a release are a [`Law`] in amplitude
/// ([`EnvelopeCurve::LINEAR`], [`EnvelopeCurve::shaped`]) or a straight line in decibels
/// ([`EnvelopeCurve::db_linear`]), which falls a stated depth over the time and is the
/// exponential of a constant rate. A law changes the way between a stage's levels, never its end
/// levels. It changes a stage's frames only in a fall at the full-scale pace, where the law is
/// that of the whole-scale fall (below). A dB-linear fall ends at its floor, `depth` below unity,
/// and the level then goes to the stage's own level: silence after a release.
///
/// [`EnvelopePace`] says what a decay or release time means, each with its own
/// ([`EnvelopeStages::with_decay_pace`], [`EnvelopeStages::with_release_pace`]). At
/// [`FullScale`](EnvelopePace::FullScale) the time is what a fall over the whole scale takes
/// (unity to silence, or `depth` dB), so a fall from a lower level, or to a sustain level,
/// takes less. For a straight line in amplitude or in decibels it takes proportionally less. For
/// a curved [`Law`] `g` the fall over the whole scale is `1 - g(t / time)`, and a fall between
/// two levels is the part of that curve between them: it begins where the curve reads its start
/// level, ends where the curve reads its end level and takes that part's share of the time.
/// Where the curve is flat or jumps ([`Law::Hold`]), the fall begins and ends at the first
/// progress at or below each level. At [`Stage`](EnvelopePace::Stage) the stage takes the time,
/// whatever level it starts from and ends at. An attack is at the full-scale pace of the way
/// from the start level to unity, so a retrigger from above the start level takes less than the
/// attack time; an attack from the start level or below it takes all of it.
///
/// A time is kept exactly, as a count of frames that may be fractional: a stage ends where its
/// time ends, between two frames if need be, and the next begins from there. A stage of zero
/// time takes none: the level goes to the stage's end at once, whatever the curve, and the next
/// stage begins.
///
/// # One law, two readers
///
/// [`EnvelopeDesign`] is designed once, in `f64`. [`EnvelopeDesign::enter`] gives the
/// [`EnvelopeLeg`] a stage runs: its start and end levels, its length in frames, and its motion.
/// [`EnvelopeLeg::level_at`] is the closed form of the level at an elapsed frame count, and
/// [`EnvelopeLeg::step`] is the same motion as one per-frame increment in the float `F`, crossed
/// once; a straight line and a dB line keep their recurrences (an add, a multiply) and a
/// curved [`Law`] is read at a progress that gains a step a frame. A recurrence accumulates the
/// float's rounding, so its levels are the closed form's only within that. [`Envelope`] reads the
/// closed form at a whole count of frames, so a caller that reads a chunk at a time and one that
/// reads every frame see the same levels, bit for bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeDesign {
    rate: SampleRate,
    delay: f64,
    attack: f64,
    attack_law: Law,
    hold: f64,
    decay: Fall,
    release: Fall,
    sustain: f64,
    /// The level an attack from silence starts at.
    start: f64,
    /// The longest release `with_release_within` allows, in frames, which no offset passes.
    release_cap: f64,
}

impl EnvelopeDesign {
    /// The stages at `rate`.
    #[must_use]
    pub fn new(stages: &EnvelopeStages, rate: SampleRate) -> Self {
        Self {
            rate,
            delay: exact_frames(stages.delay, rate),
            attack: exact_frames(stages.attack, rate),
            attack_law: stages.attack_curve,
            hold: exact_frames(stages.hold, rate),
            decay: Fall::new(stages.decay, stages.decay_curve, stages.decay_pace, rate),
            release: Fall::new(
                stages.release,
                stages.release_curve,
                stages.release_pace,
                rate,
            ),
            sustain: stages.sustain.get(),
            start: stages.start.get(),
            release_cap: f64::INFINITY,
        }
    }

    /// This design with its release no longer than `time`: a release already shorter is
    /// kept, so it never slows a fall.
    #[must_use]
    pub fn with_release_within(mut self, time: Seconds) -> Self {
        self.release_cap = self.release_cap.min(exact_frames(time, self.rate));
        self.release.frames = self.release.frames.min(self.release_cap);
        self
    }

    /// The leg `stage` runs when entered at `level` (a level within `0..=1`): a stage that
    /// lasts no frame is passed over, so the leg returned is the first that lasts one. The
    /// level is read by the attack and the release, which start from it, and by no other
    /// stage.
    #[must_use]
    pub fn enter(&self, mut stage: EnvelopeStage, level: Amplitude) -> EnvelopeLeg {
        let level = level.get().clamp(0.0, 1.0);
        loop {
            let leg = match stage {
                EnvelopeStage::Delay => EnvelopeLeg::hold(stage, 0.0, self.delay),
                EnvelopeStage::Attack => {
                    self.attack_leg(if level == 0.0 { self.start } else { level })
                }
                EnvelopeStage::Hold => EnvelopeLeg::hold(stage, 1.0, self.hold),
                EnvelopeStage::Decay => self.decay_leg(),
                EnvelopeStage::Sustain => EnvelopeLeg::hold(stage, self.sustain, f64::INFINITY),
                EnvelopeStage::Release => self.release_leg(level),
                EnvelopeStage::Idle => EnvelopeLeg::hold(stage, 0.0, f64::INFINITY),
            };
            if leg.frames > 0.0 {
                return leg;
            }
            stage = stage.next();
        }
    }

    fn glide_frames(&self) -> f64 {
        exact_frames(GLIDE, self.rate)
    }

    /// The level the decay ends at: the sustain level, or the floor of a decibel fall above it.
    fn decay_end(&self) -> f64 {
        self.sustain.max(self.decay.floor())
    }

    /// The design with the offsets of `by` on its times and its sustain level. An offset of 0
    /// leaves a value as it is, bit for bit.
    fn offset_by(mut self, by: &Offsets) -> Self {
        let rate = self.rate.get();
        let to = self.rate;
        let time = |frames: &mut f64, (law, offset): (Offset, f64)| {
            if offset != 0.0 {
                let seconds = law.apply(*frames / rate, offset);
                *frames = exact_frames(Seconds::new(seconds.max(0.0)), to);
            }
        };
        time(&mut self.attack, by.attack);
        time(&mut self.decay.frames, by.decay);
        time(&mut self.release.frames, by.release);
        self.release.frames = self.release.frames.min(self.release_cap);
        let (law, offset) = by.sustain;
        if offset != 0.0 {
            self.sustain = law.apply(self.sustain, offset).clamp(0.0, 1.0);
        }
        self
    }

    /// The leg of `stage` (an attack, a decay or a release) started at `from`. It lasts no frame
    /// where there is nothing left to move.
    fn moving_leg(&self, stage: EnvelopeStage, from: f64) -> EnvelopeLeg {
        match stage {
            EnvelopeStage::Attack => self.attack_leg(from),
            EnvelopeStage::Release => self.release_leg(from),
            _ => {
                let to = self.decay_end();
                if from <= to {
                    EnvelopeLeg::hold(EnvelopeStage::Decay, to, 0.0)
                } else {
                    self.decay.leg(EnvelopeStage::Decay, from, to)
                }
            }
        }
    }

    fn attack_leg(&self, from: f64) -> EnvelopeLeg {
        let span = 1.0 - from;
        // A rise from the start level or below it takes the whole time; one from above it takes
        // its share of the way from the start level to unity.
        let from_start = from <= self.start;
        let frames = if from_start {
            self.attack
        } else {
            span / (1.0 - self.start) * self.attack
        };
        if self.attack < NO_FRAME || (span <= 0.0 && !from_start) {
            return EnvelopeLeg::hold(EnvelopeStage::Attack, 1.0, 0.0);
        }
        EnvelopeLeg {
            stage: EnvelopeStage::Attack,
            start: from,
            end: 1.0,
            motion: match self.attack_law {
                Law::Linear => Motion::Linear {
                    per_frame: if from_start {
                        span / self.attack
                    } else {
                        (1.0 - self.start) / self.attack
                    },
                },
                law => Motion::Curved {
                    law,
                    per_frame: 1.0 / frames,
                },
            },
            frames,
        }
    }

    fn decay_leg(&self) -> EnvelopeLeg {
        let to = self.sustain.max(self.decay.floor());
        let leg = self.decay.leg(EnvelopeStage::Decay, 1.0, to);
        if leg.frames == 0.0 {
            return EnvelopeLeg::hold(EnvelopeStage::Decay, self.sustain, 0.0);
        }
        leg
    }

    fn release_leg(&self, from: f64) -> EnvelopeLeg {
        let to = self.release.floor();
        if from <= to {
            return EnvelopeLeg::hold(EnvelopeStage::Release, 0.0, 0.0);
        }
        self.release.leg(EnvelopeStage::Release, from, to)
    }
}

/// A straight line from `from` to `to` over `frames`, as a leg of `stage`.
fn glide(stage: EnvelopeStage, from: f64, to: f64, frames: f64) -> EnvelopeLeg {
    EnvelopeLeg {
        stage,
        start: from,
        end: to,
        motion: Motion::Linear {
            per_frame: (to - from) / frames,
        },
        frames,
    }
}

/// The signals of [`Envelope::process`]: a gate, a trigger and an offset of each stage control,
/// one value per frame. Every one is required; a signal of zeros is a gate that is low, a trigger
/// that never fires and an offset that moves nothing.
#[derive(Clone, Copy, Debug)]
pub struct EnvelopeSignals<'a, F> {
    /// High at 0.5 and above, low below it; a NaN keeps the state of the frame before. It is low
    /// before the first frame.
    pub gate: &'a [F],
    /// Read like the gate. Its rising edge while the gate is high retriggers.
    pub trigger: &'a [F],
    /// The offset of the attack time, in seconds ([`Offset::Linear`]) or in octaves of it.
    pub attack: Modulation<'a, F>,
    /// The offset of the decay time, as the attack's.
    pub decay: Modulation<'a, F>,
    /// The offset of the sustain level; the sum is clamped to 0 to 1.
    pub sustain: Modulation<'a, F>,
    /// The offset of the release time, as the attack's.
    pub release: Modulation<'a, F>,
}

/// The offsets of one frame, each with its law.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Offsets {
    attack: (Offset, f64),
    decay: (Offset, f64),
    sustain: (Offset, f64),
    release: (Offset, f64),
}

impl Offsets {
    const NONE: Self = Self {
        attack: (Offset::Linear, 0.0),
        decay: (Offset::Linear, 0.0),
        sustain: (Offset::Linear, 0.0),
        release: (Offset::Linear, 0.0),
    };

    /// The offsets of frame `i`. An offset that is not finite, or 0, is [`NONE`](Self::NONE)'s.
    fn read<F: Real>(signals: &EnvelopeSignals<'_, F>, i: usize) -> Self {
        let one = |signal: &Modulation<'_, F>| {
            let offset = signal.offset(i);
            if offset == 0.0 || !offset.is_finite() {
                (Offset::Linear, 0.0)
            } else {
                (signal.law, offset)
            }
        };
        Self {
            attack: one(&signals.attack),
            decay: one(&signals.decay),
            sustain: one(&signals.sustain),
            release: one(&signals.release),
        }
    }
}

/// What moved the design a running stage is rewritten for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    /// A new design: the level never jumps.
    Retarget,
    /// A per-frame offset, which is not smoothed: the level follows its sustain level.
    Signal,
}

/// `x` read as high or low, keeping `high` where it is not a number.
fn is_high<F: Real>(x: F, high: bool) -> bool {
    let x: f64 = x.into();
    if x.is_nan() { high } else { x >= THRESHOLD }
}

/// An envelope read a chunk at a time: the stage machine over an [`EnvelopeDesign`].
///
/// The level is the closed form of the frames elapsed in the current leg, and the frames are
/// counted whole, so any chunking of the same frames reads the same stage and level, bit for bit.
///
/// # Two ways to run it
///
/// [`process`](Self::process) renders one level per frame from a gate and a trigger signal and an
/// offset signal for each stage control ([`EnvelopeSignals`]). A control side that keeps the gate
/// itself calls [`start`](Self::start), [`retrigger`](Self::retrigger) and
/// [`release`](Self::release) (and [`recapture`](Self::recapture), for a damper pedal) and reads
/// [`level`](Self::level) between calls of [`advance`](Self::advance).
///
/// # A design that changes while a stage runs
///
/// [`retarget`](Self::retarget) takes a new design at any frame, and the level does not jump. The
/// stage that runs is rewritten only when a value it reads changes; a stage yet to come takes the
/// new values when it is entered, so a zero time there is still a stage that takes no frame.
///
/// - **Delay and hold** keep the frames already passed: the stage ends once the new time has.
/// - **Attack, decay and release**, when only their time changes, keep the fraction of the way
///   they are along. When the curve or the end level changes they run on from the current level:
///   at the full-scale pace over the frames of the new slope, at the stage pace over the fraction
///   of the new time that was left.
/// - **Sustain** moves to a new level in a straight line over 5 ms, and so does a decay whose new
///   sustain level is at or above the level it has reached.
/// - A rewritten stage never moves faster than the whole scale in 5 ms, unless it was already on
///   its way to end sooner.
///
/// An offset signal of [`process`](Self::process) is read every frame and rewrites the stage the
/// same way, except that the signal is not smoothed: in the sustain stage a level at rest is the
/// design's plus the offset at once, and a glide or a decay keeps its start and the fraction of
/// the way it is along while the offset moves its end.
#[derive(Clone, Debug)]
pub struct Envelope {
    /// The design as last given.
    base: EnvelopeDesign,
    /// `base` with the offsets of the last frame: what the stages run.
    design: EnvelopeDesign,
    offsets: Offsets,
    gate: bool,
    trigger: bool,
    leg: EnvelopeLeg,
    /// How far into the leg its first frame is: a leg's length may be fractional, so the one
    /// before it can end between two frames.
    lead: f64,
    /// The whole frames since that first one.
    count: u64,
}

impl Envelope {
    /// An idle envelope on `design`.
    #[must_use]
    pub fn new(design: EnvelopeDesign) -> Self {
        Self {
            base: design,
            design,
            offsets: Offsets::NONE,
            gate: false,
            trigger: false,
            leg: design.enter(EnvelopeStage::Idle, Amplitude::SILENT),
            lead: 0.0,
            count: 0,
        }
    }

    /// Begins at silence in the delay stage, on `design`.
    pub fn start(&mut self, design: EnvelopeDesign) {
        self.base = design;
        self.design = design;
        self.offsets = Offsets::NONE;
        self.enter(EnvelopeStage::Delay, Amplitude::SILENT);
    }

    /// Attacks from the current level.
    pub fn retrigger(&mut self) {
        self.enter(EnvelopeStage::Attack, self.level());
    }

    /// Releases from the current level. An idle envelope stays idle.
    pub fn release(&mut self) {
        self.enter(EnvelopeStage::Release, self.level());
    }

    /// Takes a releasing envelope back to its decay and sustain, as a damper pedal pressed after
    /// the key is up catches a piano's string (General MIDI 2, section 3.3.7).
    ///
    /// It acts only in the [release](EnvelopeStage::Release) and only while the level is above the
    /// sustain level. The envelope then decays from the level it is at, at the decay's curve and
    /// [pace](EnvelopePace), and holds at the sustain level; the level does not jump. Where a
    /// decibel decay ends above the sustain level (its floor) and the level is at or below that
    /// floor, there is no decay left to run, and the level moves to the sustain level over 5 ms.
    ///
    /// Otherwise it does nothing. A release at or below the sustain level falls on: the section
    /// says to ignore the pedal there, so an organ's note, released from its sustain, is not
    /// caught, and a piano's, whose sustain level is zero, is. In the delay, attack, hold, decay
    /// or sustain the note has not been released, and the section leaves a sounding note as it
    /// is; an idle envelope's level, zero, is not above any sustain level.
    ///
    /// The caught note sustains until [`release`](Self::release) releases it again, from the level
    /// it is then at. It reads the gate of [`process`](Self::process) as before: a gate already
    /// low gives no further release edge. A limit set by [`release_within`](Self::release_within)
    /// still holds for that release. Which notes the pedal reaches (not a rhythm channel's) is
    /// the caller's. Allocates nothing.
    pub fn recapture(&mut self) {
        let level = self.level().get();
        if self.leg.stage() != EnvelopeStage::Release || level <= self.design.sustain {
            return;
        }
        if level <= self.design.decay_end() {
            self.glide_to_sustain();
        } else {
            self.begin(self.design.moving_leg(EnvelopeStage::Decay, level), 0.0);
        }
    }

    /// Releases within `time` at the longest: the release to come, or the one running, is
    /// made no longer than `time`. A release running continues from its level and never
    /// slows.
    pub fn release_within(&mut self, time: Seconds) {
        self.base = self.base.with_release_within(time);
        self.design = self.design.with_release_within(time);
        if self.leg.stage() == EnvelopeStage::Release {
            self.enter(EnvelopeStage::Release, self.level());
        }
    }

    /// Takes `design` from this frame on, with the stage and the level where they are: see
    /// [the rules](Self#a-design-that-changes-while-a-stage-runs). A design equal to the one it
    /// has changes nothing, so one sent every block does not stretch a stage. It replaces what
    /// [`release_within`](Self::release_within) made of the one before. Allocates nothing.
    pub fn retarget(&mut self, design: EnvelopeDesign) {
        self.base = design;
        self.run_on(design.offset_by(&self.offsets), Change::Retarget);
    }

    /// Runs one frame per value of `level`, writing the level of each. Frame `i` takes the
    /// offsets of frame `i`, then the edges of its gate and trigger, then gives the level and
    /// moves one frame on. So the output does not depend on how the frames are cut into calls.
    ///
    /// A rising gate starts the envelope from silence, delay included, when it is idle, and
    /// otherwise attacks from the current level; a falling gate releases at its first low frame. A
    /// rising trigger while the gate is high, on a frame the gate does not rise, attacks from the
    /// current level. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when a signal is shorter than `level`; nothing is run then.
    pub fn process<F: Real>(
        &mut self,
        signals: EnvelopeSignals<'_, F>,
        level: &mut [F],
    ) -> Result<(), BlockMismatch> {
        let frames = Samples::new(level.len());
        for signal in [
            signals.attack,
            signals.decay,
            signals.sustain,
            signals.release,
        ] {
            signal.check(frames)?;
        }
        for gate in [signals.gate, signals.trigger] {
            if gate.len() < frames.get() {
                return Err(BlockMismatch::Frames {
                    expected: frames,
                    found: Samples::new(gate.len()),
                });
            }
        }
        let edges = signals.gate.iter().zip(signals.trigger);
        for (i, (out, (&gate, &trigger))) in level.iter_mut().zip(edges).enumerate() {
            let offsets = Offsets::read(&signals, i);
            if offsets != self.offsets {
                self.offsets = offsets;
                self.run_on(self.base.offset_by(&offsets), Change::Signal);
            }
            let high = is_high(gate, self.gate);
            let fire = is_high(trigger, self.trigger);
            if high && !self.gate {
                if self.is_idle() {
                    self.enter(EnvelopeStage::Delay, Amplitude::SILENT);
                } else {
                    self.retrigger();
                }
            } else if !high && self.gate {
                self.release();
            } else if high && fire && !self.trigger {
                self.retrigger();
            }
            (self.gate, self.trigger) = (high, fire);
            *out = F::from_design(self.level().get());
            self.advance(Samples::new(1));
        }
        Ok(())
    }

    /// Puts `design` in place of the one the stages run and rewrites the running stage for it.
    fn run_on(&mut self, design: EnvelopeDesign, change: Change) {
        let old = core::mem::replace(&mut self.design, design);
        let new = self.design;
        let stage = self.leg.stage();
        let changed = match stage {
            EnvelopeStage::Delay => old.delay != new.delay,
            EnvelopeStage::Attack => old.attack != new.attack || old.attack_law != new.attack_law,
            EnvelopeStage::Hold => old.hold != new.hold,
            EnvelopeStage::Decay => old.decay != new.decay || old.sustain != new.sustain,
            EnvelopeStage::Sustain => old.sustain != new.sustain,
            EnvelopeStage::Release => old.release != new.release,
            EnvelopeStage::Idle => false,
        };
        if !changed {
            return;
        }
        match stage {
            EnvelopeStage::Delay | EnvelopeStage::Hold => {
                self.leg.frames = if stage == EnvelopeStage::Delay {
                    new.delay
                } else {
                    new.hold
                };
                if self.leg.is_ended_by(self.elapsed_at(self.count)) {
                    self.enter(stage.next(), self.leg.end_level());
                }
            }
            EnvelopeStage::Sustain => match change {
                Change::Retarget => self.glide_to_sustain(),
                // A glide on its way keeps its start and goes to the new end, so its level
                // stays a mix of two levels of 0 to 1; a level at rest is the new one.
                Change::Signal => {
                    if self.leg.frames.is_finite() {
                        self.leg = glide(stage, self.leg.start, new.sustain, self.leg.frames);
                    } else {
                        (self.leg.start, self.leg.end) = (new.sustain, new.sustain);
                    }
                }
            },
            EnvelopeStage::Attack | EnvelopeStage::Decay | EnvelopeStage::Release => {
                self.rewrite(&old, change);
            }
            EnvelopeStage::Idle => {}
        }
    }

    /// Moves the level from where it is to the design's sustain level over the glide.
    fn glide_to_sustain(&mut self) {
        let (level, to) = (self.level().get(), self.design.sustain);
        let frames = self.design.glide_frames();
        if level == to || frames < NO_FRAME {
            self.enter(EnvelopeStage::Sustain, Amplitude::clamped(to));
        } else {
            self.begin(glide(EnvelopeStage::Sustain, level, to, frames), 0.0);
        }
    }

    /// Rewrites a running attack, decay or release, run so far for `before`, for the design it
    /// now has.
    fn rewrite(&mut self, before: &EnvelopeDesign, change: Change) {
        let design = self.design;
        let (old, stage) = (self.leg, self.leg.stage());
        let level = self.level().get();
        let elapsed = self.elapsed_at(self.count);
        let way = (elapsed / old.frames).clamp(0.0, 1.0);
        let left = old.frames - elapsed;

        // The same shape to the same end (or to any end a signal moves): the same way along. A leg
        // that runs only the rest of a stage keeps that share of the new one.
        let whole = before.moving_leg(stage, old.start).frames;
        let share = if whole > 0.0 {
            (old.frames / whole).min(1.0)
        } else {
            1.0
        };
        let mut along = design.moving_leg(stage, old.start);
        if share < 1.0 && along.frames > 0.0 {
            along = along.shortened(share);
        }
        let same_shape = match (old.motion, along.motion) {
            (Motion::Linear { .. }, Motion::Linear { .. })
            | (Motion::DbLinear { .. }, Motion::DbLinear { .. }) => true,
            (Motion::Curved { law: a, .. }, Motion::Curved { law: b, .. })
            | (Motion::Fall { law: a, .. }, Motion::Fall { law: b, .. }) => a == b,
            _ => false,
        };
        let (leg, lead) = if along.frames > 0.0
            && same_shape
            && (change == Change::Signal || along.end == old.end)
        {
            (along, way * along.frames)
        } else {
            if stage == EnvelopeStage::Decay && level <= design.decay_end() {
                match change {
                    Change::Retarget => self.glide_to_sustain(),
                    Change::Signal => {
                        self.enter(EnvelopeStage::Sustain, Amplitude::clamped(design.sustain));
                    }
                }
                return;
            }
            let mut leg = design.moving_leg(stage, level);
            let pace = match stage {
                EnvelopeStage::Decay => Some(design.decay.pace),
                EnvelopeStage::Release => Some(design.release.pace),
                _ => None,
            };
            if pace == Some(EnvelopePace::Stage) {
                leg = leg.shortened(1.0 - way);
            }
            (leg, 0.0)
        };

        let now = if leg.frames > 0.0 {
            leg.level_after(lead)
        } else {
            level
        };
        let least = left.min((leg.end - now).abs() * design.glide_frames());
        if leg.frames - lead < least {
            self.begin(glide(stage, now, leg.end, least), 0.0);
        } else {
            self.begin(leg, lead);
        }
    }

    /// Runs `leg` from `lead` frames into it, or what follows it when that ends it.
    fn begin(&mut self, leg: EnvelopeLeg, lead: f64) {
        self.leg = leg;
        self.lead = lead;
        self.count = 0;
        if self.leg.is_ended_by(lead) {
            self.enter(leg.stage.next(), leg.end_level());
        }
    }

    fn enter(&mut self, stage: EnvelopeStage, level: Amplitude) {
        self.leg = self.design.enter(stage, level);
        self.lead = 0.0;
        self.count = 0;
    }

    /// The frames elapsed in the leg at the count `count`.
    fn elapsed_at(&self, count: u64) -> f64 {
        self.lead + count as f64
    }

    /// Moves on by `frames`, through every stage whose leg ends in them, as
    /// [`process`](Self::process) does with the gate, the trigger and the offsets left as its last
    /// frame had them. It leaves the envelope as that many calls of one frame would, bit for bit.
    ///
    /// An idle or sustaining envelope is only counted on, in constant time. While a stage moves
    /// (a glide to a new sustain level included) the cost is bounded by the number of stages, not
    /// by `frames`: each end of a stage is found by bisection.
    ///
    /// A caller that skips blocks calls it for the frames skipped. A node skips only while the
    /// gate is low and the envelope idle, so the next high gate is a rising edge.
    pub fn advance(&mut self, frames: Samples) {
        let mut left = frames.get() as u64;
        loop {
            let reach = self.count.saturating_add(left);
            if !self.leg.is_ended_by(self.elapsed_at(reach)) {
                self.count = reach;
                return;
            }
            // The first count that ends the leg, by bisection: at most 64 steps.
            let (mut low, mut end) = (self.count, reach);
            while low < end {
                let mid = low + (end - low) / 2;
                if self.leg.is_ended_by(self.elapsed_at(mid)) {
                    end = mid;
                } else {
                    low = mid + 1;
                }
            }
            left -= end - self.count;
            self.lead = (self.elapsed_at(end) - self.leg.frames).max(0.0);
            self.count = 0;
            self.leg = self
                .design
                .enter(self.leg.stage.next(), self.leg.end_level());
        }
    }

    /// The level now.
    #[must_use]
    pub fn level(&self) -> Amplitude {
        Amplitude::clamped(self.leg.level_after(self.elapsed_at(self.count)))
    }

    /// The stage now.
    #[must_use]
    pub const fn stage(&self) -> EnvelopeStage {
        self.leg.stage
    }

    /// Whether the release has ended.
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        matches!(self.leg.stage, EnvelopeStage::Idle)
    }
}

#[cfg(test)]
mod tests;
