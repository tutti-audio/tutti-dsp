use tutti_dsp_interpolation::Law;
use tutti_units::{Amplitude, Db, Normalized, Real, SampleRate, SampleSpan, Samples, Seconds};

/// The frames under which a time is none: one that short has no frame to reach its end in, and a
/// slope over it would not be finite.
const NO_FRAME: f64 = 1e-12;

/// `time` at `rate` as a count of frames, exactly and so possibly fractional; a negative or
/// non-finite time is none.
fn exact_frames(time: Seconds, rate: SampleRate) -> f64 {
    SampleSpan::from_seconds(time, rate).map_or(0.0, SampleSpan::get)
}

/// A relative tolerance on a leg's length: a leg whose elapsed frames are within it of its
/// length has ended, so a rounding error in a product never costs a frame.
const END_TOLERANCE: f64 = 1e-12;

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

    /// The level moves from the stage's start to its end along `law` in amplitude, over the same
    /// frames a straight line takes: the law shapes the way, never the time or the end level.
    /// [`Law::Linear`] is [`LINEAR`](Self::LINEAR).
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
    /// The time of a fall over the whole scale; a shorter fall takes proportionally less.
    FullScale,
    /// The time the stage takes, from any start level to its end level.
    Stage,
}

/// The stages of an envelope, in units: the control-side description
/// [`EnvelopeDesign::new`] turns into frames.
///
/// # Serde
///
/// With the `serde` feature the stages save as their times, sustain, curves and pace. The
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
    pace: EnvelopePace,
}

impl EnvelopeStages {
    /// Creates the stages of an ADSR envelope: the `attack` and `decay` times, the `sustain` level
    /// (a fraction of the peak, 0 to 1) and the `release` time.
    ///
    /// There is no delay and no hold, the attack, decay and release are straight lines in amplitude, and decay and
    /// release times measure a fall across the whole scale ([`EnvelopePace::FullScale`]). The
    /// other methods change those.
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
            pace: EnvelopePace::FullScale,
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

    /// What the decay and release times measure.
    #[must_use]
    pub const fn with_pace(mut self, pace: EnvelopePace) -> Self {
        self.pace = pace;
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
    /// The level is read from a progress that starts at 0 and gains `per_frame` each frame (a
    /// leg ends at 1): `start + (end - start) * law.eval_in(progress)`. A bank keeps the progress
    /// where the other steps keep the level.
    Curve {
        /// The shape between the two levels.
        law: Law,
        /// The level at progress 0.
        start: F,
        /// The level at progress 1.
        end: F,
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
        }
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
}

impl Fall {
    fn new(time: Seconds, curve: EnvelopeCurve, rate: SampleRate) -> Self {
        let (depth, law) = match curve.shape {
            Shape::Amplitude(law) => (None, law),
            Shape::Db(depth) => (Some(depth), Law::Linear),
        };
        Self {
            frames: exact_frames(time, rate),
            depth,
            law,
        }
    }

    /// The lowest level the fall reaches: silence, or `depth` below unity.
    fn floor(&self) -> f64 {
        self.depth
            .map_or(0.0, |depth| Db::new(-depth.get()).to_amplitude().get())
    }

    /// The leg of `stage` from `from` down to `to`, where `to` is at or above the floor.
    fn leg(&self, stage: EnvelopeStage, from: f64, to: f64, pace: EnvelopePace) -> EnvelopeLeg {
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
        let (frames, per_frame) = match pace {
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
/// idle. The delay holds silence, the attack rises to unity, the hold stays at unity, the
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
/// exponential of a constant rate. A law changes the way between a stage's levels, never its
/// frames or its end levels: those are a straight line's. A dB-linear fall ends at its floor, `depth` below unity,
/// and the level then goes to the stage's own level: silence after a release.
///
/// [`EnvelopePace`] says what a decay or release time means. At
/// [`FullScale`](EnvelopePace::FullScale) the time is what a fall over the whole scale takes
/// (unity to silence, or `depth` dB), so a fall from a lower level, or to a sustain level,
/// takes proportionally less. At [`Stage`](EnvelopePace::Stage) the stage takes the time,
/// whatever level it starts from and ends at. An attack is always at the full-scale pace, so
/// a retrigger from a high level takes less than the attack time.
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
    pace: EnvelopePace,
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
            decay: Fall::new(stages.decay, stages.decay_curve, rate),
            release: Fall::new(stages.release, stages.release_curve, rate),
            sustain: stages.sustain.get(),
            pace: stages.pace,
        }
    }

    /// This design with its release no longer than `time`: a release already shorter is
    /// kept, so it never slows a fall.
    #[must_use]
    pub fn release_within(mut self, time: Seconds) -> Self {
        self.release.frames = self.release.frames.min(exact_frames(time, self.rate));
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
                EnvelopeStage::Attack => self.attack_leg(level),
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

    fn attack_leg(&self, from: f64) -> EnvelopeLeg {
        let span = 1.0 - from;
        if span <= 0.0 || self.attack < NO_FRAME {
            return EnvelopeLeg::hold(EnvelopeStage::Attack, 1.0, 0.0);
        }
        EnvelopeLeg {
            stage: EnvelopeStage::Attack,
            start: from,
            end: 1.0,
            motion: match self.attack_law {
                Law::Linear => Motion::Linear {
                    per_frame: 1.0 / self.attack,
                },
                law => Motion::Curved {
                    law,
                    per_frame: 1.0 / (span * self.attack),
                },
            },
            frames: span * self.attack,
        }
    }

    fn decay_leg(&self) -> EnvelopeLeg {
        let to = self.sustain.max(self.decay.floor());
        let leg = self.decay.leg(EnvelopeStage::Decay, 1.0, to, self.pace);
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
        self.release
            .leg(EnvelopeStage::Release, from, to, self.pace)
    }
}

/// An envelope read a chunk at a time: the stage machine over an [`EnvelopeDesign`].
///
/// The level is the closed form of the frames elapsed in the current leg, and the frames are
/// counted whole, so any chunking of the same frames reads the same stage and level, bit for bit.
#[derive(Clone, Debug)]
pub struct Envelope {
    design: EnvelopeDesign,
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
            design,
            leg: design.enter(EnvelopeStage::Idle, Amplitude::SILENT),
            lead: 0.0,
            count: 0,
        }
    }

    /// Begins at silence in the delay stage, on `design`.
    pub fn start(&mut self, design: EnvelopeDesign) {
        self.design = design;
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

    /// Releases within `time` at the longest: the release to come, or the one running, is
    /// made no longer than `time`. A release running continues from its level and never
    /// slows.
    pub fn release_within(&mut self, time: Seconds) {
        self.design = self.design.release_within(time);
        if self.leg.stage() == EnvelopeStage::Release {
            self.enter(EnvelopeStage::Release, self.level());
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

    /// Moves on by `frames`, through every stage whose leg ends in them. It leaves the envelope
    /// as that many calls of one frame would, bit for bit, at a cost bounded by the number of
    /// stages, not by `frames`.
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
