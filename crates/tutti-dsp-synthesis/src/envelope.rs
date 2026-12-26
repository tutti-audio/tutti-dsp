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

/// The shape of the fall in a decay or a release.
///
/// It is either a [`Law`] applied to the volume (a straight line or a curve), or a straight line in
/// *decibels*, the logarithmic scale of loudness.
///
/// # Serde
///
/// With the `serde` feature a curve is saved as `{"Amplitude": law}` or `{"Db": depth}`. Loading
/// goes through [`shaped`](Self::shaped) and [`db_linear`](Self::db_linear), so a depth that is not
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

    /// Returns a curve that moves from the stage's start level to its end level along `law`.
    ///
    /// The law shapes the way there, never where it ends. [`Law::Linear`] is
    /// [`LINEAR`](Self::LINEAR).
    ///
    /// At [`EnvelopePace::Stage`] the whole law runs between the two levels over the stage's time.
    /// At [`EnvelopePace::FullScale`] the law describes a fall from full to silent,
    /// `1 - g(t / time)`, and a shorter fall is the part of that curve between its two levels.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn shaped(law: Law) -> Self {
        Self {
            shape: Shape::Amplitude(law),
        }
    }

    /// Returns a fall that is a straight line in decibels, `depth` decibels over the stage time.
    ///
    /// A steady fall in decibels sounds even to the ear. It is an exponential decay in amplitude.
    ///
    /// Returns `None` for a depth that is not finite and above zero, which is no fall.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::EnvelopeCurve;
    /// use tutti_units::Db;
    ///
    /// assert!(EnvelopeCurve::db_linear(Db::new(60.0)).is_some());
    /// assert!(EnvelopeCurve::db_linear(Db::new(0.0)).is_none());
    /// ```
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
    /// The time a fall from full volume to silence would take.
    ///
    /// A shorter fall takes the part of that time it spends between its two levels. For a straight
    /// line that is proportionally less.
    FullScale,
    /// The time the stage takes, whatever its start and end levels.
    Stage,
}

/// The times and levels of an [`Envelope`], in seconds.
///
/// A note goes through these stages. The *attack* rises from silence to full volume. The *decay*
/// falls to the *sustain* level, which holds while the key is down. The *release* fades to silence
/// after the key comes up. An optional *delay* comes first and a *hold* between attack and decay.
///
/// [`EnvelopeDesign::new`] turns the stages into frames at a sample rate.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::EnvelopeStages;
/// use tutti_units::{Normalized, Seconds};
///
/// // A plucked sound: instant attack, a half-second fall to silence.
/// let pluck = EnvelopeStages::new(
///     Seconds::new(0.0),
///     Seconds::new(0.5),
///     Normalized::MIN,
///     Seconds::new(0.1),
/// );
/// # let _ = pluck;
/// ```
///
/// # Serde
///
/// With the `serde` feature the times, levels, curves and paces are saved. The
/// [`EnvelopeDesign`] made from them at a rate is not: make it again with [`EnvelopeDesign::new`].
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
    /// Creates the stages of an ADSR envelope: attack, decay, sustain level and release.
    ///
    /// `sustain` is a fraction of full volume, from 0 to 1. The other three are times.
    ///
    /// There is no delay and no hold, and the attack starts from silence. Attack, decay and release
    /// are straight lines. Decay and release times measure a fall across the whole scale
    /// ([`EnvelopePace::FullScale`]). The `with_` methods change all of that.
    ///
    /// See [`EnvelopeStages`] for an example.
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

    /// Keeps the envelope silent for `delay` before the attack.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_delay(mut self, delay: Seconds) -> Self {
        self.delay = delay;
        self
    }

    /// Stays at full volume for `hold` between the attack and the decay.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_hold(mut self, hold: Seconds) -> Self {
        self.hold = hold;
        self
    }

    /// Sets the [`Law`] the attack rises along, over the attack's time.
    ///
    /// An attack takes a law only, since a straight line in decibels cannot start from silence.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::Law;
    /// use tutti_dsp_synthesis::EnvelopeStages;
    /// use tutti_units::{Normalized, Seconds};
    ///
    /// let stages = EnvelopeStages::new(
    ///     Seconds::new(0.01),
    ///     Seconds::new(0.1),
    ///     Normalized::MAX,
    ///     Seconds::new(0.2),
    /// )
    /// .with_attack_curve(Law::Linear);
    /// # let _ = stages;
    /// ```
    #[must_use]
    pub const fn with_attack_curve(mut self, law: Law) -> Self {
        self.attack_curve = law;
        self
    }

    /// Sets the shape of the decay.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_decay_curve(mut self, curve: EnvelopeCurve) -> Self {
        self.decay_curve = curve;
        self
    }

    /// Sets the shape of the release.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_release_curve(mut self, curve: EnvelopeCurve) -> Self {
        self.release_curve = curve;
        self
    }

    /// Sets the level an attack from silence starts at, as a fraction of full volume.
    ///
    /// The level rises from there to full over the whole attack time. At 1 it stays at full for
    /// that time.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_start(mut self, start: Normalized) -> Self {
        self.start = start;
        self
    }

    /// Sets what the decay time measures.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_decay_pace(mut self, pace: EnvelopePace) -> Self {
        self.decay_pace = pace;
        self
    }

    /// Sets what the release time measures.
    ///
    /// See [`EnvelopeDesign`] for an example.
    #[must_use]
    pub const fn with_release_pace(mut self, pace: EnvelopePace) -> Self {
        self.release_pace = pace;
        self
    }
}

/// The stage an envelope is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EnvelopeStage {
    /// Silence before the attack.
    Delay,
    /// The rise to full volume.
    Attack,
    /// Full volume, for the hold time.
    Hold,
    /// The fall from full volume to the sustain level.
    Decay,
    /// The sustain level, until the release.
    Sustain,
    /// The fall to silence.
    Release,
    /// Silence after the release.
    Idle,
}

impl EnvelopeStage {
    /// Returns the stage that follows this one when it ends.
    ///
    /// Sustain and idle have no next stage and return themselves.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::EnvelopeStage;
    ///
    /// assert_eq!(EnvelopeStage::Attack.next(), EnvelopeStage::Hold);
    /// assert_eq!(EnvelopeStage::Sustain.next(), EnvelopeStage::Sustain);
    /// ```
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

/// How a level moves from one frame to the next, for code that keeps levels itself.
///
/// Get one from [`EnvelopeLeg::step`].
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

/// One stage of an envelope, worked out: its start and end level, its length and its motion.
///
/// [`EnvelopeDesign::enter`] returns it. It is for code that runs many voices at once and keeps
/// their levels itself; [`Envelope`] does that for one voice.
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

    /// Returns which stage this is.
    #[must_use]
    pub const fn stage(&self) -> EnvelopeStage {
        self.stage
    }

    /// Returns the level the stage starts at.
    #[must_use]
    pub fn start_level(&self) -> Amplitude {
        Amplitude::clamped(self.start)
    }

    /// Returns the level it ends at, where the next stage starts.
    #[must_use]
    pub fn end_level(&self) -> Amplitude {
        Amplitude::clamped(self.end)
    }

    /// Returns how long the stage lasts at `rate`.
    ///
    /// A sustain or an idle stage never ends, and gives an infinite time.
    ///
    /// See [`EnvelopeDesign::enter`] for an example.
    #[must_use]
    pub fn duration(&self, rate: SampleRate) -> Seconds {
        Seconds::new(self.frames / rate.get())
    }

    /// Whether `elapsed` frames end the leg.
    fn is_ended_by(&self, elapsed: f64) -> bool {
        elapsed >= self.frames * (1.0 - END_TOLERANCE)
    }

    /// Returns `true` if the level rises over the stage.
    #[must_use]
    pub fn is_rising(&self) -> bool {
        self.end > self.start
    }

    /// Returns `true` if the level falls over the stage.
    #[must_use]
    pub fn is_falling(&self) -> bool {
        self.end < self.start
    }

    /// Returns the level `elapsed` frames into the stage.
    ///
    /// From the last frame on it is the end level.
    ///
    /// See [`EnvelopeDesign::enter`] for an example.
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

    /// Returns the motion as one update per frame, in the float `F`.
    ///
    /// # Examples
    ///
    /// A straight line is one addition a frame:
    ///
    /// ```
    /// use tutti_dsp_synthesis::{EnvelopeDesign, EnvelopeStage, EnvelopeStages, EnvelopeStep};
    /// use tutti_units::{Amplitude, Normalized, SampleRate, Seconds};
    ///
    /// let stages = EnvelopeStages::new(Seconds::new(0.004), Seconds::new(0.0),
    ///     Normalized::MAX, Seconds::new(0.0));
    /// let design = EnvelopeDesign::new(&stages, SampleRate::new(1_000.0).unwrap());
    /// let attack = design.enter(EnvelopeStage::Attack, Amplitude::SILENT);
    /// assert_eq!(attack.step::<f32>(), EnvelopeStep::Add(0.25));
    /// ```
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

/// The stages of an envelope at one sample rate, ready to run.
///
/// An [`Envelope`] reads one. It is made once, so that the timing and curves are decided in one
/// place for every voice.
///
/// # Examples
///
/// A delay, a hold and a falling shape in decibels:
///
/// ```
/// use tutti_dsp_interpolation::Law;
/// use tutti_dsp_synthesis::{
///     Envelope, EnvelopeCurve, EnvelopeDesign, EnvelopePace, EnvelopeStages,
/// };
/// use tutti_units::{Db, Normalized, SampleRate, Samples, Seconds};
///
/// let stages = EnvelopeStages::new(
///     Seconds::new(0.01),
///     Seconds::new(0.1),
///     Normalized::new(0.5).unwrap(),
///     Seconds::new(0.2),
/// )
/// .with_delay(Seconds::new(0.005))
/// .with_hold(Seconds::new(0.02))
/// .with_start(Normalized::MIN)
/// .with_decay_curve(EnvelopeCurve::db_linear(Db::new(60.0)).unwrap())
/// .with_release_curve(EnvelopeCurve::shaped(Law::Linear))
/// .with_decay_pace(EnvelopePace::Stage)
/// .with_release_pace(EnvelopePace::Stage);
///
/// // 1000 frames a second, so one frame is 1 ms.
/// let design = EnvelopeDesign::new(&stages, SampleRate::new(1_000.0).unwrap());
/// let mut envelope = Envelope::new(design);
/// envelope.start(design);
/// envelope.advance(Samples::new(20)); // 5 ms delay, 10 ms attack, part of the hold
/// assert_eq!(envelope.level().get(), 1.0);
/// ```
///
/// # The stages
///
/// The delay is silent, the attack rises to full volume and the hold stays there. The decay falls
/// to the sustain level, the sustain holds, and the release falls to silence from wherever the
/// level is when the key comes up. A retrigger attacks from the current level.
///
/// # Curves
///
/// The attack is a straight line, or any [`Law`]. A decay or release is a [`Law`]
/// ([`EnvelopeCurve::LINEAR`], [`EnvelopeCurve::shaped`]) or a straight line in decibels
/// ([`EnvelopeCurve::db_linear`]).
///
/// A law changes the way between a stage's levels, never where it ends. A decibel fall stops at
/// `depth` below full volume, and the level then goes to the stage's own end level: silence after a
/// release.
///
/// # What a time measures
///
/// Decay and release each have an [`EnvelopePace`]. At [`FullScale`](EnvelopePace::FullScale) the
/// time is that of a fall over the whole scale (full to silent, or `depth` dB). So a fall from a
/// lower level, or to a sustain level, takes less.
///
/// For a straight line, in amplitude or decibels, it takes proportionally less. For a curved law
/// `g` the whole fall is `1 - g(t / time)`. A shorter fall begins where that curve reads its start
/// level, ends where it reads its end level, and takes that share of the time. Where the curve is
/// flat or jumps ([`Law::Hold`]), it begins and ends at the first progress at or below each level.
/// This is the one case where a law changes how long a stage takes.
///
/// At [`Stage`](EnvelopePace::Stage) the stage takes the stated time from any level to any level.
///
/// An attack is paced over the way from the start level to full volume. So a retrigger from above
/// the start level takes less than the attack time, and one from the start level or below takes all
/// of it.
///
/// A time is kept exactly, as a number of frames that may be fractional. A stage ends where its
/// time ends, between two frames if need be. A stage of zero time takes none: the level goes
/// straight to its end.
///
/// # Reading it yourself
///
/// [`enter`](Self::enter) gives the [`EnvelopeLeg`] of a stage. [`EnvelopeLeg::level_at`] computes
/// the level at any frame directly, and [`EnvelopeLeg::step`] gives the same motion as one update
/// per frame.
///
/// Updating frame by frame collects rounding errors, so it matches `level_at` only to within those.
/// [`Envelope`] uses `level_at`, so reading it in chunks or frame by frame gives identical values.
///
/// # Background
///
/// The delay, attack, hold, decay, sustain and release stages are those of a synthesizer's envelope
/// generator. The envelope is kept apart from the oscillator it shapes, as in Julius O. Smith,
/// *Spectral Audio Signal Processing*, "Wavetable Synthesis".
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
    /// Creates the design of `stages` at `rate`.
    ///
    /// A negative or non-finite time counts as zero.
    ///
    /// See [`EnvelopeDesign`] for an example.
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

    /// Returns the design with its release no longer than `time`.
    ///
    /// A shorter release is kept, so this never slows a fall.
    ///
    /// See [`Envelope::release_within`] for an example.
    #[must_use]
    pub fn with_release_within(mut self, time: Seconds) -> Self {
        self.release_cap = self.release_cap.min(exact_frames(time, self.rate));
        self.release.frames = self.release.frames.min(self.release_cap);
        self
    }

    /// Returns the leg that runs when `stage` is entered at `level`.
    ///
    /// A stage that lasts no frame is passed over, so the leg returned is the first that lasts one.
    /// Only the attack and the release read `level`; it is clamped to `0..=1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{EnvelopeDesign, EnvelopeStage, EnvelopeStages};
    /// use tutti_units::{Amplitude, Normalized, SampleRate, Samples, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let stages = EnvelopeStages::new(Seconds::new(0.01), Seconds::new(0.1),
    ///     Normalized::MAX, Seconds::new(0.2));
    /// let design = EnvelopeDesign::new(&stages, rate);
    /// // No delay is set, so entering the delay gives the attack.
    /// let leg = design.enter(EnvelopeStage::Delay, Amplitude::SILENT);
    /// assert_eq!(leg.stage(), EnvelopeStage::Attack);
    /// assert_eq!(leg.duration(rate).get(), 0.01);
    /// assert_eq!(leg.level_at(Samples::new(240)).get(), 0.5);
    /// ```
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

/// One value per frame of each input of [`Envelope::process`].
///
/// The *gate* is high while the key is down. A *trigger* pulse restarts the attack. The other four
/// are offsets added to a stage's setting.
///
/// All six are required. A signal of zeros is a low gate, a trigger that never fires, or an offset
/// that changes nothing.
#[derive(Clone, Copy, Debug)]
pub struct EnvelopeSignals<'a, F> {
    /// High at 0.5 and above, low below. A NaN keeps the state of the frame before, and it is low
    /// before the first frame.
    pub gate: &'a [F],
    /// Read like the gate. A rise from low to high while the gate is high retriggers.
    pub trigger: &'a [F],
    /// The offset of the attack time, in seconds ([`Offset::Linear`]) or in octaves of it.
    pub attack: Modulation<'a, F>,
    /// The offset of the decay time, as for the attack.
    pub decay: Modulation<'a, F>,
    /// The offset of the sustain level. The sum is clamped to 0 to 1.
    pub sustain: Modulation<'a, F>,
    /// The offset of the release time, as for the attack.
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

/// The volume curve of one note: delay, attack, hold, decay, sustain and release.
///
/// Multiply each sample of a tone by [`level`](Self::level) and the tone swells in, eases back and
/// fades. Make the settings with [`EnvelopeStages`] and [`EnvelopeDesign`].
///
/// To draw any curve from points, use [`PointEnvelope`](crate::PointEnvelope).
///
/// # Examples
///
/// A key pressed and let go:
///
/// ```
/// use tutti_dsp_synthesis::{
///     Envelope, EnvelopeDesign, EnvelopeStage, EnvelopeStages,
/// };
/// use tutti_units::{Normalized, SampleRate, Samples, Seconds};
///
/// let stages = EnvelopeStages::new(
///     Seconds::new(0.01),
///     Seconds::new(0.1),
///     Normalized::new(0.5).unwrap(),
///     Seconds::new(0.2),
/// );
/// let design = EnvelopeDesign::new(&stages, SampleRate::HZ_48000);
/// let mut envelope = Envelope::new(design);
/// assert!(envelope.is_idle());
///
/// envelope.start(design); // the key goes down
/// envelope.advance(Samples::new(48_000));
/// assert_eq!(envelope.stage(), EnvelopeStage::Sustain);
/// assert_eq!(envelope.level().get(), 0.5);
///
/// envelope.release(); // the key comes up
/// // From half volume the 0.2 s release, paced over the whole scale, takes 0.1 s.
/// envelope.advance(Samples::new(4_800));
/// assert!(envelope.is_idle());
/// ```
///
/// # Two ways to run it
///
/// [`process`](Self::process) writes one level per frame, driven by a gate signal and offset
/// signals.
///
/// Code that knows when keys go down calls [`start`](Self::start), [`retrigger`](Self::retrigger),
/// [`release`](Self::release) and, for a sustain pedal, [`recapture`](Self::recapture). It reads
/// [`level`](Self::level) between calls of [`advance`](Self::advance).
///
/// The level is computed from the number of whole frames elapsed in the stage. So any way of
/// splitting the same frames into calls gives the same values, bit for bit.
///
/// # A design that changes while a stage runs
///
/// [`retarget`](Self::retarget) takes new settings at any frame, and the level does not jump. Only
/// the running stage is rewritten, and only if a value it reads changed. Stages still to come take
/// the new values when entered.
///
/// - **Delay and hold** keep the frames already passed, and end once the new time has.
/// - **Attack, decay and release**, when only the time changes, keep the fraction of the way they
///   are along. When the curve or end level changes they carry on from the current level: at full
///   scale pace over the frames of the new slope, at stage pace over the share of the new time that
///   was left.
/// - **Sustain** moves to a new level in a straight line over 5 ms. So does a decay whose new
///   sustain level is at or above the level it has reached.
/// - A rewritten stage never moves faster than the whole scale in 5 ms, unless it was already due
///   to end sooner.
///
/// An offset signal of [`process`](Self::process) rewrites the stage the same way, every frame,
/// except that the signal is not smoothed. A resting sustain follows the offset at once. A glide or
/// a decay keeps its start and its fraction while the offset moves its end.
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
    /// Creates an idle envelope on `design`.
    ///
    /// See [`Envelope`] for an example.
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

    /// Starts a note from silence, at the delay stage, on `design`.
    ///
    /// See [`Envelope`] for an example.
    pub fn start(&mut self, design: EnvelopeDesign) {
        self.base = design;
        self.design = design;
        self.offsets = Offsets::NONE;
        self.enter(EnvelopeStage::Delay, Amplitude::SILENT);
    }

    /// Restarts the attack from the current level.
    pub fn retrigger(&mut self) {
        self.enter(EnvelopeStage::Attack, self.level());
    }

    /// Starts the release from the current level. An idle envelope stays idle.
    pub fn release(&mut self) {
        self.enter(EnvelopeStage::Release, self.level());
    }

    /// Catches a releasing note again, as a sustain pedal pressed after the key is up does.
    ///
    /// The envelope goes back to decaying from where it is and then holds at the sustain level. The
    /// level does not jump.
    ///
    /// It acts only during the [release](EnvelopeStage::Release) and only while the level is above
    /// the sustain level. Otherwise it does nothing. So an organ note released from its sustain
    /// level is not caught, and a piano note, whose sustain level is zero, is.
    ///
    /// The note then holds until [`release`](Self::release). This does not change the gate seen by
    /// [`process`](Self::process): a gate already low gives no further release. A limit set by
    /// [`release_within`](Self::release_within) still holds. Deciding which notes the pedal reaches
    /// is the caller's job. This never allocates.
    ///
    /// # Examples
    ///
    /// A piano-like note, caught while it fades:
    ///
    /// ```
    /// use tutti_dsp_synthesis::{Envelope, EnvelopeDesign, EnvelopeStage, EnvelopeStages};
    /// use tutti_units::{Normalized, SampleRate, Samples, Seconds};
    ///
    /// // Sustain is zero: the note dies away while the key is down.
    /// let stages = EnvelopeStages::new(Seconds::new(0.0), Seconds::new(1.0),
    ///     Normalized::MIN, Seconds::new(0.1));
    /// let design = EnvelopeDesign::new(&stages, SampleRate::new(1_000.0).unwrap());
    /// let mut note = Envelope::new(design);
    /// note.start(design);
    /// note.advance(Samples::new(500));
    /// note.release();
    /// note.recapture(); // the pedal goes down
    /// assert_eq!(note.stage(), EnvelopeStage::Decay);
    /// ```
    ///
    /// # Background
    ///
    /// General MIDI 2, section 3.3.7. Where a decibel decay ends above the sustain level (its
    /// floor) and the level is at or below that floor, there is no decay left, and the level moves
    /// to the sustain level over 5 ms. The section says to ignore the pedal for a release at or
    /// below the sustain level, and to leave a note that has not been released as it is.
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

    /// Makes the release, running or to come, last at most `time`.
    ///
    /// A running release carries on from its level and never slows.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{Envelope, EnvelopeDesign, EnvelopeStages};
    /// use tutti_units::{Normalized, SampleRate, Samples, Seconds};
    ///
    /// let stages = EnvelopeStages::new(Seconds::new(0.0), Seconds::new(0.0),
    ///     Normalized::MAX, Seconds::new(10.0));
    /// let design = EnvelopeDesign::new(&stages, SampleRate::new(1_000.0).unwrap());
    /// let mut envelope = Envelope::new(design);
    /// envelope.start(design);
    /// envelope.release_within(Seconds::new(0.01)); // voice stealing: be quick
    /// envelope.release();
    /// envelope.advance(Samples::new(10));
    /// assert!(envelope.is_idle());
    /// ```
    pub fn release_within(&mut self, time: Seconds) {
        self.base = self.base.with_release_within(time);
        self.design = self.design.with_release_within(time);
        if self.leg.stage() == EnvelopeStage::Release {
            self.enter(EnvelopeStage::Release, self.level());
        }
    }

    /// Takes new settings from this frame on, keeping the stage and level.
    ///
    /// The rules are under
    /// [changing while a stage runs](Self#a-design-that-changes-while-a-stage-runs). A design equal
    /// to the current one changes nothing, so sending it every block is harmless. It replaces what
    /// [`release_within`](Self::release_within) did to the old one. This never allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{Envelope, EnvelopeDesign, EnvelopeStages};
    /// use tutti_units::{Normalized, SampleRate, Samples, Seconds};
    ///
    /// let rate = SampleRate::new(1_000.0).unwrap();
    /// let at = |sustain| {
    ///     let stages = EnvelopeStages::new(Seconds::new(0.0), Seconds::new(0.0),
    ///         Normalized::new(sustain).unwrap(), Seconds::new(0.1));
    ///     EnvelopeDesign::new(&stages, rate)
    /// };
    /// let mut envelope = Envelope::new(at(1.0));
    /// envelope.start(at(1.0));
    /// envelope.retarget(at(0.5));
    /// assert_eq!(envelope.level().get(), 1.0); // no jump
    /// envelope.advance(Samples::new(5));
    /// assert_eq!(envelope.level().get(), 0.5);
    /// ```
    pub fn retarget(&mut self, design: EnvelopeDesign) {
        self.base = design;
        self.run_on(design.offset_by(&self.offsets), Change::Retarget);
    }

    /// Writes one level for each frame of `level`, driven by the signals.
    ///
    /// A rising gate starts the envelope from silence, delay included, if it is idle, and otherwise
    /// attacks from the current level. A falling gate releases at its first low frame. A rising
    /// trigger while the gate is high retriggers, unless the gate rose on that frame.
    ///
    /// Each frame takes its offsets first, then the gate and trigger, then writes the level. The
    /// output does not depend on how the frames are split into calls. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if a signal is shorter than `level`. Nothing runs then.
    ///
    /// # Examples
    ///
    /// A gate that is high for the first three frames:
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_dsp_synthesis::{
    ///     Envelope, EnvelopeDesign, EnvelopeSignals, EnvelopeStages,
    /// };
    /// use tutti_units::{Normalized, SampleRate, Seconds};
    ///
    /// let stages = EnvelopeStages::new(Seconds::new(0.002), Seconds::new(0.0),
    ///     Normalized::MAX, Seconds::new(0.0));
    /// let design = EnvelopeDesign::new(&stages, SampleRate::new(1_000.0).unwrap());
    /// let mut envelope = Envelope::new(design);
    ///
    /// let gate = [1.0f32, 1.0, 1.0, 0.0];
    /// let zeros = [0.0f32; 4];
    /// let none = Modulation { law: Offset::Linear, frames: &zeros };
    /// let signals = EnvelopeSignals {
    ///     gate: &gate,
    ///     trigger: &zeros,
    ///     attack: none,
    ///     decay: none,
    ///     sustain: none,
    ///     release: none,
    /// };
    /// let mut level = [0.0f32; 4];
    /// envelope.process(signals, &mut level).unwrap();
    /// assert_eq!(level, [0.0, 0.5, 1.0, 0.0]);
    /// ```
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

    /// Moves on by `frames`, as [`process`](Self::process) would with the inputs left as they were.
    ///
    /// The result is that of the same number of one-frame calls, bit for bit. An idle or sustaining
    /// envelope takes constant time. A moving one costs at most a bounded amount per stage, not per
    /// frame.
    ///
    /// Call it for the frames a voice skips. Skip only while the gate is low and the envelope idle,
    /// so that the next high gate is still a rising edge.
    ///
    /// See [`Envelope`] for an example.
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

    /// Returns the level now, from 0 (silent) to 1 (full).
    #[must_use]
    pub fn level(&self) -> Amplitude {
        Amplitude::clamped(self.leg.level_after(self.elapsed_at(self.count)))
    }

    /// Returns the stage the envelope is in.
    #[must_use]
    pub const fn stage(&self) -> EnvelopeStage {
        self.leg.stage
    }

    /// Returns `true` once the release has ended.
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        matches!(self.leg.stage, EnvelopeStage::Idle)
    }
}

#[cfg(test)]
mod tests;
