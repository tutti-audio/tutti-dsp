use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, db_to_gain};
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_section::{DesignError, OnePoleState};
use tutti_units::{Ballistics, Db, Latency, SampleRate, Samples, Seconds, Tail};

use crate::Follower;
use crate::common::{MAX_THRESHOLD, clamp_db, moved, ramp_tail};
use crate::dynamics::instant;
use crate::error::{ControlsError, within};
use crate::follower::{DrivenPole, gain_floor};
use crate::loudness_meter::{LoudnessMeter, SHORT_TERM_HOPS};
use crate::weights::ChannelWeights;

/// The settings of a [`Leveller`].
///
/// Loudness is in LKFS (also written LUFS), decibels of loudness as broadcasters measure it. See
/// [`Leveller`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LevellerControls {
    /// The loudness the output is moved toward, in LKFS.
    ///
    /// It is the loudness of the last 3 seconds (the *short-term* loudness). The default is -23,
    /// the target of EBU R128-2020, recommendation h.
    pub target: Db,
    /// The most the gain adds, from 0 to [`MAX_RANGE`](Self::MAX_RANGE) dB.
    pub max_boost: Db,
    /// The most the gain removes, from 0 to [`MAX_RANGE`](Self::MAX_RANGE) dB.
    pub max_cut: Db,
    /// The loudness, in LKFS, under which the gain does not rise.
    ///
    /// It stops the leveller from turning up the noise in a pause.
    pub gate: Db,
    /// How fast the gain moves, as time constants.
    ///
    /// The attack is used when the gain turns down, because the sound got louder, and the release
    /// when it turns up.
    pub times: Ballistics,
}

impl LevellerControls {
    /// The largest boost or cut: 60 dB, a factor of 1000.
    pub const MAX_RANGE: Db = Db::new(60.0);
}

impl Default for LevellerControls {
    /// EBU R128's target of -23 LKFS, up to 12 dB of boost and cut, a -50 LKFS gate, a 0.5 s attack
    /// and a 2 s release.
    fn default() -> Self {
        Self {
            target: Db::new(-23.0),
            max_boost: Db::new(12.0),
            max_cut: Db::new(12.0),
            gate: Db::new(-50.0),
            times: Ballistics::new(Seconds::new(0.5), Seconds::new(2.0))
                .expect("the default times are finite and not negative"),
        }
    }
}

/// Changes to a [`Leveller`]'s settings, one value per frame.
///
/// All six fields are required. A setting that nothing moves takes a signal of zeros, which leaves
/// it exactly as it is. A signal must be at least as long as the block.
///
/// Each value is added to the setting and the sum is clamped to the setting's range. Values are not
/// smoothed: the gain still moves at the frame's times. A frame that is not finite, or whose result
/// is not finite, counts as 0.
#[derive(Clone, Copy, Debug)]
pub struct LevellerSignals<'a, F> {
    /// The change of the target, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum stays within [`MAX_THRESHOLD`] either way.
    pub target: Modulation<'a, F>,
    /// The change of the most boost, in dB, kept within 0 to
    /// [`MAX_RANGE`](LevellerControls::MAX_RANGE).
    pub max_boost: Modulation<'a, F>,
    /// The change of the most cut, used as [`max_boost`](Self::max_boost) is.
    pub max_cut: Modulation<'a, F>,
    /// The change of the gate, used as [`target`](Self::target) is.
    pub gate: Modulation<'a, F>,
    /// The change of the attack time, best given in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// It is read as [`DynamicsSignals::attack`](crate::DynamicsSignals::attack) is. The sum is
    /// clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The change of the release time, used as [`attack`](Self::attack) is.
    pub release: Modulation<'a, F>,
}

impl<F: Float> LevellerSignals<'_, F> {
    /// Refuses a signal shorter than `frames`.
    fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        self.target.check(frames)?;
        self.max_boost.check(frames)?;
        self.max_cut.check(frames)?;
        self.gate.check(frames)?;
        self.attack.check(frames)?;
        self.release.check(frames)
    }

    /// Whether no frame of the first `frames` moves anything.
    fn is_zero(&self, frames: Samples) -> bool {
        self.target.is_zero(frames)
            && self.max_boost.is_zero(frames)
            && self.max_cut.is_zero(frames)
            && self.gate.is_zero(frames)
            && self.attack.is_zero(frames)
            && self.release.is_zero(frames)
    }
}

/// The controls in the leveller's form.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings<F> {
    target: f64,
    max_boost: f64,
    max_cut: f64,
    gate: f64,
    /// The time constants of `controls`, which the offsets are added to.
    times: Ballistics,
    /// The follower on the gain: its rising pole is the release.
    follower: Follower<F>,
}

/// Where the gain aims: the dB it moves toward and whether it may rise there (it may not before the
/// first reading or under the gate).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Aim<F> {
    target: F,
    may_rise: bool,
}

/// An automatic volume control: it turns the signal up or down toward a target loudness.
///
/// Use it to make quiet and loud speakers sound alike, or to bring programmes to the same level. It
/// works slowly, like a hand on a fader, unlike a compressor which follows each syllable.
///
/// It measures the loudness of its **input** as ITU-R BS.1770 does, over the last 3 s, ten times a
/// second. It then moves one gain, for all channels, toward `target - loudness`, within the boost
/// and the cut.
///
/// # Examples
///
/// A quiet tone is lifted toward the target:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights, Leveller, LevellerSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::SampleRate;
///
/// let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
/// let mut leveller = Leveller::<f32>::new(SampleRate::HZ_48000, &weights).unwrap();
///
/// // A quarter of a second of a quiet 1 kHz tone.
/// let input: Vec<f32> = (0..12_000)
///     .map(|n| 0.01 * (std::f32::consts::TAU * n as f32 / 48.0).sin())
///     .collect();
/// let mut output = vec![0.0f32; 12_000];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = vec![0.0f32; 12_000];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = LevellerSignals {
///     target: still,
///     max_boost: still,
///     max_cut: still,
///     gate: still,
///     attack: still,
///     release: still,
/// };
/// leveller.process(signals, &mut block).unwrap();
///
/// // The input reads about -43 LKFS, under the -23 target, so the gain rises.
/// assert!(leveller.short_term().is_some());
/// assert!(leveller.short_term().unwrap().get() < -40.0);
/// assert!(leveller.gain().get() > 0.0);
/// ```
///
/// # Settings and timing
///
/// [`LevellerControls`] says the target and how far and fast the gain may move. It does not rise
/// while the loudness is under the gate, or before the first reading.
///
/// There is no latency, so the gain lags the programme. The output is silent as soon as the input
/// is, but the gain keeps moving, and [`gain_tail`](Self::gain_tail) says for how long. A frame
/// that is not finite after the loudness filter counts for nothing. Only [`new`](Self::new) and
/// cloning allocate.
#[derive(Clone, Debug)]
pub struct Leveller<F: Float> {
    rate: SampleRate,
    meter: LoudnessMeter<F>,
    settings: Settings<F>,
    /// The gain in dB.
    gain: OnePoleState<F>,
    /// The farthest, in dB, the gain may have to cover where the controls or an offset have left it
    /// outside their boost and cut, since the last reset.
    carried: F,
    /// The gain the last frame applied, in dB and as an amplitude: a gain that did not move reuses
    /// it.
    applied: (F, F),
    aim: Aim<F>,
    /// The short-term loudness at the last hop, or `None` before the first.
    loudness: Option<Db>,
    hops: u64,
    /// Whether an offset of the last call moved a control.
    modulated: bool,
}

impl<F: Float> Leveller<F> {
    /// Creates a leveller at `rate` for the channels of `weights`, with the default settings and 0
    /// dB.
    ///
    /// It allocates, so do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError`] if `rate` is under about 3.4 kHz, too low for the loudness filter.
    ///
    /// See [`Leveller`] for an example.
    pub fn new(rate: SampleRate, weights: &ChannelWeights) -> Result<Self, DesignError> {
        let mut leveller = Self {
            rate,
            meter: LoudnessMeter::new(rate, weights)?,
            settings: Settings {
                target: 0.0,
                max_boost: 0.0,
                max_cut: 0.0,
                gate: 0.0,
                times: instant(),
                follower: Follower::HOLD,
            },
            gain: OnePoleState::ZERO,
            carried: F::ZERO,
            applied: (F::ZERO, F::ONE),
            aim: Aim {
                target: F::ZERO,
                may_rise: false,
            },
            loudness: None,
            hops: 0,
            modulated: false,
        };
        leveller.retarget_clamped(&LevellerControls::default());
        Ok(leveller)
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.meter.width()
    }

    /// Forgets everything: no loudness reading, and the gain at 0 dB.
    ///
    /// The position in the 100 ms step is kept, so [`advance`](Self::advance) still lines up. It
    /// does not allocate.
    pub fn reset(&mut self) {
        let window = self.meter.window();
        let into = window.hop() - window.frames_to_hop();
        self.meter.reset();
        self.meter.window_mut().advance(into);
        self.gain = OnePoleState::ZERO;
        self.carried = F::ZERO;
        self.applied = (F::ZERO, F::ONE);
        self.loudness = None;
        self.hops = 0;
        self.aim = self.aimed();
        self.modulated = false;
    }

    /// Returns `true` if more silence would change nothing, so you may skip it.
    ///
    /// The 3 s window is full of silence, the filter has stopped ringing and the gain has arrived,
    /// or may not move. If you skip silence, call [`advance`](Self::advance) with the number of
    /// frames skipped. This assumes no per-frame changes.
    ///
    /// # Current implementation
    ///
    /// A gain above its aim is at rest only once it has landed, for as long as
    /// [`gain_tail`](Self::gain_tail) says. The call costs a pass over the filter states and the
    /// window, and does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights, Leveller, LevellerSignals};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
    /// let mut leveller = Leveller::<f32>::new(SampleRate::HZ_48000, &weights).unwrap();
    /// assert!(!leveller.is_at_rest()); // it has not heard 3 s of silence yet
    ///
    /// let silence = vec![0.0f32; 4 * 48_000];
    /// let mut output = silence.clone();
    /// let mut block = Block::new(Planes::mono(&silence), PlanesMut::mono(&mut output)).unwrap();
    /// let still = Modulation { law: Offset::Linear, frames: &silence };
    /// let signals = LevellerSignals {
    ///     target: still,
    ///     max_boost: still,
    ///     max_cut: still,
    ///     gate: still,
    ///     attack: still,
    ///     release: still,
    /// };
    /// leveller.process(signals, &mut block).unwrap();
    ///
    /// assert!(leveller.is_at_rest());
    /// leveller.advance(Samples::new(48_000)); // one more second, skipped
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        let window = self.meter.window();
        if !self.meter.is_at_rest() || self.loudness != window.loudness_over(SHORT_TERM_HOPS) {
            return false;
        }
        if self.aim != self.aimed() || self.applied.0 != self.gain.get() {
            return false;
        }
        let value = self.gain.get();
        let mut next = self.gain;
        if (self.aim.target > value && self.aim.may_rise) || self.aim.target < value {
            self.settings.follower.step(&mut next, self.aim.target);
        }
        next == self.gain
    }

    /// Moves the leveller on by `frames` of silence without processing them.
    ///
    /// Only call it when [`is_at_rest`](Self::is_at_rest) is `true`. The loudness is read every 100
    /// ms, and this keeps those readings on the frames they would have had. It does not allocate.
    ///
    /// See [`is_at_rest`](Self::is_at_rest) for an example.
    pub fn advance(&mut self, frames: Samples) {
        self.meter.window_mut().advance(frames.get());
    }

    /// Changes the settings.
    ///
    /// A new target or range applies from the next frame, and the gain follows at the new times. It
    /// does not allocate. [`retarget_clamped`](Self::retarget_clamped) moves bad values into range
    /// instead.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] if the target, gate, boost or cut is not finite.
    /// Returns [`ControlsError::OutOfRange`] if the target or gate is past [`MAX_THRESHOLD`] either
    /// way, or the boost or cut is outside 0 to [`MAX_RANGE`](LevellerControls::MAX_RANGE). Nothing
    /// changes then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights, Leveller, LevellerControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
    /// # let mut leveller = Leveller::<f32>::new(SampleRate::HZ_48000, &weights).unwrap();
    /// let wild = LevellerControls { max_boost: Db::new(90.0), ..LevellerControls::default() };
    /// assert!(leveller.retarget(&wild).is_err());
    /// let streaming = LevellerControls { target: Db::new(-16.0), ..LevellerControls::default() };
    /// assert!(leveller.retarget(&streaming).is_ok());
    /// ```
    pub fn retarget(&mut self, controls: &LevellerControls) -> Result<(), ControlsError> {
        let level = |control, db: Db| {
            within(
                control,
                db.get(),
                -MAX_THRESHOLD.get(),
                MAX_THRESHOLD.get(),
                "within 400 dB either way",
            )
        };
        let target = level("target", controls.target)?;
        let gate = level("gate", controls.gate)?;
        let max = LevellerControls::MAX_RANGE.get();
        let max_boost = within(
            "max_boost",
            controls.max_boost.get(),
            0.0,
            max,
            "within 0 to 60 dB",
        )?;
        let max_cut = within(
            "max_cut",
            controls.max_cut.get(),
            0.0,
            max,
            "within 0 to 60 dB",
        )?;
        self.adopt(controls, [target, gate, max_boost, max_cut]);
        Ok(())
    }

    /// Changes the settings, moving a bad value into range instead of refusing it.
    ///
    /// A NaN reads as 0 dB. Good settings act as with [`retarget`](Self::retarget). It does not
    /// allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights, Leveller, LevellerControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
    /// # let mut leveller = Leveller::<f32>::new(SampleRate::HZ_48000, &weights).unwrap();
    /// let wild = LevellerControls { max_boost: Db::new(90.0), ..LevellerControls::default() };
    /// leveller.retarget_clamped(&wild); // the boost stops at 60 dB
    /// ```
    pub fn retarget_clamped(&mut self, controls: &LevellerControls) {
        let level = |db: Db| clamp_db(db, -MAX_THRESHOLD, MAX_THRESHOLD).get();
        let range = |db: Db| clamp_db(db, Db::UNITY, LevellerControls::MAX_RANGE).get();
        self.adopt(
            controls,
            [
                level(controls.target),
                level(controls.gate),
                range(controls.max_boost),
                range(controls.max_cut),
            ],
        );
    }

    /// Takes `controls` whose target, gate, boost and cut, in dB and in that order, are in range.
    fn adopt(&mut self, controls: &LevellerControls, [target, gate, max_boost, max_cut]: [f64; 4]) {
        // The follower's rising pole is the gain recovering, the release.
        let times = Ballistics::clamped(controls.times.release(), controls.times.attack());
        self.settings = Settings {
            target,
            max_boost,
            max_cut,
            gate,
            times: controls.times,
            follower: Follower::new(times, self.rate),
        };
        self.aim = self.aimed();
        self.carry();
    }

    /// Keeps the distance the gain may have to cover where the controls or an offset have left it
    /// outside their boost and cut.
    fn carry(&mut self) {
        let gain = Into::<f64>::into(self.gain.get());
        let (boost, cut) = (self.settings.max_boost, self.settings.max_cut);
        if gain > boost || gain < -cut {
            self.carried = self
                .carried
                .max(F::from_design(gain.abs() + boost.max(cut)));
        }
    }

    /// Returns the loudness of the input, in LKFS, before the gain.
    ///
    /// It covers the last 3 s, or all of the first 3 s, and is updated every 100 ms. It is `None`
    /// until the first 100 ms are complete.
    ///
    /// See [`Leveller`] for an example.
    #[must_use]
    pub fn short_term(&self) -> Option<Db> {
        self.loudness
    }

    /// Returns the gain now, in dB.
    ///
    /// See [`Leveller`] for an example.
    #[must_use]
    pub fn gain(&self) -> Db {
        Db::new(self.gain.get().into())
    }

    /// Returns no latency: the gain follows the sound it measures.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the gain keeps moving after the input goes silent, to within `floor`.
    ///
    /// It is the longer of the 3 s it takes the loudness window to empty, and the time the gain
    /// takes to arrive. `floor` is usually [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR). The output
    /// itself is silent as soon as the input is.
    ///
    /// It returns [`Tail::Unknown`] after a call in which a signal moved a setting, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// # Examples
    ///
    /// A new leveller still counts the 3 s window:
    ///
    /// ```
    /// # use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights, Leveller, LevellerControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
    /// # let mut leveller = Leveller::<f32>::new(SampleRate::HZ_48000, &weights).unwrap();
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// let Tail::Finite(frames) = leveller.gain_tail(TAIL_FLOOR) else { panic!() };
    /// assert!(frames.get() >= 3 * 48_000);
    /// ```
    // The aim changes at each hop of 100 ms while a hop of the programme is in the window, and
    // only upward (the loudness it is read from only falls), until the window is empty: 31 hops,
    // the 30 it holds and the one the signal stopped in. A gain that is under its aim rises while
    // the loudness is over the gate and stops when the window is empty, whose silence is under any
    // gate. A gain that is over its aim (the cut a louder programme asked for, or a boost the
    // controls now cap) falls with the follower's release pole, the time of
    // [`LevellerControls::times`]' `attack`, whatever the window holds: `ceil(ln(floor) /
    // ln(decay))` frames and one more, past `floor` as
    // [`Dynamics::tail`](crate::Dynamics::tail) counts a gain's distance: from the boost and the
    // cut together, the farthest a gain can be from its aim (more after controls left it outside
    // them), with the most boost as the lift at rest. A gain that is nearer its aim takes less.
    #[must_use]
    pub fn gain_tail(&self, floor: Db) -> Tail {
        if self.modulated {
            return Tail::Unknown;
        }
        let window = ramp_tail(Samples::new(
            self.meter.window().hop() * (SHORT_TERM_HOPS + 1),
        ));
        let (boost, cut) = (self.settings.max_boost, self.settings.max_cut);
        let travel = (boost + cut).max(self.carried.into());
        let followed = gain_floor(floor, travel, boost);
        window.max(self.settings.follower.release_tail(followed))
    }

    /// Where the gain aims for the loudness read and the settings.
    fn aimed(&self) -> Aim<F> {
        let s = &self.settings;
        self.aim_for(s.target, s.max_boost, s.max_cut, s.gate)
    }

    /// Where the gain aims for the loudness read, a `target`, a range and a `gate`: `target - L`
    /// within the range, and not rising before a reading or under the gate.
    fn aim_for(&self, target: f64, max_boost: f64, max_cut: f64, gate: f64) -> Aim<F> {
        let Some(loudness) = self.loudness else {
            return Aim {
                target: F::ZERO,
                may_rise: false,
            };
        };
        let wanted = (target - loudness.get()).clamp(-max_cut, max_boost);
        Aim {
            target: F::from_design(wanted),
            may_rise: loudness.get() >= gate,
        }
    }

    /// Where the gain aims at frame `i` of `signals`: the set aim where no offset of the target,
    /// the range or the gate moves.
    #[inline]
    fn aim_at(&self, signals: &LevellerSignals<'_, F>, i: usize) -> Aim<F> {
        let s = &self.settings;
        let level = MAX_THRESHOLD.get();
        let range = LevellerControls::MAX_RANGE.get();
        let target = moved(&signals.target, s.target, i, -level, level);
        let max_boost = moved(&signals.max_boost, s.max_boost, i, 0.0, range);
        let max_cut = moved(&signals.max_cut, s.max_cut, i, 0.0, range);
        let gate = moved(&signals.gate, s.gate, i, -level, level);
        if target.is_none() && max_boost.is_none() && max_cut.is_none() && gate.is_none() {
            return self.aim;
        }
        self.aim_for(
            target.unwrap_or(s.target),
            max_boost.unwrap_or(s.max_boost),
            max_cut.unwrap_or(s.max_cut),
            gate.unwrap_or(s.gate),
        )
    }

    /// One frame of the gain, as an amplitude: the `follower`'s step toward the `aim`, none where
    /// the aim is above the gain and may not be risen to.
    #[inline]
    fn gain_frame(&mut self, aim: Aim<F>, follower: Follower<F>) -> F {
        let value = self.gain.get();
        let climbs = aim.target > value;
        if (climbs && aim.may_rise) || aim.target < value {
            follower.step(&mut self.gain, aim.target);
        }
        let db = self.gain.get();
        if db != self.applied.0 {
            self.applied = (db, db_to_gain(db));
        }
        self.applied.1
    }

    /// Turns the block's input into its output, scaled by the gain.
    ///
    /// `signals` moves the settings frame by frame ([`LevellerSignals`]). The result is the same
    /// however the sound is cut into blocks. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not those of the weights, or a signal
    /// is shorter than the block. Nothing is processed then.
    ///
    /// See [`Leveller`] for an example.
    pub fn process(
        &mut self,
        signals: LevellerSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.meter.width();
        block.check_channels(width, width)?;
        signals.check(block.frames())?;
        let driven = self.modulated;
        self.modulated = !signals.is_zero(block.frames());
        if driven && !self.modulated {
            self.carry();
        }
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let follower = self.settings.follower;
        // The follower's rising pole is the release, its falling one the attack.
        let times = self.settings.times;
        let mut falling = DrivenPole::new(
            follower.release_pole(),
            times.attack(),
            Seconds::ZERO,
            self.rate,
        );
        let mut rising = DrivenPole::new(
            follower.attack_pole(),
            times.release(),
            Seconds::ZERO,
            self.rate,
        );
        let mut start = 0;
        while start < frames {
            // A segment ends where a hop does, so the aim changes at the same frame whatever the
            // block.
            let n = (frames - start).min(self.meter.window().frames_to_hop());
            let end = start + n;
            self.meter.process(&input.slice(start..end))?;
            for i in start..end {
                let g = if self.modulated {
                    let frame = Follower::from_poles(
                        rising.pole_at(&signals.release, i),
                        falling.pole_at(&signals.attack, i),
                    );
                    self.gain_frame(self.aim_at(&signals, i), frame)
                } else {
                    self.gain_frame(self.aim, follower)
                };
                for c in 0..width.count() {
                    output.plane_mut(c)[i] = input.plane(c)[i] * g;
                }
            }
            if self.meter.window().completed() != self.hops {
                self.hops = self.meter.window().completed();
                self.loudness = self.meter.window().loudness_over(SHORT_TERM_HOPS);
                self.aim = self.aimed();
            }
            start = end;
        }
        Ok(())
    }
}

/// A leveller keeps the gain it arrived at, so no count of silent frames makes it what one that
/// heard only silence is: its tail is [`Tail::Unknown`], and
/// [`gain_tail`](Leveller::gain_tail) says how long the gain keeps moving. A runner goes by
/// [`is_at_rest`](StatefulProcessor::is_at_rest), and `reset` leaves it as new.
impl<F: Float> StatefulProcessor for Leveller<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, _floor: Db) -> Tail {
        Tail::Unknown
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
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
