use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, db_to_gain};
use tutti_dsp_section::{DesignError, OnePoleState};
use tutti_units::{Ballistics, Db, Latency, SampleRate, Samples, Seconds, Tail};

use crate::Follower;
use crate::common::{MAX_THRESHOLD, clamp_db, moved, ramp_tail};
use crate::dynamics::instant;
use crate::error::{ControlsError, within};
use crate::follower::{DrivenPole, gain_floor};
use crate::loudness_meter::{LoudnessMeter, SHORT_TERM_HOPS};
use crate::weights::ChannelWeights;

/// The controls of a [`Leveller`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LevellerControls {
    /// The short-term loudness, in LKFS, the output is moved to. The default is -23 LKFS, the
    /// Target Level of EBU R128-2020, recommendation h (-23.0 LUFS).
    pub target: Db,
    /// The most the gain adds, from 0 to [`MAX_RANGE`](Self::MAX_RANGE) dB.
    pub max_boost: Db,
    /// The most the gain removes, from 0 to [`MAX_RANGE`](Self::MAX_RANGE) dB.
    pub max_cut: Db,
    /// The short-term loudness, in LKFS, under which the gain does not rise: a silence between
    /// programmes is not lifted.
    pub gate: Db,
    /// `attack` is how quickly the gain is turned down when the programme gets louder; `release`,
    /// how quickly it is turned up when it gets quieter. Both are time constants.
    pub times: Ballistics,
}

impl LevellerControls {
    /// The most the boost or the cut reaches: 60 dB, a gain of 1000.
    pub const MAX_RANGE: Db = Db::new(60.0);
}

impl Default for LevellerControls {
    /// EBU R128's programme loudness, -23 LKFS, with up to 12 dB of boost and 12 dB of cut, a gate at
    /// -50 LKFS, a 0.5 s attack and a 2 s release.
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

/// The per-frame offsets a [`Leveller`] adds to its controls, in the audio's float. All six are
/// required: a control that nothing drives takes a signal of zeros, which leaves the control's value
/// as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](Leveller::process) refuses a shorter one and renders nothing.
///
/// Each frame's offset is added by its law to the control's value and the sum is clamped into the
/// control's domain. An offset is never smoothed by itself: the gain still moves toward the aim the
/// frame's controls give with the frame's times. A frame that is not finite, or whose result is not
/// finite, is an offset of 0.
#[derive(Clone, Copy, Debug)]
pub struct LevellerSignals<'a, F> {
    /// The offset of the target, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it). The sum is clamped into [`MAX_THRESHOLD`] either way.
    pub target: Modulation<'a, F>,
    /// The offset of the most boost, in dB, clamped into 0 to
    /// [`MAX_RANGE`](LevellerControls::MAX_RANGE).
    pub max_boost: Modulation<'a, F>,
    /// The offset of the most cut, in dB, clamped as `max_boost`.
    pub max_cut: Modulation<'a, F>,
    /// The offset of the gate, in dB, clamped as `target`.
    pub gate: Modulation<'a, F>,
    /// The offset of the time constant of [`LevellerControls::times`]' `attack` (the gain falling),
    /// in [`Octaves`](tutti_dsp_interpolation::Offset::Octaves), as
    /// [`DynamicsSignals::attack`](crate::DynamicsSignals::attack). The sum is clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The offset of the `release` time constant (the gain rising), as for `attack`.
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

/// An automatic gain control of any width that moves the programme to a target loudness: one gain
/// from the short-term loudness of the K-weighted, channel-weighted sum, applied to every channel.
/// The gain turns up or down slowly toward the target, within a boost and a cut.
///
/// The leveller measures the loudness of its **input** as BS.1770 does (a [`LoudnessMeter`]'s
/// weighting and hops of 100 ms, over the last 3 s, or fewer in the first 3 s), and at each hop aims the
/// gain at `target - loudness`, within the boost and the cut. A [`Follower`] moves the gain toward its
/// aim, in dB: the release while it rises, the attack while it falls, and it does not rise toward an
/// aim while the loudness is under the gate or before a first reading. The gain is linked across
/// channels.
///
/// The gain in force and the loudness read are [`gain`](Self::gain) and
/// [`short_term`](Self::short_term). There is no latency (the measurement is of the signal being
/// shaped, so the gain lags the programme). Its output is silent as soon as its signal is, but its gain keeps moving
/// after, and [`tail`](Self::tail) says for how long. A frame whose K-weighted value is not finite
/// counts for nothing, as in the meter. Nothing allocates after construction.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{
///     ChannelWeight, ChannelWeights, Leveller, LevellerControls, LevellerSignals,
/// };
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::SampleRate;
///
/// let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
/// let mut leveller = Leveller::<f32>::new(SampleRate::HZ_48000, &weights).unwrap();
/// leveller.retarget(&LevellerControls::default()).unwrap();
///
/// let input = [0.01f32; 4_800];
/// let mut output = [0.0f32; 4_800];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing drives the controls.
/// let zeros = vec![0.0f32; 4_800];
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
/// // A quiet programme is read after its first 100 ms and lifted from then on.
/// assert!(leveller.short_term().is_some());
/// ```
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
    /// The gain the last frame applied, in dB and as an amplitude: a gain that did not move reuses it.
    applied: (F, F),
    aim: Aim<F>,
    /// The short-term loudness at the last hop, or `None` before the first.
    loudness: Option<Db>,
    hops: u64,
    /// Whether an offset of the last call moved a control.
    modulated: bool,
}

impl<F: Float> Leveller<F> {
    /// A leveller at `rate` over channels weighted by `weights`, at [`LevellerControls::default`] and
    /// 0 dB. Allocates. Do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// [`DesignError`] when `rate` has no K-weighting (under 3.4 kHz).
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

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.meter.width()
    }

    /// Back to silence: the weighting's state and the window empty, the gain at 0 dB, no reading.
    /// The position in the hop of 100 ms keeps its value, so that `reset` and then
    /// [`advance`](Self::advance) leave the hops on the frames a run of silence puts them.
    /// Allocates nothing.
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

    /// Whether the leveller has come to rest on silence: one more frame of it changes no state but the
    /// position in the hop of 100 ms ([`advance`](Self::advance) moves that; the head of the window's
    /// ring is a slot no reading shows), so that a stretch of silence leaves the leveller as it is, bit
    /// for bit, and a node that has run silence until this is true can report idle and skip, calling
    /// `advance` with the frames it skipped. The window holds only silence, the weighting's ring has
    /// ended (every state is 0), the loudness read and the aim are those of the empty
    /// window, and the gain, with the remainder its pole keeps, is a fixed point of a step toward the
    /// aim (or does not step: a gain under an aim it may not rise to stays). A gain over its aim
    /// falls to it for as long as the pole takes ([`tail`](Self::tail)), and is at rest on landing.
    /// The count of hops the window has completed and the blocks its meter drops move on, and nothing
    /// reads them here. Costs a pass over the states and the window's 30 hops, and allocates
    /// nothing. The frames of silence are at offsets of zero ([`LevellerSignals`]); a caller that
    /// drives a control does not skip.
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

    /// Moves the hop grid on as `frames` frames of silence would, for a leveller that is
    /// [`at rest`](Self::is_at_rest): the gain, the window and the weighting stay, and the position in
    /// the hop of 100 ms moves, so that the hops of the sound that comes back fall where a run of that
    /// silence puts them. A leveller that skips a stretch of silence calls it with the frames it
    /// skipped. The frames are of offsets of zero, so it takes no signal, whatever the offsets of
    /// the last call were. Allocates nothing.
    pub fn advance(&mut self, frames: Samples) {
        self.meter.window_mut().advance(frames.get());
    }

    /// Aims at `controls`: a target or a range that moves takes effect at the next frame, and the
    /// gain follows it at the new times. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a target, gate, boost or cut that is not finite and
    /// [`ControlsError::OutOfRange`] for a target or gate outside 400 dB either way
    /// ([`MAX_THRESHOLD`]) or a boost or a cut outside 0 to 60 dB
    /// ([`LevellerControls::MAX_RANGE`]). Nothing changes then.
    /// [`retarget_clamped`](Self::retarget_clamped) moves the controls into their ranges instead
    /// of refusing them.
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

    /// As [`retarget`](Self::retarget) with the target and the gate moved into 400 dB either way
    /// ([`MAX_THRESHOLD`]) and the boost and the cut into 0 to 60 dB
    /// ([`LevellerControls::MAX_RANGE`]), so no controls are refused. A control that is NaN reads
    /// as 0 dB. Controls that [`retarget`](Self::retarget) accepts take effect as they do there.
    /// Allocates nothing.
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

    /// The short-term loudness of the input, in LKFS, as of the last completed hop of 100 ms (over
    /// the last 3 s, or all of the first 3 s); `None` until the first hop. It is the loudness before
    /// the gain.
    #[must_use]
    pub fn short_term(&self) -> Option<Db> {
        self.loudness
    }

    /// The gain in force, in dB.
    #[must_use]
    pub fn gain(&self) -> Db {
        Db::new(self.gain.get().into())
    }

    /// No latency: the gain follows the programme it measures.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the signal goes silent the gain keeps moving, to `floor`: the 3 s window the
    /// loudness is read over takes to empty, or the frames the gain takes to cover all but `floor`
    /// of its distance to its aim, whichever is longer. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// The aim changes at each hop of 100 ms while a hop of the programme is in the window, and
    /// only upward (the loudness it is read from only falls), until the window is empty: 31 hops,
    /// the 30 it holds and the one the signal stopped in. A gain that is under its aim rises while
    /// the loudness is over the gate and stops when the window is empty, whose silence is under any
    /// gate. A gain that is over its aim (the cut a louder programme asked for, or a boost the
    /// controls now cap) falls with the follower's release pole, the time of
    /// [`LevellerControls::times`]' `attack`, whatever the window holds: `ceil(ln(floor) /
    /// ln(decay))` frames and one more, past `floor` as
    /// [`Dynamics::tail`](crate::Dynamics::tail) counts a gain's distance: from the boost and the
    /// cut together, the farthest a gain can be from its aim (more after controls left it outside
    /// them), with the most boost as the lift at rest. A gain that is nearer its aim takes less.
    ///
    /// The tail is of the gain: the output is silent as soon as its input is.
    ///
    /// The figure is for offsets of zero. After a call in which an offset moved a control
    /// ([`LevellerSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    /// [`reset`](Self::reset): the offsets set the aim and the times frame by frame.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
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

    /// Where the gain aims at frame `i` of `signals`: the set aim where no offset of the target, the
    /// range or the gate moves.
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

    /// One frame of the gain, as an amplitude: the `follower`'s step toward the `aim`, none where the
    /// aim is above the gain and may not be risen to.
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

    /// Runs the block's input into its output, scaled by the gain; the meter reads the input, and
    /// the gain is aimed at each hop of 100 ms, so the output is the same however the signal is
    /// split into blocks. `signals` offset the target, the range, the gate and the times frame by
    /// frame ([`LevellerSignals`]). A call whose offsets are all zero reads no signal. Allocates
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the weights' or a signal is shorter than
    /// the block. Nothing is processed then.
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

#[cfg(test)]
mod tests;
