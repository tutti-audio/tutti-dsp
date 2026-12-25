use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Ramp, RampBlock, db_to_gain};
use tutti_dsp_section::OnePoleState;
use tutti_units::{Ballistics, CompressionRatio, Db, Latency, SampleRate, Samples, Seconds, Tail};

use crate::Follower;
use crate::common::{
    MAX_RANGE, MAX_THRESHOLD, UNDER_FLOOR, clamp_db, for_chunks, level_db, moved, ramp_tail,
    scale_by_gains,
};
use crate::dynamics::instant;
use crate::error::{ControlsError, within};
use crate::follower::DrivenPole;
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// The controls of a [`Gate`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GateControls {
    /// The key level at or above which the gate opens.
    pub threshold: Db,
    /// How fast the gate opens (attack, a time constant toward fully open) and closes (release,
    /// toward the closed gain).
    pub times: Ballistics,
    /// How long the gate stays open after the key falls under the threshold, in whole frames
    /// (floored). It stops a gate chattering on a key that hovers at the threshold.
    pub hold: Seconds,
    /// The gain of a closed gate, from 0 dB (the gate does nothing) down to -400 dB (silence). It
    /// ramps to a new value.
    pub range: Db,
    /// The expander's ratio: a closed gate's gain falls `ratio - 1` dB for each dB the key is under
    /// the threshold, down to the range. 1 or more, or `None` (the default) for no limit: a full
    /// gate, whose closed gain is `range` at every level under the threshold. With the `serde`
    /// feature a `None` saves as `null`; a missing field is an error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub ratio: Option<CompressionRatio>,
    /// The filter the detector reads the key through.
    pub key_filter: KeyFilter,
}

impl Default for GateControls {
    /// A gate that passes everything: threshold -40 dB, instant times, no hold, a range of 0 dB, no
    /// ratio limit (`None`, a full gate) and no key filter.
    fn default() -> Self {
        Self {
            threshold: Db::new(-40.0),
            times: Ballistics::new(Seconds::ZERO, Seconds::ZERO)
                .expect("zero times are finite and not negative"),
            hold: Seconds::ZERO,
            range: Db::UNITY,
            ratio: None,
            key_filter: KeyFilter::Off,
        }
    }
}

/// The per-frame offsets a [`Gate`] adds to its controls, in the audio's float. All five are
/// required: a control that nothing drives takes a signal of zeros, which leaves the control's value
/// as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](Gate::process) refuses a shorter one and renders nothing.
///
/// Each frame's offset is added by its law to the control's value at that frame (the range's after
/// its ramp) and the sum is clamped into the control's domain. An offset is never smoothed. A frame
/// that is not finite, or whose result is not finite, is an offset of 0.
///
/// The ratio has no signal.
#[derive(Clone, Copy, Debug)]
pub struct GateSignals<'a, F> {
    /// The offset of the threshold, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it). The sum is clamped into [`MAX_THRESHOLD`] either way.
    pub threshold: Modulation<'a, F>,
    /// The offset of the attack time constant, in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves), as
    /// [`DynamicsSignals::attack`](crate::DynamicsSignals::attack). The sum is clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The offset of the release time constant, as for `attack`.
    pub release: Modulation<'a, F>,
    /// The offset of the hold, in seconds ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it). The sum is clamped to 0 or more. A frame's hold is the one an open frame starts.
    pub hold: Modulation<'a, F>,
    /// The offset of the range, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it). The sum is clamped into 0 to -400 dB ([`MAX_RANGE`]).
    pub range: Modulation<'a, F>,
}

impl<F: Float> GateSignals<'_, F> {
    /// Refuses a signal shorter than `frames`.
    fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        self.threshold.check(frames)?;
        self.attack.check(frames)?;
        self.release.check(frames)?;
        self.hold.check(frames)?;
        self.range.check(frames)
    }

    /// Whether no frame of the first `frames` moves anything.
    fn is_zero(&self, frames: Samples) -> bool {
        self.threshold.is_zero(frames)
            && self.attack.is_zero(frames)
            && self.release.is_zero(frames)
            && self.hold.is_zero(frames)
            && self.range.is_zero(frames)
    }
}

/// The controls of a gate, checked and in the gate's float.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Design<F> {
    /// The threshold in dB, the hold in seconds and the times, which the offsets are added to.
    base_threshold: f64,
    base_hold: f64,
    times: Ballistics,
    threshold_db: F,
    /// The threshold as an amplitude.
    threshold: F,
    /// A threshold at or under [`Db::FLOOR`] opens on silence.
    silence_opens: bool,
    follower: Follower<F>,
    hold: usize,
    range: F,
    /// The ratio less 1, or `None` for a ratio with no limit.
    slope: Option<F>,
}

/// The fraction of the way from `range` (an amplitude) to unity at which a downward expander's
/// gain `10^(-slope * under / 20)` sits for a key `under` dB under the threshold, 0 where the gain
/// is at or under the range.
#[inline]
fn expander_fraction<F: Float>(slope: F, under: F, range: F) -> F {
    if range >= F::ONE {
        return F::ZERO;
    }
    ((db_to_gain(-(slope * under)) - range) / (F::ONE - range)).max(F::ZERO)
}

/// How many dB `level` is under `threshold_db`, 0 where it is at or over it. A downward expander
/// decides from this one figure whether its key is under the threshold and by how much, so its gain
/// is never above 1: the amplitude of a threshold and the dB of a level round apart by some ulps.
#[inline]
fn under_db<F: Float>(level: F, threshold_db: F) -> F {
    (threshold_db - level_db(level)).max(F::ZERO)
}

/// One frame of the gate's decision and smoothing: `level` is the key's amplitude, `moved` the
/// frame's threshold in dB where an offset moves it, `d` the frame's design and `closed` the closed
/// gain as an amplitude.
#[inline(always)]
fn gate_frame<F: Float>(
    d: &Design<F>,
    open: &mut OnePoleState<F>,
    hold_left: &mut usize,
    level: F,
    moved: Option<F>,
    closed: F,
) {
    let (at_or_over, threshold_db) = match moved {
        Some(t) => (level_db(level) >= t, t),
        None => (
            level >= d.threshold || (level <= F::ZERO && d.silence_opens),
            d.threshold_db,
        ),
    };
    // `None` for a level at or over the threshold, else the closed gain the follower aims at.
    let target = if at_or_over {
        None
    } else {
        match d.slope {
            Some(slope) => {
                let under = under_db(level, threshold_db);
                (under > F::ZERO).then(|| expander_fraction(slope, under, closed))
            }
            None => Some(F::ZERO),
        }
    };
    match target {
        None => {
            *hold_left = d.hold;
            d.follower.step(open, F::ONE);
        }
        Some(_) if *hold_left > 0 => *hold_left -= 1,
        Some(target) => {
            d.follower.step(open, target);
        }
    }
}

/// One frame of a silent key (level 0, no offset).
#[inline]
fn silent_frame<F: Float>(
    d: &Design<F>,
    open: &mut OnePoleState<F>,
    hold_left: &mut usize,
    closed: F,
) {
    gate_frame(d, open, hold_left, F::ZERO, None, closed);
}

/// The closed gain of frame `i` of `range`, a ramp in dB whose target is `at_rest` as an amplitude.
#[inline]
fn closed_gain<F: Float>(range: &RampBlock<F>, at_rest: F, i: usize) -> F {
    if i < range.blended().get() {
        db_to_gain(range.value_at(i))
    } else {
        at_rest
    }
}

/// A noise gate of any width: one open or closed decision from the loudest key channel, one gain
/// applied to every channel.
///
/// The gate finds the key's level (the loudest channel at each frame, after the key filter) and
/// decides *open* when the level is at or over the threshold. A [`Follower`] runs on the decision:
/// an attack toward 1 while open, a hold of whole frames after the level falls, then a release
/// toward the closed gain. The signal is multiplied, on **every** channel, by one gain between the
/// closed gain (the range) and 1, `range + open * (1 - range)`, so the stereo image does not move
/// when one side is louder.
///
/// A finite [`ratio`](GateControls::ratio) makes the gate a downward expander: the follower then runs
/// toward the gain of the expander's curve, as the fraction of the way from the range to unity, in
/// place of toward 0.
///
/// The key is the side-chain, or the input itself (pass `block.input()`); a key with no channels is
/// not connected and holds the gate closed; a key sample that is not finite reads as quiet. The
/// threshold, the times, the hold and the range take per-frame offsets ([`GateSignals`]). The range
/// ramps over the `steps` the gate was built with.
///
/// A gate has no latency. Its output is silent as soon as its signal is, but its gain keeps moving
/// after the key goes silent (the hold, then the release), and [`tail`](Self::tail) says for how
/// long.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{Gate, GateControls, GateSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Db, SampleRate, Samples};
///
/// let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240));
/// gate.retarget(&GateControls { threshold: Db::new(-30.0), range: Db::new(-60.0), ..GateControls::default() })
///     .unwrap();
/// gate.jump_to_target();
///
/// // A key at -50 dB is under the threshold: the gate is closed, 60 dB down.
/// let input = [0.003f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing drives the controls.
/// let zeros = [0.0f32; 64];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = GateSignals { threshold: still, attack: still, release: still, hold: still, range: still };
/// gate.process(signals, block.input(), &mut block).unwrap();
/// assert!((output[63] - 0.003 * 0.001).abs() < 1e-7);
/// ```
#[derive(Clone, Debug)]
pub struct Gate<F: Float> {
    width: ChannelCount,
    rate: SampleRate,
    design: Design<F>,
    /// The frames the range ramps over.
    steps: Samples,
    /// The closed gain in dB, ramping over `steps`.
    range: Ramp<F>,
    /// The smoothed open fraction: 0 closed to 1 open.
    open: OnePoleState<F>,
    /// The frames of hold left.
    hold_left: usize,
    key: KeyPath<F>,
    /// Whether an offset of the last call moved a control.
    modulated: bool,
}

impl<F: Float> Gate<F> {
    /// A gate of `width` channels at `rate` that passes everything until
    /// [`retarget`](Self::retarget), whose range ramps over `steps` frames. Allocates. Do not call
    /// it from the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, steps: Samples) -> Self {
        let mut gate = Self {
            width,
            rate,
            design: Design {
                base_threshold: 0.0,
                base_hold: 0.0,
                times: instant(),
                threshold_db: F::ZERO,
                threshold: F::ONE,
                silence_opens: false,
                follower: Follower::HOLD,
                hold: 0,
                range: F::ZERO,
                slope: None,
            },
            steps,
            range: Ramp::new(F::ZERO).with_steps(steps),
            open: OnePoleState::ZERO,
            hold_left: 0,
            key: KeyPath::new(width, rate),
            modulated: false,
        };
        gate.retarget_clamped(&GateControls::default());
        gate
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Back to closed: the follower and the hold empty and the range at rest. Allocates nothing.
    /// A gate that opens on silence (see [`rest`](Self::rest)) starts closed here.
    pub fn reset(&mut self) {
        self.open = OnePoleState::ZERO;
        self.hold_left = 0;
        self.range.jump_to_target();
        self.key.reset();
        self.modulated = false;
    }

    /// Whether the gate has come to rest on a silent key: one more frame of it changes no state, so
    /// that a stretch of silence leaves the gate as it is, bit for bit, and a node that has run silence
    /// until this is true can report idle and skip. The range is not moving, the key filter's ring has
    /// ended (see [`Dynamics::is_at_rest`](crate::Dynamics::is_at_rest)), the hold is at the value
    /// silence keeps it at (full for a gate that opens on silence, empty otherwise) and the open
    /// fraction, with the remainder its pole keeps, is a fixed point of a step toward
    /// [`rest`](Self::rest). The pole lands exactly on a rest of 1; toward a rest of 0 it falls
    /// to the smallest floats and is at rest only once the renderer's flush-to-zero has taken it to
    /// 0. Costs one step of the follower and a pass over the key filter's states, and allocates
    /// nothing. The frames of silence are at offsets of zero ([`GateSignals`]); a caller that drives
    /// a control does not skip.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        if self.range.is_moving() || !self.key.is_at_rest() {
            return false;
        }
        let mut open = self.open;
        let mut hold_left = self.hold_left;
        let closed = db_to_gain(self.range.target());
        silent_frame(&self.design, &mut open, &mut hold_left, closed);
        open == self.open && hold_left == self.hold_left
    }

    /// The fraction of the way open, 0 to 1, the gate comes to rest at while the key is silent: 1 for
    /// a threshold at or under [`Db::FLOOR`], which opens on silence, else the expander's fraction
    /// at silence (0 for a ratio with no limit, the gate proper).
    #[must_use]
    pub fn rest(&self) -> f64 {
        self.rest_fraction().into()
    }

    fn rest_fraction(&self) -> F {
        let d = &self.design;
        if d.silence_opens {
            F::ONE
        } else {
            d.slope.map_or(F::ZERO, |slope| {
                let under = d.threshold_db - F::from_unit(Db::FLOOR);
                expander_fraction(slope, under, db_to_gain(d.range))
            })
        }
    }

    /// Whether the range is still ramping toward its target, so that a frame of silence moves it.
    ///
    /// A node that skips silence stays awake while this is true. The gate has no constant-time
    /// `advance` over the ramp: a downward expander's follower aims at a fraction that depends on
    /// the closed gain, so while the range moves the follower's target moves with it, frame by
    /// frame. [`reset`](Self::reset) takes a ramping range to its target.
    #[must_use]
    pub fn is_range_ramping(&self) -> bool {
        self.range.is_moving()
    }

    /// Sets the range to its target at once, without a ramp, so the first block uses the new value
    /// and not a ramp from the default.
    pub fn jump_to_target(&mut self) {
        self.range.jump_to_target();
    }

    /// Aims at `controls`: the times, hold, ratio and threshold take effect at once and the range
    /// ramps. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a threshold, range or hold that is not finite (an infinite
    /// hold included), [`ControlsError::OutOfRange`] for a threshold outside 400 dB either way
    /// ([`MAX_THRESHOLD`]), a hold under 0, or a range above 0 dB or under -400 dB
    /// ([`MAX_RANGE`]), and [`ControlsError::Design`] for a key filter the rate cannot design.
    /// Nothing changes when a control is refused. [`retarget_clamped`](Self::retarget_clamped)
    /// moves the controls into their ranges instead of refusing them.
    pub fn retarget(&mut self, controls: &GateControls) -> Result<(), ControlsError> {
        let threshold = within(
            "threshold",
            controls.threshold.get(),
            -MAX_THRESHOLD.get(),
            MAX_THRESHOLD.get(),
            "within 400 dB either way",
        )?;
        let range = within(
            "range",
            controls.range.get(),
            -MAX_RANGE.get(),
            0.0,
            "within 0 to -400 dB",
        )?;
        let hold = within(
            "hold",
            controls.hold.get(),
            0.0,
            f64::MAX,
            "at least 0 seconds",
        )?;
        self.key.check(controls.key_filter)?;
        self.key.retarget(controls.key_filter)?;
        self.adopt(controls, threshold, range, hold);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with the threshold moved into 400 dB either way
    /// ([`MAX_THRESHOLD`]), the range into 0 to -400 dB ([`MAX_RANGE`]), the hold to 0 or more
    /// (an infinite hold reads as the longest finite one) and the key filter's cutoff and `Q`
    /// into the ranges of [`Svf::lowpass_clamped`](tutti_dsp_section::Svf::lowpass_clamped), so no
    /// controls are refused. A threshold, range or hold that is NaN reads as 0 dB, 0 dB and 0
    /// seconds. Controls that [`retarget`](Self::retarget) accepts take effect as they do there.
    /// Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &GateControls) {
        let threshold = clamp_db(controls.threshold, -MAX_THRESHOLD, MAX_THRESHOLD).get();
        let range = clamp_db(controls.range, -MAX_RANGE, Db::UNITY).get();
        let hold = controls.hold.get();
        let hold = if hold > 0.0 { hold.min(f64::MAX) } else { 0.0 };
        self.key.retarget_clamped(controls.key_filter);
        self.adopt(controls, threshold, range, hold);
    }

    /// Takes `controls` whose threshold (dB), range (dB), hold (seconds) and key filter are
    /// already in range.
    fn adopt(&mut self, controls: &GateControls, threshold: f64, range: f64, hold: f64) {
        self.design = Design {
            base_threshold: threshold,
            base_hold: hold,
            times: controls.times,
            threshold_db: F::from_design(threshold),
            threshold: F::from_unit(Db::new(threshold).to_amplitude()),
            silence_opens: threshold <= Db::FLOOR.get(),
            follower: Follower::new(controls.times, self.rate),
            hold: Seconds::new(hold).to_samples_floor(self.rate).get(),
            range: F::from_design(range),
            // `None` is the full gate: no slope, the closed gain at every level under the threshold.
            slope: controls
                .ratio
                .map(|ratio| F::from_design(ratio.get() - 1.0)),
        };
        self.range.retarget(self.design.range);
    }

    /// No latency: the detector is on the key, never ahead of it.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the key goes silent the gate's gain takes to come within `floor` of where it
    /// rests: the key filter's ring, the hold, then the frames the follower takes to cover all but
    /// `floor` of its distance to its value at silence; or the range ramp, if that is longer.
    /// [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// A silent key is under the threshold, so the gate closes: the follower moves toward the
    /// closed gain with the release time after the [`hold`](GateControls::hold), and the figure
    /// is the hold in frames plus `ceil(ln(floor) / ln(decay))` frames of the release pole and one
    /// frame more. A threshold at or under [`Db::FLOOR`] opens the gate on silence, and the
    /// attack counts with no hold. An expander whose gain at silence is above the closed gain
    /// moves either way, so the slower of the attack and the release counts. The distance is the
    /// open fraction's, at the moment the key goes silent. The hold counted is the longer of the
    /// controls' and the frames of hold the gate has left.
    ///
    /// The figure is for offsets of zero. After a call in which an offset moved a control
    /// ([`GateSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    /// [`reset`](Self::reset): the offsets set the threshold, the times and the hold frame by frame.
    ///
    /// The key filter's ring comes first because the hold starts at the last frame the filtered key
    /// is at or over the threshold. It is the section's tail to `floor` or to [`Db::FLOOR`],
    /// whichever is lower: the sum of the section's impulse response past that frame is under the
    /// floor ([`Section::tail`](tutti_dsp_section::Section::tail)), so past it every key within
    /// full scale comes out at or under the level of silence, under a threshold that is over
    /// [`Db::FLOOR`]. The figure is [`Tail::Unknown`] with a key filter on where levels under the
    /// floor do not ask what silence does before the ring is 0: a threshold at or under
    /// [`Db::FLOOR`], or an expander that has not reached its range there.
    ///
    /// The tail is of the gain and not of the output, which is silent as soon as its input is.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated {
            return Tail::Unknown;
        }
        let d = &self.design;
        let rest = self.rest_fraction();
        let key = self.key.tail(floor);
        if self.key.is_on() {
            let under = d.threshold_db - F::from_design(UNDER_FLOOR);
            let ringing = d.slope.map_or(F::ZERO, |slope| {
                expander_fraction(slope, under, db_to_gain(d.range))
            });
            if ringing != rest {
                return Tail::Unknown;
            }
        }
        let follow = if d.silence_opens {
            d.follower.attack_tail(floor)
        } else {
            // A hold started under a longer one, or under an offset, runs out its own frames.
            let hold = ramp_tail(Samples::new(d.hold.max(self.hold_left)));
            let release = d.follower.release_tail(floor);
            if rest == F::ZERO {
                hold.then(release)
            } else {
                hold.then(release.max(d.follower.attack_tail(floor)))
            }
        };
        let ramp = if self.range.is_moving() {
            ramp_tail(self.steps)
        } else {
            Tail::None
        };
        key.then(follow).max(ramp)
    }

    /// Runs the block's input into its output, scaled by one gain from the loudest channel of
    /// `key`. Channel `c` of the input feeds channel `c` of the output.
    ///
    /// `signals` offset the threshold, the times, the hold and the range frame by frame
    /// ([`GateSignals`]). A call whose offsets are all zero runs the loop that reads no signal.
    /// `key` is the signal the level is measured on:
    /// pass `block.input()` to measure the input itself, or an empty [`Planes::default()`] for none
    /// (which keeps the gate closed). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the gate's width, the key has channels
    /// at another frame count than the block or a signal is shorter than the block. Nothing is
    /// processed then.
    pub fn process(
        &mut self,
        signals: GateSignals<'_, F>,
        key: Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        expect_key(block, &key)?;
        let frames = block.frames();
        signals.check(frames)?;
        self.modulated = !signals.is_zero(frames);
        let (input, mut output) = block.split();
        if self.modulated {
            self.modulated_frames(&signals, &key, &input, &mut output);
            return Ok(());
        }
        self.constant_frames(&key, &input, &mut output);
        Ok(())
    }

    /// The loop of [`process`](Self::process) that reads no signal.
    #[inline(never)]
    fn constant_frames(
        &mut self,
        key: &Planes<'_, F>,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
    ) {
        let frames = Samples::new(input.frames().get());
        let d = self.design;
        let range = self.range.block(frames);
        let at_rest = db_to_gain(range.target());
        for_chunks(frames.get(), |chunk, gains| {
            self.key.levels(key, chunk.clone(), gains);
            for (k, g) in gains.iter_mut().enumerate() {
                let closed = closed_gain(&range, at_rest, chunk.start + k);
                gate_frame(&d, &mut self.open, &mut self.hold_left, *g, None, closed);
                *g = closed + self.open.get() * (F::ONE - closed);
            }
            scale_by_gains(input, output, chunk, gains);
        });
    }

    /// The loop of [`process`](Self::process) whose controls move by the offsets of `signals`.
    #[inline(never)]
    fn modulated_frames(
        &mut self,
        signals: &GateSignals<'_, F>,
        key: &Planes<'_, F>,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
    ) {
        let frames = Samples::new(input.frames().get());
        let d = self.design;
        let range = self.range.block(frames);
        let at_rest = db_to_gain(range.target());
        let mut attack = DrivenPole::new(
            d.follower.attack_pole(),
            d.times.attack(),
            Seconds::ZERO,
            self.rate,
        );
        let mut release = DrivenPole::new(
            d.follower.release_pole(),
            d.times.release(),
            Seconds::ZERO,
            self.rate,
        );
        let limit = MAX_THRESHOLD.get();
        let deepest = -MAX_RANGE.get();
        for_chunks(frames.get(), |chunk, gains| {
            self.key.levels(key, chunk.clone(), gains);
            for (k, g) in gains.iter_mut().enumerate() {
                let i = chunk.start + k;
                let closed = match moved(&signals.range, range.value_at(i).into(), i, deepest, 0.0)
                {
                    Some(db) => db_to_gain(F::from_design(db)),
                    None => closed_gain(&range, at_rest, i),
                };
                let hold = moved(&signals.hold, d.base_hold, i, 0.0, f64::MAX)
                    .map_or(d.hold, |s| {
                        Seconds::new(s).to_samples_floor(self.rate).get()
                    });
                let threshold = moved(&signals.threshold, d.base_threshold, i, -limit, limit)
                    .map(F::from_design);
                let frame = Design {
                    follower: Follower::from_poles(
                        attack.pole_at(&signals.attack, i),
                        release.pole_at(&signals.release, i),
                    ),
                    hold,
                    ..d
                };
                gate_frame(
                    &frame,
                    &mut self.open,
                    &mut self.hold_left,
                    *g,
                    threshold,
                    closed,
                );
                *g = closed + self.open.get() * (F::ONE - closed);
            }
            scale_by_gains(input, output, chunk, gains);
        });
    }
}

#[cfg(test)]
mod tests;
