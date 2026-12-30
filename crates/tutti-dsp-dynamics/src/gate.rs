use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Ramp, RampBlock, db_to_gain};
use tutti_dsp_processor::StatefulProcessor;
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

/// The settings of a [`Gate`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GateControls {
    /// The key level at which the gate opens: at or above it, open.
    pub threshold: Db,
    /// How fast the gate opens (the *attack*) and closes (the *release*), as time constants.
    ///
    /// A time constant is the time to cover about 63 % of the way.
    pub times: Ballistics,
    /// How long the gate stays open after the key drops under the threshold.
    ///
    /// It stops the gate from flickering on a key that hovers at the threshold. It is rounded down
    /// to whole frames.
    pub hold: Seconds,
    /// The gain of a closed gate: 0 dB (does nothing) down to [`MAX_RANGE`] below 0 (silence).
    ///
    /// -60 dB or so leaves a little of the room's noise. A new value glides.
    pub range: Db,
    /// `None` (the default) makes a gate. A ratio of 1 or more makes a *downward expander*.
    ///
    /// A gate shuts to [`range`](Self::range) as soon as the key is under the threshold. An
    /// expander turns down gradually: `ratio - 1` dB for each dB under the threshold, down to the
    /// range.
    ///
    /// With the `serde` feature a `None` saves as `null`. A missing field is an error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub ratio: Option<CompressionRatio>,
    /// A filter on the signal the level is measured from, not on the sound.
    pub key_filter: KeyFilter,
}

impl Default for GateControls {
    /// A gate that passes everything: -40 dB, no times or hold, a range of 0 dB and no filter.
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

/// Changes to a [`Gate`]'s settings, one value per frame.
///
/// All five fields are required. A setting that nothing moves takes a signal of zeros, which leaves
/// it exactly as it is. A signal must be at least as long as the block.
///
/// Each value is added to the setting (the range's after its glide), and the sum is clamped to the
/// setting's range. Values are not smoothed. A frame that is not finite, or whose result is not
/// finite, counts as 0. The ratio cannot be moved. See [`Gate`] for an example.
#[derive(Clone, Copy, Debug)]
pub struct GateSignals<'a, F> {
    /// The change of the threshold, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum stays within [`MAX_THRESHOLD`] either way.
    pub threshold: Modulation<'a, F>,
    /// The change of the attack time, best given in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// It is read as [`DynamicsSignals::attack`](crate::DynamicsSignals::attack) is. The sum is
    /// clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The change of the release time, used as [`attack`](Self::attack) is.
    pub release: Modulation<'a, F>,
    /// The change of the hold, in seconds with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum is clamped to 0 or more. A frame's hold is the one that starts when the gate is
    /// open.
    pub hold: Modulation<'a, F>,
    /// The change of the range, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum stays within 0 down to [`MAX_RANGE`] below 0.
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

/// A noise gate: it turns the sound down whenever it is quieter than a threshold.
///
/// Use it to silence the hiss and breaths between words. When the sound is at or over the
/// *threshold* the gate is open and passes it unchanged. When it is under, the gate closes to the
/// *range*, a gain such as -80 dB.
///
/// The level comes from the *key*, the sound itself or a side-chain. It is the loudest channel, and
/// one gain applies to every channel, so the stereo image does not shift.
///
/// A [`ratio`](GateControls::ratio) makes it a downward expander, which turns down gradually.
///
/// # Examples
///
/// A voice at -6 dB and then a hiss at -50 dB:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{Gate, GateControls, GateSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Db, SampleRate, Samples};
///
/// let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240));
/// let settings = GateControls {
///     threshold: Db::new(-30.0),
///     range: Db::new(-60.0),
///     ..GateControls::default()
/// };
/// gate.retarget(&settings).unwrap();
/// gate.jump_to_target(); // do not glide from the default range
///
/// let mut input = [0.5f32; 64];
/// input[32..].fill(0.003);
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = [0.0f32; 64];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = GateSignals { threshold: still, attack: still, release: still, hold: still, range: still };
/// gate.process(signals, block.input(), &mut block).unwrap();
///
/// // The voice passes unchanged, and the hiss is 60 dB down.
/// assert_eq!(output[0], 0.5);
/// assert!((output[63] - 0.003 * 0.001).abs() < 1e-7);
/// ```
///
/// # Attack, hold and release
///
/// The gate does not snap. The attack time is how fast it opens, the hold how long it stays open
/// after the sound drops, and the release how fast it then closes. A new gate has all three at 0.
///
/// The gain is `range + open * (1 - range)`, where `open` runs from 0 to 1. An expander aims `open`
/// at the gain of its curve instead of at 0.
///
/// # Settings while playing
///
/// The times, hold, ratio and threshold change at once. The range glides over the `steps` given to
/// [`new`](Self::new). Per-frame changes go in [`GateSignals`].
///
/// # Keys, latency and tail
///
/// Pass `block.input()` to gate a sound by itself. A key with no channels is not connected and
/// keeps the gate closed. A key sample that is not finite reads as quiet.
///
/// There is no latency. The output is silent as soon as the input is, but the gate keeps closing
/// after the key falls silent. [`tail`](Self::tail) says for how long.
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
    /// Creates a gate of `width` channels at `rate` that passes everything.
    ///
    /// Set it with [`retarget`](Self::retarget). A new range glides over `steps` frames.
    ///
    /// It allocates, so do not call it from the audio thread. See [`Gate`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Forgets the past, as if the gate had heard only silence.
    ///
    /// The gate goes to [`rest`](Self::rest): closed, or open where its threshold lets silence
    /// open it, or part open for an expander. The range stops gliding. It does not allocate.
    ///
    /// The rest is that of the settings in force, so reset after the first
    /// [`retarget`](Self::retarget) to start where they have it.
    pub fn reset(&mut self) {
        self.open_to_rest();
        self.range.jump_to_target();
        self.key.reset();
        self.modulated = false;
    }

    /// Returns `true` if more silence would change nothing, so you may skip it.
    ///
    /// The range is not gliding, the filter has stopped ringing, and the hold and the gate's
    /// openness are where silence leaves them. It is for frames with no per-frame changes.
    ///
    /// # Current implementation
    ///
    /// A gate closing toward 0 arrives only once flush-to-zero (which turns tiny numbers into 0)
    /// has taken it there. A gate that rests fully open arrives exactly. The call costs one step
    /// and a pass over the filter's states.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Gate, GateControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240));
    /// assert!(gate.is_at_rest());
    /// assert_eq!(gate.rest(), 0.0); // closed on silence
    /// ```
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

    /// Returns how open the gate ends up while the key is silent, from 0 (closed) to 1 (open).
    ///
    /// It is 1 for a threshold at or under [`Db::FLOOR`], which is silence itself. Otherwise it is
    /// 0 for a gate and a fraction for an expander.
    ///
    /// See [`is_at_rest`](Self::is_at_rest) for an example.
    #[must_use]
    pub fn rest(&self) -> f64 {
        self.rest_fraction().into()
    }

    /// Puts the gate and its hold where silence leaves them under the set controls.
    fn open_to_rest(&mut self) {
        self.open = OnePoleState::new(self.rest_fraction());
        // Silence that opens the gate starts its hold again on each frame.
        self.hold_left = if self.design.silence_opens {
            self.design.hold
        } else {
            0
        };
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

    /// Returns `true` while the range is still gliding to its new value.
    ///
    /// A program that skips silence should stay awake while it is `true`. [`reset`](Self::reset)
    /// ends the glide at once.
    #[must_use]
    pub fn is_range_ramping(&self) -> bool {
        self.range.is_moving()
    }

    /// Moves the gate on by `frames` of silent key without processing them, in constant time.
    ///
    /// Only call it when the gate is where silence leaves it: while
    /// [`is_at_rest`](Self::is_at_rest) is `true`, after [`reset`](Self::reset), or after silence
    /// for [`tail`](Self::tail) frames. The range goes on along its glide.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::Gate;
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(960));
    /// gate.reset();
    /// gate.advance(Samples::new(48_000)); // a second of silence, skipped
    /// assert!(gate.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // A gain still on its way is put where the silence ends; one at rest, or gliding, is left
        // to the bit.
        let is_settling = !self.range.is_moving() && !self.is_at_rest();
        self.range.advance(frames);
        if is_settling {
            self.open_to_rest();
            self.key.reset();
        }
        self.modulated = false;
    }

    /// Ends a glide of the range at once.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so the first block does not glide from
    /// the default.
    pub fn jump_to_target(&mut self) {
        self.range.jump_to_target();
    }

    /// Changes the settings.
    ///
    /// The times, hold, ratio and threshold take effect at once, and the range glides. It does not
    /// allocate.
    ///
    /// [`retarget_clamped`](Self::retarget_clamped) moves bad values into range instead of refusing
    /// them.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] if the threshold, range or hold is not finite. Returns
    /// [`ControlsError::OutOfRange`] if the threshold is past [`MAX_THRESHOLD`] either way, the
    /// hold is under 0, or the range is over 0 dB or under [`MAX_RANGE`] below it. Returns
    /// [`ControlsError::Design`] if the rate cannot build the key filter. Nothing changes then.
    ///
    /// # Examples
    ///
    /// A gate cannot boost, so a positive range is refused:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Gate, GateControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240));
    /// let boost = GateControls { range: Db::new(6.0), ..GateControls::default() };
    /// assert!(gate.retarget(&boost).is_err());
    /// assert!(!gate.is_range_ramping()); // nothing changed
    /// ```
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

    /// Changes the settings, moving a bad value into range instead of refusing it.
    ///
    /// A NaN threshold or range is 0 dB, and a NaN hold 0 seconds. An infinite hold is the longest
    /// finite one. The key filter's cutoff and `Q` move into the ranges of
    /// [`Svf::lowpass_clamped`](tutti_dsp_section::Svf::lowpass_clamped). Good settings act as with
    /// [`retarget`](Self::retarget).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Gate, GateControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240));
    /// let boost = GateControls { range: Db::new(6.0), ..GateControls::default() };
    /// gate.retarget_clamped(&boost); // the range stops at 0 dB
    /// assert!(!gate.is_range_ramping());
    /// ```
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

    /// Returns no latency: the level is read from the same frame it changes.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the gate keeps closing after the key goes silent, to within `floor`.
    ///
    /// It counts the key filter's ring-out, then the hold, then the release, or the range glide if
    /// that is longer. `floor` is usually [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR). The output
    /// itself is silent as soon as the input is.
    ///
    /// # Unknown
    ///
    /// It returns [`Tail::Unknown`] after a call in which a signal moved a setting, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// It is also `Unknown` with a key filter on when levels under [`Db::FLOOR`] do not ask what
    /// silence does. That is a threshold at or under the floor, or an expander not yet at its range
    /// there.
    ///
    /// # Examples
    ///
    /// A hold of 0.1 s is part of the tail:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Gate, GateControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut gate = Gate::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240));
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Seconds, Tail};
    ///
    /// let long_hold = GateControls { hold: Seconds::new(0.1), ..GateControls::default() };
    /// gate.retarget(&long_hold).unwrap();
    /// assert_eq!(gate.tail(TAIL_FLOOR), Tail::Finite(Samples::new(4_800)));
    /// ```
    // A silent key is under the threshold, so the gate closes: the follower moves toward the
    // closed gain with the release time after the [`hold`](GateControls::hold), and the figure
    // is the hold in frames plus `ceil(ln(floor) / ln(decay))` frames of the release pole and one
    // frame more. A threshold at or under [`Db::FLOOR`] opens the gate on silence, and the
    // attack counts with no hold. An expander whose gain at silence is above the closed gain
    // moves either way, so the slower of the attack and the release counts. The distance is the
    // open fraction's, at the moment the key goes silent. The hold counted is the longer of the
    // controls' and the frames of hold the gate has left.
    //
    // The figure is for offsets of zero. After a call in which an offset moved a control
    // ([`GateSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    // [`reset`](Self::reset): the offsets set the threshold, the times and the hold frame by frame.
    //
    // The key filter's ring comes first because the hold starts at the last frame the filtered key
    // is at or over the threshold. It is the section's tail to `floor` or to [`Db::FLOOR`],
    // whichever is lower: the sum of the section's impulse response past that frame is under the
    // floor ([`Section::tail`](tutti_dsp_section::Section::tail)), so past it every key within
    // full scale comes out at or under the level of silence, under a threshold that is over
    // [`Db::FLOOR`]. The figure is [`Tail::Unknown`] with a key filter on where levels under the
    // floor do not ask what silence does before the ring is 0: a threshold at or under
    // [`Db::FLOOR`], or an expander that has not reached its range there.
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

    /// Turns the block's input into its output, with one gain from the loudest channel of `key`.
    ///
    /// The key is the signal to measure: `block.input()` for the sound itself, or
    /// [`Planes::default`] for none, which keeps the gate closed. `signals` moves the settings
    /// frame by frame ([`GateSignals`]). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the gate's width, the key has
    /// another number of frames than the block, or a signal is shorter than the block. Nothing is
    /// processed then.
    ///
    /// See [`Gate`] for an example.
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

impl<F: Float> StatefulProcessor for Gate<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.range.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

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
