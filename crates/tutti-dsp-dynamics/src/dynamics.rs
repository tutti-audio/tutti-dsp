use core::ops::Range;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Ramp};
use tutti_dsp_section::OnePoleState;
use tutti_units::{Ballistics, Db, Latency, SampleRate, Samples, Seconds, Tail};

use crate::Follower;
use crate::common::{
    MAX_MAKEUP, MAX_THRESHOLD, UNDER_FLOOR, clamp_db, finite_db_gain, for_chunks, level_db, moved,
    ramp_tail, scale_by_gains,
};
use crate::curve::GainCurve;
use crate::error::{ControlsError, within};
use crate::follower::DrivenPole;
use crate::follower::gain_floor;
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// The controls of a [`Dynamics`] processor: what its curve is, and how the gain it asks for is
/// smoothed, made up and keyed.
///
/// The threshold, the ratio, the knee and, for an upward curve, the range are the curve's own
/// ([`GainCurve`]): a curve is checked when it is built, so these controls only check what is theirs.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicsControls<C> {
    /// The static curve: the level in dB against the gain change in dB.
    pub curve: C,
    /// The attack and release time constants of the gain change: the attack while the processing
    /// deepens (the gain moves farther from 0 dB), the release while it eases.
    pub times: Ballistics,
    /// Gain added after the gain change, within 400 dB either way. It ramps to a new value.
    pub makeup: Db,
    /// The filter the detector reads the key through.
    pub key_filter: KeyFilter,
}

/// Times of zero: the gain follows its curve at once.
pub(crate) fn instant() -> Ballistics {
    Ballistics::new(Seconds::ZERO, Seconds::ZERO).expect("zero times are finite and not negative")
}

impl<C> DynamicsControls<C> {
    /// The controls of `curve` with instant times, no makeup and no key filter.
    #[must_use]
    pub fn new(curve: C) -> Self {
        Self {
            curve,
            times: instant(),
            makeup: Db::UNITY,
            key_filter: KeyFilter::Off,
        }
    }
}

impl<C: Default> Default for DynamicsControls<C> {
    /// The controls of the curve's default (a compressor's does nothing), with instant times, no
    /// makeup and no key filter.
    fn default() -> Self {
        Self::new(C::default())
    }
}

/// The per-frame offsets a [`Dynamics`] adds to its controls, in the audio's float. All four are
/// required: a control that nothing drives takes a signal of zeros, which leaves the control's value
/// as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](Dynamics::process) refuses a shorter one and renders nothing.
///
/// Each frame's offset is added by its law to the control's value at that frame (the makeup's after
/// its ramp) and the sum is clamped into the control's domain. An offset is never smoothed. A frame
/// that is not finite, or whose result is not finite, is an offset of 0.
///
/// The ratio and the knee are the curve's and have no signal.
#[derive(Clone, Copy, Debug)]
pub struct DynamicsSignals<'a, F> {
    /// The offset of the curve's threshold, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear)
    /// adds it). The sum is clamped into [`MAX_THRESHOLD`] either way.
    pub threshold: Modulation<'a, F>,
    /// The offset of the makeup, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it). The sum is clamped into [`MAX_MAKEUP`] either way.
    pub makeup: Modulation<'a, F>,
    /// The offset of the attack time constant. The law to give it is
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves): a time constant is a positive scale,
    /// so +1 doubles it and -1 halves it whatever it is, and no offset takes it below 0, where a
    /// [`Linear`](tutti_dsp_interpolation::Offset::Linear) offset in seconds that suits a 100 ms
    /// time wipes out a 1 ms one. A time of 0 stays 0 in octaves. The sum is clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The offset of the release time constant, as for `attack`.
    pub release: Modulation<'a, F>,
}

impl<F: Float> DynamicsSignals<'_, F> {
    /// Refuses a signal shorter than `frames`.
    pub(crate) fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        self.threshold.check(frames)?;
        self.makeup.check(frames)?;
        self.attack.check(frames)?;
        self.release.check(frames)
    }

    /// Whether no frame of the first `frames` moves anything.
    pub(crate) fn is_zero(&self, frames: Samples) -> bool {
        self.threshold.is_zero(frames)
            && self.makeup.is_zero(frames)
            && self.attack.is_zero(frames)
            && self.release.is_zero(frames)
    }

    /// The signals of the frames `range`, which each of them has.
    pub(crate) fn slice(&self, range: Range<usize>) -> Self {
        Self {
            threshold: part(self.threshold, range.clone()),
            makeup: part(self.makeup, range.clone()),
            attack: part(self.attack, range.clone()),
            release: part(self.release, range),
        }
    }
}
/// The frames `range` of `signal`.
fn part<F>(signal: Modulation<'_, F>, range: Range<usize>) -> Modulation<'_, F> {
    Modulation {
        law: signal.law,
        frames: &signal.frames[range],
    }
}

/// The gain change `curve` asks for at `threshold` while the key is silent.
fn rest_change<F: Float, C: GainCurve>(curve: &C, threshold: F) -> F {
    curve.gain_change(F::from_unit(Db::FLOOR), threshold)
}

/// The controls of a processor, checked and in its float.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Design<F, C> {
    curve: C,
    threshold: F,
    /// The threshold in dB and the times, which the offsets are added to.
    threshold_db: f64,
    times: Ballistics,
    follower: Follower<F>,
    makeup: F,
}

/// A dynamics processor of any width, generic over its gain computer: the stages of a feed-forward
/// compressor (a level detector, a gain computer and a gain smoothing) with the static curve left to
/// the type `C`.
///
/// 1. **The detector.** The level of the key (the loudest channel at each frame, after the key
///    filter) becomes decibels.
/// 2. **The static gain computer.** The curve ([`GainCurve`]) turns that level into the gain change
///    it asks for, in dB: a cut from a [`CompressorCurve`](crate::CompressorCurve), a lift from an
///    [`UpwardCompressorCurve`](crate::UpwardCompressorCurve) or an
///    [`UpwardExpanderCurve`](crate::UpwardExpanderCurve).
/// 3. **The gain smoothing.** A [`Follower`] smooths the gain change, in dB, with the attack while the
///    processing deepens (the change moves farther from 0 dB) and the release while it eases.
///
/// The gain `makeup + change` multiplies **every** channel, so the stereo image does not move when
/// one side is louder. The kind of processor is the curve's type: `Dynamics<F, CompressorCurve>` is
/// a compressor and `Dynamics<F, UpwardCompressorCurve>` an upward compressor. The gate keeps its own
/// type ([`Gate`](crate::Gate)): it smooths a fraction of the way open, not a gain in dB, and holds.
///
/// The key is the side-chain, or the input itself for a processor on its own signal: pass
/// `block.input()`. A key with no channels is not connected and reads as silence (the level floor,
/// [`Db::FLOOR`]), which a downward curve leaves alone and an upward curve lifts as far as its
/// range. The threshold, the makeup, the attack and the release take per-frame offsets
/// ([`DynamicsSignals`]); the ratio, the knee and the rest are block-rate, and the follower smooths
/// what they move. The makeup multiplies the output directly,
/// so a step in it would click: it ramps over the `steps` the processor was built with
/// ([`GAIN_RAMP`](crate::GAIN_RAMP) is the default length), or over the frames of a
/// [`retarget_clamped_in`](Self::retarget_clamped_in).
///
/// A processor has no latency (the detector is on the signal and the key, never ahead of them). Its
/// output is silent as soon as its signal is, but its gain keeps moving after the key goes
/// silent, and [`tail`](Self::tail) says for how long. A key sample that is not finite reads as quiet, so one bad sample cannot hold the gain
/// change, and one in the signal reaches the output only as itself, scaled. Nothing allocates after
/// construction. A release of any length keeps its time constant at every float, `f32` included.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals, GAIN_RAMP};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{CompressionRatio, Db, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let curve =
///     CompressorCurve::new(Db::new(-20.0), Some(CompressionRatio::new(4.0).unwrap()), Db::new(0.0)).unwrap();
/// let mut compressor = Dynamics::<f32, _>::new(
///     ChannelCount::MONO,
///     rate,
///     GAIN_RAMP.to_samples_ceil(rate),
///     curve,
/// );
///
/// let input = [1.0f32; 64]; // 0 dB, 20 dB over the threshold
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // The processor listens to its own input.
/// // Nothing drives the controls.
/// let zeros = [0.0f32; 64];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
/// compressor.process(signals, block.input(), &mut block).unwrap();
/// // An instant attack reduces by (1 - 1/4) * 20 = 15 dB at once.
/// let want = 10f32.powf(-15.0 / 20.0);
/// assert!((output[0] - want).abs() < 1e-5);
/// ```
#[derive(Clone, Debug)]
pub struct Dynamics<F: Float, C> {
    width: ChannelCount,
    rate: SampleRate,
    design: Design<F, C>,
    /// The frames the makeup ramps over.
    steps: Samples,
    /// The makeup in dB, ramping over `steps`, or the frames the retarget that set it asked for.
    makeup: Ramp<F>,
    /// The length of the makeup's ramp, the one in flight.
    ramp: Samples,
    /// The smoothed gain change, in dB.
    change: OnePoleState<F>,
    /// The farthest, in dB, the gain change was from a curve's rest when the curve, the threshold or
    /// an offset left it there, since the last reset: what the [tail](Self::tail) counts from where
    /// it is more than the curve itself can reach.
    carried: F,
    /// The farthest the smoothed gain change has been from 0 dB since the last
    /// [`take_deepest`](Self::take_deepest), as a magnitude.
    deepest: F,
    key: KeyPath<F>,
    /// Whether an offset of the last call moved a control.
    modulated: bool,
}

/// One set of controls as the tail figure reads it: a gain that follows `curve` at `threshold`
/// through `follower`, after the key filter's ring `key`, and the makeup `ramp` where one is in
/// flight, `makeup` dB the most the output has.
struct TailSet<'a, F: Float, C> {
    key: Tail,
    follower: &'a Follower<F>,
    curve: &'a C,
    threshold: F,
    ramp: Option<Samples>,
    makeup: f64,
}

impl<F: Float, C: GainCurve> Dynamics<F, C> {
    /// A processor of `width` channels at `rate` on `curve`, with instant times, no makeup and no key
    /// filter until [`retarget`](Self::retarget), whose makeup ramps over `steps` frames and whose
    /// key filter covers `width` key channels (key channels past `width` are not read through it).
    /// Allocates. Do not call it from the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, steps: Samples, curve: C) -> Self {
        let mut processor = Self {
            width,
            rate,
            design: Design {
                curve,
                threshold: F::ZERO,
                threshold_db: 0.0,
                times: instant(),
                follower: Follower::HOLD,
                makeup: F::ZERO,
            },
            steps,
            makeup: Ramp::new(F::ZERO).with_steps(steps),
            ramp: steps,
            change: OnePoleState::ZERO,
            carried: F::ZERO,
            deepest: F::ZERO,
            key: KeyPath::new(width, rate),
            modulated: false,
        };
        processor.retarget_clamped(&DynamicsControls::new(curve));
        processor
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Back to silence: no gain change (0 dB, which is not where a curve that acts on silence rests:
    /// see [`rest`](Self::rest) and [`is_at_rest`](Self::is_at_rest)), nothing metered, and the makeup at rest on its
    /// target. No allocation.
    pub fn reset(&mut self) {
        self.change = OnePoleState::ZERO;
        self.carried = F::ZERO;
        self.deepest = F::ZERO;
        self.makeup.jump_to_target();
        self.key.reset();
        self.modulated = false;
    }

    /// Whether the processor has come to rest on a silent key: one more frame of it changes no
    /// state, so that a stretch of silence leaves the processor as it is, bit for bit, and a node
    /// that has run silence until this is true can report idle and skip. The makeup is not moving,
    /// the key filter's ring has ended (it is off, or every state is 0) and the
    /// gain change, with the remainder its pole keeps, is a fixed point of a step toward
    /// [`rest`](Self::rest). The pole lands exactly on a rest that is not 0 dB (later than
    /// [`tail`](Self::tail) at -120 dB says); toward a rest of 0 dB it falls to the smallest floats
    /// and is at rest only once the renderer's flush-to-zero has taken it to 0. The reading of
    /// [`take_deepest`](Self::take_deepest) is not state in this sense. Costs one step of the follower
    /// and a pass over the key filter's states, and allocates nothing.
    ///
    /// The frames of silence are at offsets of zero ([`DynamicsSignals`]): the answer is of the
    /// controls, whatever the offsets of the last call were. A caller that drives a control does
    /// not skip.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        if self.makeup.is_moving() || !self.key.is_at_rest() {
            return false;
        }
        let mut next = self.change;
        self.design
            .follower
            .step_by_depth(&mut next, self.rest_change());
        next == self.change
    }

    /// The gain change, in dB, the curve asks for while the key is silent (at the level
    /// [`Db::FLOOR`], which a key with no channels and a signal of zeros both read as), at the
    /// curve's own threshold: where the gain change comes to rest once the key stays silent. A
    /// downward curve whose threshold is over the floor gives 0 dB; an upward curve that lifts silence
    /// gives its lift.
    #[must_use]
    pub fn rest(&self) -> Db {
        Db::new(self.rest_change().into())
    }

    fn rest_change(&self) -> F {
        rest_change(&self.design.curve, self.design.threshold)
    }

    /// Whether the makeup is still ramping toward its target, so that a frame of silence moves it.
    ///
    /// [`reset`](Self::reset) takes a ramping makeup to its target: a caller that would replay the
    /// ramp over frames it skips ([`advance`](Self::advance)) does not reset while this is true.
    #[must_use]
    pub fn is_makeup_ramping(&self) -> bool {
        self.makeup.is_moving()
    }

    /// Moves the processor on as `frames` frames of a silent key at offsets of zero
    /// ([`DynamicsSignals`]) would, bit for bit, without running them, in constant time: the makeup
    /// goes along its ramp, and a gain change that rests off 0 dB is read by the next
    /// [`take_deepest`](Self::take_deepest).
    ///
    /// The gain change and the key filter have to be where silence leaves them: the key filter's
    /// ring ended and the gain change on [`rest`](Self::rest). That is so after
    /// [`reset`](Self::reset) with a curve whose rest is 0 dB, and once
    /// [`is_at_rest`](Self::is_at_rest) has been true and only the makeup has been retargeted
    /// since. A gain change still on its way and a key filter still ringing are not moved on: they
    /// have no figure in constant time, and a caller with either runs the frames.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.makeup.advance(frames);
        self.deepest = self.deepest.max(self.change.get().abs());
        self.modulated = false;
    }

    /// Sets the makeup to its target at once, without a ramp, so the first block uses the new value
    /// and not a ramp from the default.
    pub fn jump_to_target(&mut self) {
        self.makeup.jump_to_target();
    }

    /// Aims at `controls`. The curve and the times take effect at once (the follower smooths the
    /// result); the makeup changes over the ramp length. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for a makeup that is not within
    /// 400 dB either way ([`MAX_MAKEUP`]), and [`ControlsError::Design`] for a key filter the rate
    /// cannot design. Nothing changes when a control is refused. The curve and the times are
    /// checked where they are built; [`retarget_clamped`](Self::retarget_clamped) moves the
    /// makeup and the key filter into their ranges instead of refusing them.
    pub fn retarget(&mut self, controls: &DynamicsControls<C>) -> Result<(), ControlsError> {
        let makeup = self.check(controls)?;
        self.key.retarget(controls.key_filter)?;
        self.adopt(controls, makeup, self.steps);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with the makeup moved into 400 dB either way (a NaN makeup
    /// reads as 0 dB) and the key filter's cutoff and `Q` into the ranges of
    /// [`Svf::lowpass_clamped`](tutti_dsp_section::Svf::lowpass_clamped), so no controls are
    /// refused: a caller that has built its curve and times from clamped values has nothing left
    /// to handle. Controls that [`retarget`](Self::retarget) accepts take effect as they do
    /// there. Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &DynamicsControls<C>) {
        self.retarget_clamped_in(controls, self.steps);
    }

    /// As [`retarget_clamped`](Self::retarget_clamped), with a makeup that moves reaching its new
    /// value in `steps` frames and not in the ramp the processor was built with, as
    /// [`Ramp::retarget_in`] does: a caller that sends a makeup every block ramps each over the
    /// block. A makeup that is already the target leaves its ramp as it is. Allocates nothing.
    pub fn retarget_clamped_in(&mut self, controls: &DynamicsControls<C>, steps: Samples) {
        let makeup = clamp_db(controls.makeup, -MAX_MAKEUP, MAX_MAKEUP).get();
        self.key.retarget_clamped(controls.key_filter);
        self.adopt(controls, makeup, steps);
    }

    /// Takes `controls` whose makeup, `makeup` dB, and key filter are already in range, a makeup
    /// that moves over `steps` frames.
    fn adopt(&mut self, controls: &DynamicsControls<C>, makeup: f64, steps: Samples) {
        self.design = Design {
            curve: controls.curve,
            threshold: F::from_unit(controls.curve.threshold()),
            threshold_db: controls.curve.threshold().get(),
            times: controls.times,
            follower: Follower::new(controls.times, self.rate),
            makeup: F::from_design(makeup),
        };
        if self.design.makeup != self.makeup.target() {
            self.ramp = steps;
        }
        self.makeup.retarget_in(self.design.makeup, steps);
        self.carry();
    }

    /// Keeps the gain change's distance from the rest of the curve in force.
    fn carry(&mut self) {
        let away = (self.change.get() - self.rest_change()).abs();
        self.carried = self.carried.max(away);
    }

    /// Checks `controls` as [`retarget`](Self::retarget) does, changing nothing: the makeup in dB when
    /// they can run.
    pub(crate) fn check(&self, controls: &DynamicsControls<C>) -> Result<f64, ControlsError> {
        let makeup = within(
            "makeup",
            controls.makeup.get(),
            -MAX_MAKEUP.get(),
            MAX_MAKEUP.get(),
            "within 400 dB either way",
        )?;
        self.key.check(controls.key_filter)?;
        Ok(makeup)
    }

    /// The farthest the smoothed gain change reached from 0 dB at any frame since the last call (or
    /// since [`reset`](Self::reset)), in dB and as a magnitude (a cut of 6 dB and a lift of 6 dB
    /// are both 6 dB); 0 dB is none. Reading it clears it, so call it once per display refresh to
    /// drive a gain meter. Allocates nothing.
    pub fn take_deepest(&mut self) -> Db {
        Db::new(core::mem::replace(&mut self.deepest, F::ZERO).into())
    }

    /// No latency: the detector is never ahead of the signal.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the key goes silent the gain takes to come within `floor` of where it rests:
    /// the key filter's ring, then the frames the follower's gain change takes to cover all but
    /// `floor` of its distance to the curve's value at silence; or the makeup ramp, if that is
    /// longer. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// A key that is silent has the level [`Db::FLOOR`]. For a curve that cuts, such as
    /// [`CompressorCurve`](crate::CompressorCurve), the gain change at that level is 0 dB: the
    /// follower eases back with the release time, and the figure is `ceil(ln(floor) / ln(decay))`
    /// frames of the release pole (the release time constant in frames times the natural log of
    /// the floor's amplitude ratio) and one frame more. For a curve that lifts, or a cut whose
    /// threshold lies at or under the floor, the gain change at silence is not 0 dB and the
    /// follower may move either way, so the slower of the attack and the release counts.
    ///
    /// The figure is of the output: past it, a signal resumed comes out within `floor` of the
    /// input's peak of what a processor already at rest makes of it. The follower counts a
    /// fraction of its distance, and a distance of `d` dB leaves the gain off by `d ln 10 / 20` of
    /// itself for each part left, so where `d ln 10 / 20`, times the gain the output has at rest
    /// (a lift and the makeup, where over 0 dB), is above 1 the follower is counted that much past
    /// `floor`. `d` is the farthest the gain change can be from its rest: what the curve asks of a
    /// key at full scale, or what an earlier curve or offset left, whichever is more. A gain change
    /// that is already near its rest takes less.
    ///
    /// The figure is for offsets of zero. After a call in which an offset moved a control
    /// ([`DynamicsSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    /// [`reset`](Self::reset): the offsets set the threshold and the times frame by frame, and no
    /// figure of the controls bounds them.
    ///
    /// The two add because the gain can start easing for good only once the key filter's output
    /// reads as silence. Its ring is the section's tail to `floor` or to [`Db::FLOOR`], whichever is
    /// lower: the sum of the section's impulse response past that frame is under the floor
    /// ([`Section::tail`](tutti_dsp_section::Section::tail)), so past it every key within full
    /// scale comes out at or under the level of silence, however high the filter's `Q`. From then
    /// on the curve asks for its value at silence and the follower's figure counts from any gain
    /// change it has reached. That takes a curve that asks the same at every level under
    /// [`Db::FLOOR`] as at it, monotone there: the figure is [`Tail::Unknown`] with a key filter on
    /// and a curve whose gain change still moves under the floor (an upward range or a threshold
    /// not reached by then), since the filter's ring reads levels under the floor before it is 0.
    ///
    /// The tail is of the gain: the output is silent as soon as its input is. The
    /// makeup ramp counts its full length (the built one, or that of
    /// [`retarget_clamped_in`](Self::retarget_clamped_in)) while it is moving and nothing once it has arrived (or
    /// [`jump_to_target`](Self::jump_to_target) took it there).
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let d = &self.design;
        let now = TailSet {
            key: self.key.tail(floor),
            follower: &d.follower,
            curve: &d.curve,
            threshold: d.threshold,
            ramp: self.makeup.is_moving().then_some(self.ramp),
            makeup: self.highest_makeup(),
        };
        self.tail_of(now, floor)
    }

    /// The tail [`tail`](Self::tail) would report if `controls` were taken, without changing the
    /// processor: the makeup ramp counts where it is moving now or the makeup would move it.
    pub(crate) fn tail_at(&self, controls: &DynamicsControls<C>, floor: Db) -> Tail {
        let makeup = F::from_design(clamp_db(controls.makeup, -MAX_MAKEUP, MAX_MAKEUP).get());
        let asked = TailSet {
            key: self.key.tail_at(controls.key_filter, floor),
            follower: &Follower::new(controls.times, self.rate),
            curve: &controls.curve,
            threshold: F::from_unit(controls.curve.threshold()),
            ramp: if self.makeup.target() != makeup {
                Some(self.steps)
            } else {
                self.makeup.is_moving().then_some(self.ramp)
            },
            makeup: self.highest_makeup().max(makeup.into()),
        };
        self.tail_of(asked, floor)
    }

    /// The tail of the gain `set` describes.
    fn tail_of(&self, set: TailSet<'_, F, C>, floor: Db) -> Tail {
        let TailSet {
            key,
            follower,
            curve,
            threshold,
            ramp,
            makeup,
        } = set;
        if self.modulated {
            return Tail::Unknown;
        }
        let rest = rest_change(curve, threshold);
        if key != Tail::None && curve.gain_change(F::from_design(UNDER_FLOOR), threshold) != rest {
            return Tail::Unknown;
        }
        // The farthest the gain change can be from its rest when the key goes silent: what the curve
        // asks of a key at full scale, or what an earlier curve or offset left.
        let full = curve.gain_change(F::ZERO, threshold);
        let away = (self.change.get() - rest).abs();
        let travel = (full - rest).abs().max(away).max(self.carried);
        let floor_followed = gain_floor(floor, travel.into(), Into::<f64>::into(rest) + makeup);
        let follow = if rest == F::ZERO {
            follower.release_tail(floor_followed)
        } else {
            follower
                .release_tail(floor_followed)
                .max(follower.attack_tail(floor_followed))
        };
        key.then(follow).max(ramp.map_or(Tail::None, ramp_tail))
    }

    /// The curve in force.
    pub(crate) fn curve(&self) -> &C {
        &self.design.curve
    }

    /// Whether the level is measured through a key filter.
    /// The most the key filter lifts its input's peak (see [`KeyPath::lift`]).
    pub(crate) fn key_lift(&self) -> Option<Db> {
        self.key.lift()
    }

    /// As [`key_lift`](Self::key_lift) were `filter` taken.
    pub(crate) fn key_lift_of(&self, filter: KeyFilter) -> Option<Db> {
        self.key.lift_of(filter)
    }

    /// The ring of the key filter to `floor` (see [`KeyPath::tail`]).
    pub(crate) fn key_ring(&self, floor: Db) -> Tail {
        self.key.tail(floor)
    }

    /// As [`key_ring`](Self::key_ring) were `filter` taken.
    pub(crate) fn key_ring_of(&self, filter: KeyFilter, floor: Db) -> Tail {
        self.key.tail_at(filter, floor)
    }

    /// The most makeup the output can have from now on, in dB: the ramp's value or its target,
    /// whichever is higher.
    pub(crate) fn highest_makeup(&self) -> f64 {
        Into::<f64>::into(self.makeup.now()).max(self.makeup.target().into())
    }

    /// Runs the block's input into its output, scaled by one gain from the loudest channel of
    /// `key`, through the key filter while it is on (the signal it gains is never filtered).
    /// Channel `c` of the input feeds channel `c` of the output. The makeup moves along its ramp,
    /// one step a frame.
    ///
    /// `signals` offset the threshold, the makeup, the attack and the release frame by frame
    /// ([`DynamicsSignals`]). A call whose offsets are all zero runs the loop that reads no signal.
    /// `key` is the signal the level is measured on:
    /// pass `block.input()` to measure the input itself, or an empty [`Planes::default()`] for none
    /// (silence). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the processor's width, the key has
    /// channels at another frame count than the block or a signal is shorter than the block.
    /// Nothing is processed then.
    pub fn process(
        &mut self,
        signals: DynamicsSignals<'_, F>,
        key: Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        expect_key(block, &key)?;
        let frames = block.frames();
        signals.check(frames)?;
        let driven = self.modulated;
        self.modulated = !signals.is_zero(frames);
        if driven && !self.modulated {
            self.carry();
        }
        let (input, mut output) = block.split();
        if self.modulated {
            self.modulated_frames(&signals, &key, &input, &mut output);
            return Ok(());
        }
        let d = self.design;
        let makeup = self.makeup.block(frames);
        for_chunks(frames.get(), |chunk, gains| {
            self.key.levels(&key, chunk.clone(), gains);
            for (k, g) in gains.iter_mut().enumerate() {
                let i = chunk.start + k;
                let target = d.curve.gain_change(level_db(*g), d.threshold);
                let change = d.follower.step_by_depth(&mut self.change, target);
                self.deepest = self.deepest.max(change.abs());
                *g = finite_db_gain(makeup.value_at(i) + change);
            }
            scale_by_gains(&input, &mut output, chunk, gains);
        });
        Ok(())
    }

    /// The loop of [`process`](Self::process) whose controls move by the offsets of `signals`.
    fn modulated_frames(
        &mut self,
        signals: &DynamicsSignals<'_, F>,
        key: &Planes<'_, F>,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
    ) {
        let frames = Samples::new(input.frames().get());
        let d = self.design;
        let makeup = self.makeup.block(frames);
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
        let most = MAX_MAKEUP.get();
        for_chunks(frames.get(), |chunk, gains| {
            self.key.levels(key, chunk.clone(), gains);
            for (k, g) in gains.iter_mut().enumerate() {
                let i = chunk.start + k;
                let threshold = moved(&signals.threshold, d.threshold_db, i, -limit, limit)
                    .map_or(d.threshold, F::from_design);
                let follower = Follower::from_poles(
                    attack.pole_at(&signals.attack, i),
                    release.pole_at(&signals.release, i),
                );
                let target = d.curve.gain_change(level_db(*g), threshold);
                let change = follower.step_by_depth(&mut self.change, target);
                self.deepest = self.deepest.max(change.abs());
                let base = makeup.value_at(i);
                let made_up = moved(&signals.makeup, base.into(), i, -most, most)
                    .map_or(base, F::from_design);
                *g = finite_db_gain(made_up + change);
            }
            scale_by_gains(input, output, chunk, gains);
        });
    }

    /// Records whether an offset of the last call moved a control, for a caller that renders one
    /// call of its own in several of this processor's.
    pub(crate) fn set_modulated(&mut self, modulated: bool) {
        self.modulated = modulated;
    }
}

#[cfg(test)]
mod tests;
