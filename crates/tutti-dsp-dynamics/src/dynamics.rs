use core::ops::Range;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Ramp};
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_section::OnePoleState;
use tutti_units::{Ballistics, Db, Latency, SampleRate, Samples, Seconds, Tail};

use crate::Follower;
use crate::common::{
    MAX_MAKEUP, MAX_THRESHOLD, UNDER_FLOOR, clamp_db, finite_db_gain, for_chunks, has_arrived,
    level_db, moved, ramp_tail, scale_by_gains,
};
use crate::curve::GainCurve;
use crate::error::{ControlsError, within};
use crate::follower::DrivenPole;
use crate::follower::gain_floor;
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// The settings of a [`Dynamics`] processor.
///
/// The threshold, ratio and knee are not here: they belong to the curve, which is checked when it
/// is built. See [`Dynamics`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicsControls<C> {
    /// The curve that says how much to turn up or down at each level.
    pub curve: C,
    /// How fast the gain reacts: the *attack* and the *release*, as time constants.
    ///
    /// The attack applies while the gain moves farther from 0 dB, as when a loud note starts. The
    /// release applies while it moves back. A time constant is the time to cover about 63 % of the
    /// way.
    pub times: Ballistics,
    /// A gain added after compression, to make up the loudness it took away.
    ///
    /// It may be up to [`MAX_MAKEUP`] either way. A new value glides in so it does not click.
    pub makeup: Db,
    /// A filter on the signal the level is measured from, not on the sound.
    pub key_filter: KeyFilter,
}

/// Times of zero: the gain follows its curve at once.
pub(crate) fn instant() -> Ballistics {
    Ballistics::new(Seconds::ZERO, Seconds::ZERO).expect("zero times are finite and not negative")
}

impl<C> DynamicsControls<C> {
    /// Creates the settings of `curve` with no attack or release time, no makeup and no key filter.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{CompressorCurve, DynamicsControls, KeyFilter};
    /// use tutti_units::{Db, Seconds};
    ///
    /// let settings = DynamicsControls::new(CompressorCurve::default());
    /// assert_eq!(settings.times.attack(), Seconds::ZERO);
    /// assert_eq!(settings.makeup, Db::new(0.0));
    /// assert_eq!(settings.key_filter, KeyFilter::Off);
    /// ```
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
    /// The settings of the curve's default, with no times, makeup or key filter.
    fn default() -> Self {
        Self::new(C::default())
    }
}

/// Changes to a [`Dynamics`] processor's settings, one value per frame.
///
/// Use it to *modulate* a setting, to move it sample by sample. All four fields are required. A
/// setting that nothing moves takes a signal of zeros, which leaves it exactly as it is.
///
/// Each value is added to the setting (the makeup's after its glide), by the signal's *law*, and
/// the sum is clamped to the setting's range. Values are not smoothed. A frame that is not finite,
/// or whose result is not finite, counts as 0. A signal must be at least as long as the block.
///
/// See [`Dynamics`] for an example.
#[derive(Clone, Copy, Debug)]
pub struct DynamicsSignals<'a, F> {
    /// The change of the threshold, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum stays within [`MAX_THRESHOLD`] either way.
    pub threshold: Modulation<'a, F>,
    /// The change of the makeup, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// The sum stays within [`MAX_MAKEUP`] either way.
    pub makeup: Modulation<'a, F>,
    /// The change of the attack time.
    ///
    /// Use [`Octaves`](tutti_dsp_interpolation::Offset::Octaves): +1 doubles the time and -1 halves
    /// it, whatever it is, and it never goes below 0. A time of 0 stays 0.
    ///
    /// A [`Linear`](tutti_dsp_interpolation::Offset::Linear) change in seconds that suits a 100 ms
    /// time would wipe out a 1 ms one. The sum is clamped to 0 or more.
    pub attack: Modulation<'a, F>,
    /// The change of the release time, used as [`attack`](Self::attack) is.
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

/// A compressor, or an expander: it turns the volume up or down to follow how loud the sound is.
///
/// A [`CompressorCurve`](crate::CompressorCurve) evens out a voice: loud words are turned down and
/// quiet ones left alone. An [`UpwardCompressorCurve`](crate::UpwardCompressorCurve) lifts the
/// quiet ones instead. An [`UpwardExpanderCurve`](crate::UpwardExpanderCurve) makes loud ones
/// louder.
///
/// The level comes from the *key*, the signal that is measured: the sound itself, or another one
/// (a *side-chain*). One gain is applied to every channel, so the stereo image does not shift.
///
/// To silence noise between words use a [`Gate`](crate::Gate). To stop peaks use a
/// [`Limiter`](crate::Limiter).
///
/// # Examples
///
/// A quiet part and a loud part through a 4:1 compressor over -20 dB:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals, GAIN_RAMP};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{CompressionRatio, Db, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let ratio = Some(CompressionRatio::new(4.0).unwrap());
/// let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
/// let ramp = GAIN_RAMP.to_samples_ceil(rate);
/// let mut compressor = Dynamics::<f32, _>::new(ChannelCount::MONO, rate, ramp, curve);
///
/// // 32 loud samples at 0 dB, then 32 quiet ones at -26 dB.
/// let mut input = [1.0f32; 64];
/// input[32..].fill(0.05);
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = [0.0f32; 64];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
/// // The compressor listens to the sound it compresses.
/// compressor.process(signals, block.input(), &mut block).unwrap();
///
/// // Loud is 20 dB over the threshold: 4:1 leaves 5 dB, a cut of 15 dB.
/// let want = 10f32.powf(-15.0 / 20.0);
/// assert!((output[0] - want).abs() < 1e-5);
/// // Quiet is under the threshold: unchanged.
/// assert_eq!(output[63], 0.05);
/// ```
///
/// # Attack and release
///
/// The gain does not jump. The *attack* time is how fast it turns down when a loud part starts, and
/// the *release* how fast it comes back. A new processor has both at 0, so it reacts at once.
///
/// Set them with [`retarget`](Self::retarget), in [`DynamicsControls::times`]. A release of any
/// length keeps its time, even in `f32`.
///
/// # Changing settings while playing
///
/// A new curve or new times take effect at once, and the release or attack smooths the result. A
/// new makeup glides over the `steps` given to [`new`](Self::new), and
/// [`jump_to_target`](Self::jump_to_target) skips the glide.
///
/// Per-frame changes go in [`DynamicsSignals`]. The ratio and the knee cannot be moved per frame.
///
/// # How it works
///
/// Each frame goes through three steps:
///
/// 1. The level of the key (its loudest channel, after the key filter) is read in dB.
/// 2. The [curve](crate::GainCurve) gives the gain change for that level.
/// 3. A [`Follower`] smooths the change, attack while it grows and release while it shrinks.
///
/// The gain `makeup + change` then multiplies every channel.
///
/// # Keys and bad input
///
/// To compress the sound by itself, pass `block.input()` as the key. A key with no channels is not
/// connected and reads as silence: a compressor leaves the sound alone, and an upward curve lifts
/// it as far as its range.
///
/// A key sample that is not finite reads as quiet. One in the signal comes out as itself, scaled,
/// and spoils nothing else.
///
/// # Latency, tail and memory
///
/// There is no latency. The output is silent as soon as the input is, but the gain keeps moving
/// after the key falls silent, and [`tail`](Self::tail) says for how long. Only [`new`](Self::new)
/// and cloning allocate.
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
    /// The farthest, in dB, the gain change was from a curve's rest when the curve, the threshold
    /// or an offset left it there, since the last reset: what the [tail](Self::tail) counts from
    /// where it is more than the curve itself can reach.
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
    /// Creates a processor of `width` channels at `rate` with `curve`.
    ///
    /// It has no attack or release time, no makeup and no key filter until
    /// [`retarget`](Self::retarget). The gain starts where [`reset`](Self::reset) puts it: at
    /// [`rest`](Self::rest), as after silence, but never above 0 dB. A `retarget` to another curve
    /// moves the rest and not the gain, so `reset` after it to start where the new curve has it.
    ///
    /// A new makeup glides over `steps` frames. The key filter covers
    /// `width` key channels, and it does not filter channels past that.
    ///
    /// It allocates, so do not call it from the audio thread. See [`Dynamics`] for an example.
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
        processor.gain_to_rest();
        processor
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Forgets the past, as if the processor had heard only silence.
    ///
    /// The gain change goes to [`rest`](Self::rest), where the curve in force has it on silence,
    /// but never above 0 dB. The meter goes to nothing and a makeup that was gliding arrives. It
    /// does not allocate.
    ///
    /// The rest is 0 dB for a compressor whose threshold is above silence, and a cut for a curve
    /// that cuts silence, which then starts cut. A curve that lifts silence starts at 0 dB, so that
    /// a loud sound that is playing at the reset does not meet a lift. Silence then brings the lift
    /// in, and [`is_at_rest`](Self::is_at_rest) is `false` until it has.
    ///
    /// This is about where the gain starts. The makeup is added to it, and a key filter starts
    /// empty: with a short attack, a lift can come in while the filter fills with a loud sound.
    ///
    /// # Examples
    ///
    /// An upward compressor lifts silence by its whole range, and starts without the lift:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{Dynamics, UpwardCompressorCurve};
    /// use tutti_units::{CompressionRatio, Db, SampleRate, Samples};
    ///
    /// let ratio = Some(CompressionRatio::new(2.0).unwrap());
    /// let curve =
    ///     UpwardCompressorCurve::new(Db::new(-40.0), ratio, Db::new(0.0), Db::new(12.0)).unwrap();
    /// let mut lift =
    ///     Dynamics::<f32, _>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240), curve);
    /// lift.reset();
    /// assert_eq!(lift.rest(), Db::new(12.0));
    /// assert!(!lift.is_at_rest()); // the gain is at 0 dB
    /// ```
    pub fn reset(&mut self) {
        self.gain_to_rest();
        self.deepest = F::ZERO;
        self.makeup.jump_to_target();
        self.key.reset();
        self.modulated = false;
    }

    /// Puts the gain change where the curve in force has it on silence, or at 0 dB if that is a
    /// lift.
    fn gain_to_rest(&mut self) {
        self.change = OnePoleState::new(self.rest_change().min(F::ZERO));
        self.carried = F::ZERO;
    }

    /// Returns `true` if more silence would change nothing, so you may skip it.
    ///
    /// The makeup is not gliding, the key filter has stopped ringing, and the gain change has
    /// arrived at [`rest`](Self::rest). It is for frames with no per-frame changes: if a signal
    /// moves a setting, do not skip.
    ///
    /// # Current implementation
    ///
    /// A gain change falling toward 0 dB arrives only when flush-to-zero (which turns tiny numbers
    /// into 0) has taken it there. A rest that is not 0 dB is reached exactly, later than
    /// [`tail`](Self::tail) at -120 dB says. The [`take_deepest`](Self::take_deepest) reading does
    /// not count. The call costs one step of the follower and a pass over the filter's states.
    ///
    /// # Examples
    ///
    /// A new compressor has nothing to do on silence:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsControls, GAIN_RAMP};
    /// # use tutti_units::{CompressionRatio, Db, SampleRate};
    /// # let rate = SampleRate::HZ_48000;
    /// # let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// # let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// # let mut compressor =
    /// #     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
    /// assert!(compressor.is_at_rest());
    /// assert_eq!(compressor.rest(), Db::new(0.0));
    /// ```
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

    /// Returns the gain change the curve asks for while the key is silent.
    ///
    /// It is where the gain ends up once the key stays silent: 0 dB for a compressor whose
    /// threshold is above silence, and the lift for an upward curve that lifts silence.
    ///
    /// See [`is_at_rest`](Self::is_at_rest) for an example.
    #[must_use]
    pub fn rest(&self) -> Db {
        Db::new(self.rest_change().into())
    }

    fn rest_change(&self) -> F {
        rest_change(&self.design.curve, self.design.threshold)
    }

    /// Returns `true` while the makeup is still gliding to its new value.
    ///
    /// [`reset`](Self::reset) ends a glide at once. So do not reset while this is `true` if you
    /// mean to replay it over frames you skip with [`advance`](Self::advance).
    #[must_use]
    pub fn is_makeup_ramping(&self) -> bool {
        self.makeup.is_moving()
    }

    /// Moves the processor on by `frames` of silent key without processing them.
    ///
    /// It is the same as processing them with no per-frame changes, in constant time: the makeup
    /// moves along its glide. A gain that rests off 0 dB is read by the next
    /// [`take_deepest`](Self::take_deepest).
    ///
    /// Only call it when the gain and the key filter are already where silence leaves them. That is
    /// so while [`is_at_rest`](Self::is_at_rest) has been true and only the makeup has changed
    /// since, after [`reset`](Self::reset) unless the curve lifts silence, and after silence for
    /// [`tail`](Self::tail) frames, then to within the floor that was asked. A gain or filter
    /// still on its way has no shortcut, so process those frames.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsControls, GAIN_RAMP};
    /// # use tutti_units::{CompressionRatio, Db, SampleRate};
    /// # let rate = SampleRate::HZ_48000;
    /// # let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// # let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// # let mut compressor =
    /// #     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
    /// # use tutti_units::Samples;
    /// compressor.reset();
    /// compressor.advance(Samples::new(48_000)); // one second of silence, skipped
    /// assert!(compressor.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // A gain still on its way is put where the silence ends; one at rest, or gliding, is left
        // to the bit.
        let is_settling = !self.makeup.is_moving() && !self.is_at_rest();
        self.makeup.advance(frames);
        self.deepest = self.deepest.max(self.change.get().abs());
        if is_settling {
            let rest = self.rest_change();
            if has_arrived(self.change.get(), rest) {
                self.change = OnePoleState::new(rest);
                self.carried = F::ZERO;
            }
            self.key.reset();
        }
        self.modulated = false;
    }

    /// Ends a makeup glide at once.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so the first block does not glide from
    /// the default.
    pub fn jump_to_target(&mut self) {
        self.makeup.jump_to_target();
    }

    /// Changes the settings.
    ///
    /// The curve and the times take effect at once, and the makeup glides. It does not allocate.
    ///
    /// [`retarget_clamped`](Self::retarget_clamped) moves bad values into range instead of refusing
    /// them. The curve and the times are checked where they are built.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] if the makeup is not
    /// within [`MAX_MAKEUP`] either way, and [`ControlsError::Design`] if the rate cannot build the
    /// key filter. Nothing changes then.
    ///
    /// # Examples
    ///
    /// A makeup that is too large is refused:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsControls, GAIN_RAMP};
    /// # use tutti_units::{CompressionRatio, Db, SampleRate};
    /// # let rate = SampleRate::HZ_48000;
    /// # let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// # let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// # let mut compressor =
    /// #     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
    /// let loud = DynamicsControls { makeup: Db::new(1_000.0), ..DynamicsControls::new(curve) };
    /// assert!(compressor.retarget(&loud).is_err());
    ///
    /// let fine = DynamicsControls { makeup: Db::new(6.0), ..DynamicsControls::new(curve) };
    /// assert!(compressor.retarget(&fine).is_ok());
    /// assert!(compressor.is_makeup_ramping());
    /// compressor.jump_to_target();
    /// assert!(!compressor.is_makeup_ramping());
    /// ```
    pub fn retarget(&mut self, controls: &DynamicsControls<C>) -> Result<(), ControlsError> {
        let makeup = self.check(controls)?;
        self.key.retarget(controls.key_filter)?;
        self.adopt(controls, makeup, self.steps);
        Ok(())
    }

    /// Changes the settings, moving a bad value into range instead of refusing it.
    ///
    /// A makeup past [`MAX_MAKEUP`] stops there, and a NaN makeup is 0 dB. The key filter's cutoff
    /// and `Q` move into the ranges of
    /// [`Svf::lowpass_clamped`](tutti_dsp_section::Svf::lowpass_clamped). Good settings act as with
    /// [`retarget`](Self::retarget).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsControls, GAIN_RAMP};
    /// # use tutti_units::{CompressionRatio, Db, SampleRate};
    /// # let rate = SampleRate::HZ_48000;
    /// # let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// # let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// # let mut compressor =
    /// #     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
    /// let odd = DynamicsControls { makeup: Db::new(f64::NAN), ..DynamicsControls::new(curve) };
    /// compressor.retarget_clamped(&odd); // the NaN reads as 0 dB
    /// assert!(!compressor.is_makeup_ramping());
    /// ```
    pub fn retarget_clamped(&mut self, controls: &DynamicsControls<C>) {
        self.retarget_clamped_in(controls, self.steps);
    }

    /// Changes the settings as [`retarget_clamped`](Self::retarget_clamped) does, with a glide of
    /// `steps` frames for a makeup that moves.
    ///
    /// A program that sends a new makeup every block can make each glide last one block. A makeup
    /// that is already the target keeps the glide it has. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsControls, GAIN_RAMP};
    /// # use tutti_units::{CompressionRatio, Db, SampleRate};
    /// # let rate = SampleRate::HZ_48000;
    /// # let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// # let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// # let mut compressor =
    /// #     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
    /// # use tutti_units::Samples;
    /// let louder = DynamicsControls { makeup: Db::new(6.0), ..DynamicsControls::new(curve) };
    /// compressor.retarget_clamped_in(&louder, Samples::new(64));
    /// compressor.advance(Samples::new(64));
    /// assert!(!compressor.is_makeup_ramping());
    /// ```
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

    /// Checks `controls` as [`retarget`](Self::retarget) does, changing nothing: the makeup in dB
    /// when they can run.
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

    /// Returns the largest gain change since the last call, in dB, and clears it.
    ///
    /// It is a size: a cut of 6 dB and a lift of 6 dB are both 6 dB, and 0 dB is no change. Call it
    /// once per screen refresh to drive a gain meter. It does not allocate.
    ///
    /// # Examples
    ///
    /// A loud block 20 dB over the threshold is cut by 15 dB, once:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_units::{CompressionRatio, Db, SampleRate, Samples};
    ///
    /// let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// let mut compressor =
    ///     Dynamics::<f32, _>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(240), curve);
    /// let input = [1.0f32; 64];
    /// let mut output = [0.0f32; 64];
    /// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    /// let zeros = [0.0f32; 64];
    /// let still = Modulation { law: Offset::Linear, frames: &zeros };
    /// let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
    /// compressor.process(signals, block.input(), &mut block).unwrap();
    ///
    /// assert!((compressor.take_deepest().get() - 15.0).abs() < 1e-4);
    /// assert_eq!(compressor.take_deepest(), Db::new(0.0)); // cleared by the first call
    /// ```
    pub fn take_deepest(&mut self) -> Db {
        Db::new(core::mem::replace(&mut self.deepest, F::ZERO).into())
    }

    /// Returns no latency: the level is read from the same frame it changes.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the gain keeps moving after the key goes silent, to within `floor`.
    ///
    /// The *tail* is the time a processor still changes after its input stops. It counts the key
    /// filter's ring-out, then the release, or the makeup glide if that is longer. `floor` is how
    /// close is close enough, usually [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR).
    ///
    /// The output itself is silent as soon as the input is. A signal that comes back after the tail
    /// comes out within `floor` of what a processor at rest would make of it.
    ///
    /// # Unknown
    ///
    /// It returns [`Tail::Unknown`] after a call in which a signal moved a setting, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// It is also `Unknown` with a key filter on, when the curve still changes below [`Db::FLOOR`].
    ///
    /// # Examples
    ///
    /// With no attack or release there is nothing to wait for, and a release makes a finite tail:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsControls, GAIN_RAMP};
    /// # use tutti_units::{CompressionRatio, Db, SampleRate};
    /// # let rate = SampleRate::HZ_48000;
    /// # let ratio = Some(CompressionRatio::new(4.0).unwrap());
    /// # let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
    /// # let mut compressor =
    /// #     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Ballistics, Seconds, Tail};
    ///
    /// assert_eq!(compressor.tail(TAIL_FLOOR), Tail::None);
    /// let times = Ballistics::new(Seconds::ZERO, Seconds::new(0.1)).unwrap();
    /// let slow = DynamicsControls { times, ..DynamicsControls::new(curve) };
    /// compressor.retarget(&slow).unwrap();
    /// assert!(matches!(compressor.tail(TAIL_FLOOR), Tail::Finite(_)));
    /// ```
    // A key that is silent has the level [`Db::FLOOR`]. For a curve that cuts, such as
    // [`CompressorCurve`](crate::CompressorCurve), the gain change at that level is 0 dB: the
    // follower eases back with the release time, and the figure is `ceil(ln(floor) / ln(decay))`
    // frames of the release pole (the release time constant in frames times the natural log of
    // the floor's amplitude ratio) and one frame more. For a curve that lifts, or a cut whose
    // threshold lies at or under the floor, the gain change at silence is not 0 dB and the
    // follower may move either way, so the slower of the attack and the release counts.
    //
    // The figure is of the output: past it, a signal resumed comes out within `floor` of the
    // input's peak of what a processor already at rest makes of it. The follower counts a
    // fraction of its distance, and a distance of `d` dB leaves the gain off by `d ln 10 / 20` of
    // itself for each part left, so where `d ln 10 / 20`, times the gain the output has at rest
    // (a lift and the makeup, where over 0 dB), is above 1 the follower is counted that much past
    // `floor`. `d` is the farthest the gain change can be from its rest: what the curve asks of a
    // key at full scale, or what an earlier curve or offset left, whichever is more. A gain change
    // that is already near its rest takes less.
    //
    // The two add because the gain can start easing for good only once the key filter's output
    // reads as silence. Its ring is the section's tail to `floor` or to [`Db::FLOOR`], whichever is
    // lower: the sum of the section's impulse response past that frame is under the floor
    // ([`Section::tail`](tutti_dsp_section::Section::tail)), so past it every key within full
    // scale comes out at or under the level of silence, however high the filter's `Q`. From then
    // on the curve asks for its value at silence and the follower's figure counts from any gain
    // change it has reached. That takes a curve that asks the same at every level under
    // [`Db::FLOOR`] as at it, monotone there: the figure is [`Tail::Unknown`] with a key filter on
    // and a curve whose gain change still moves under the floor (an upward range or a threshold
    // not reached by then), since the filter's ring reads levels under the floor before it is 0.
    //
    // The figure is for offsets of zero. After a call in which an offset moved a control
    // ([`DynamicsSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    // [`reset`](Self::reset): the offsets set the threshold and the times frame by frame, and no
    // figure of the controls bounds them.
    //
    // The tail is of the gain: the output is silent as soon as its input is. The
    // makeup ramp counts its full length (the built one, or that of
    // [`retarget_clamped_in`](Self::retarget_clamped_in)) while it is moving and nothing once it has arrived (or
    // [`jump_to_target`](Self::jump_to_target) took it there).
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

    /// Turns the block's input into its output, with one gain from the loudest channel of `key`.
    ///
    /// The key is the signal to measure. Pass `block.input()` to compress the sound by itself, or
    /// [`Planes::default`] for no key at all. The sound is never filtered, only the key.
    ///
    /// `signals` moves the settings frame by frame ([`DynamicsSignals`]). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the processor's width, the key has
    /// another number of frames than the block, or a signal is shorter than the block. Nothing is
    /// processed then.
    ///
    /// See [`Dynamics`] for an example.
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

/// Each method is the one of the same name on [`Dynamics`];
/// [`is_ramping`](StatefulProcessor::is_ramping) is [`Dynamics::is_makeup_ramping`].
/// [`is_at_rest`](StatefulProcessor::is_at_rest) is also `false` while the makeup glides. A curve
/// that lifts silence starts at 0 dB after `reset`, as [`Dynamics::reset`] says.
impl<F: Float, C: GainCurve + Send> StatefulProcessor for Dynamics<F, C> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.is_makeup_ramping()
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
