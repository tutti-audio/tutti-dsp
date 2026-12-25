use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, Ramp, db_to_gain};
use tutti_dsp_section::OnePoleState;
use tutti_units::{Amplitude, Db, Latency, SampleRate, Samples, Tail};

use crate::Follower;
use crate::common::{clamp_db, for_chunks, moved, ramp_tail, scale_by_gains};
use crate::error::{ControlsError, within};
use crate::follower::gain_floor;
use crate::key::key_levels;
use crate::transient_detector::{TransientTimes, envelope_follower};

/// The controls of a [`TransientShaper`]: the dB the two branches of the gain reach.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransientControls {
    /// The most the gain adds while the fast envelope is above the slow one, the start of a note.
    /// Within [`MAX_AMOUNT`](TransientControls::MAX_AMOUNT) either way.
    pub attack: Db,
    /// The most the gain adds while the fast envelope is below the slow one, the decay of a note
    /// and the room sound. (The knob is called sustain, as on common products, though it acts on
    /// the decay.) Within [`MAX_AMOUNT`](TransientControls::MAX_AMOUNT) either way.
    pub sustain: Db,
}

impl TransientControls {
    /// The most either amount reaches, either way: 24 dB.
    pub const MAX_AMOUNT: Db = Db::new(24.0);

    /// No change: both amounts 0 dB.
    pub const DEFAULT: Self = Self {
        attack: Db::UNITY,
        sustain: Db::UNITY,
    };
}

impl Default for TransientControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The per-frame offsets a [`TransientShaper`] adds to its amounts, in the audio's float. Both are
/// required: an amount that nothing drives takes a signal of zeros, which leaves the amount as it is,
/// bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](TransientShaper::process) refuses a shorter one and renders nothing.
///
/// Each frame's offset is added by its law to the amount's ramped value and the sum is clamped into
/// [`MAX_AMOUNT`](TransientControls::MAX_AMOUNT) either way. An offset is never smoothed. A frame
/// that is not finite, or whose result is not finite, is an offset of 0.
#[derive(Clone, Copy, Debug)]
pub struct TransientSignals<'a, F> {
    /// The offset of the attack amount, in dB
    /// ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds it).
    pub attack: Modulation<'a, F>,
    /// The offset of the sustain amount, in dB.
    pub sustain: Modulation<'a, F>,
}

/// The gain in dB at the envelopes `fast` and `slow` (both at least 0 and finite) for the amounts
/// `attack` and `sustain`: the closed form of the shaper.
#[inline]
fn gain_db<F: Float>(fast: F, slow: F, attack: F, sustain: F) -> F {
    if fast > slow {
        attack * (F::ONE - slow / fast)
    } else if slow > fast {
        sustain * (F::ONE - fast / slow)
    } else {
        F::ZERO
    }
}

/// A transient shaper of any width: one gain from the loudest channel's fast and slow envelopes,
/// applied to every channel.
///
/// A transient is where the signal's fast envelope runs ahead of its slow one. With `f` the fast
/// envelope and `s` the slow one of the loudest channel, the gain in dB is
///
/// ```text
///   attack  * (1 - s / f)   while f > s   (the onset of a note)
///   sustain * (1 - f / s)   while s > f   (its decay)
///   0                       while f = s
/// ```
///
/// so a steady level changes nothing, the onset is lifted or cut by up to `attack` dB and the decay
/// by up to `sustain` dB. The two envelopes are one-pole followers of the level, with the time
/// constants the shaper is built with: the fast one catches a note's attack, the slow one follows the
/// body. The gain law is this crate's own design: transient shapers are common but not
/// standardised. The amounts ramp over the `steps` the shaper was built with.
///
/// It has no latency (the detector is on the signal, never ahead of it). Its output is silent as soon as
/// its signal is, but its envelopes keep falling after, and [`tail`](Self::tail) says for how long. A NaN or an
/// infinite sample reads as quiet.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{
///     TransientControls, TransientShaper, TransientSignals, TransientTime, TransientTimes,
/// };
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Db, SampleRate, Samples, Seconds};
///
/// let time = |s| TransientTime::new(Seconds::new(s)).unwrap();
/// let times = TransientTimes::new(time(0.001), time(0.05))?;
/// let mut shaper = TransientShaper::<f32>::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     times,
///     Samples::new(240),
/// );
/// shaper.retarget(&TransientControls { attack: Db::new(6.0), sustain: Db::new(-6.0) }).unwrap();
/// shaper.jump_to_target();
/// let input = [0.0f32, 1.0, 1.0, 1.0];
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing drives the amounts.
/// let zeros = [0.0f32; 4];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// shaper.process(TransientSignals { attack: still, sustain: still }, &mut block).unwrap();
/// // The onset is louder than the input it follows.
/// assert!(output[1] > 1.0);
/// # Ok::<(), tutti_dsp_dynamics::TransientTimesError>(())
/// ```
#[derive(Clone, Debug)]
pub struct TransientShaper<F: Float> {
    width: ChannelCount,
    fast: Follower<F>,
    slow: Follower<F>,
    fast_level: OnePoleState<F>,
    slow_level: OnePoleState<F>,
    /// The frames the amounts ramp over.
    steps: Samples,
    attack: Ramp<F>,
    sustain: Ramp<F>,
    /// Whether an offset of the last call moved an amount.
    modulated: bool,
}

impl<F: Float> TransientShaper<F> {
    /// A shaper of `width` channels at `rate` whose fast envelope has the time constant
    /// `times.fast()` and whose slow one has `times.slow()`, at no change; the amounts ramp over
    /// `steps` frames. Allocates nothing: the state is two values.
    ///
    /// The times are the pair of a [`TransientDetector`](crate::TransientDetector): each from
    /// 0.1 ms to 1 s, the fast one the shorter, which [`TransientTimes`] checks when it is built.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        times: TransientTimes,
        steps: Samples,
    ) -> Self {
        Self {
            width,
            fast: envelope_follower(times.fast(), rate),
            slow: envelope_follower(times.slow(), rate),
            fast_level: OnePoleState::ZERO,
            slow_level: OnePoleState::ZERO,
            steps,
            attack: Ramp::new(F::ZERO).with_steps(steps),
            sustain: Ramp::new(F::ZERO).with_steps(steps),
            modulated: false,
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Back to silence: both envelopes at 0 and the amounts at rest. Allocates nothing.
    pub fn reset(&mut self) {
        self.fast_level = OnePoleState::ZERO;
        self.slow_level = OnePoleState::ZERO;
        self.jump_to_target();
        self.modulated = false;
    }

    /// Whether either amount is still ramping toward its target, so that a frame of silence moves
    /// it. [`reset`](Self::reset) takes a ramping amount to its target: a caller that would replay
    /// the ramps over frames it skips ([`advance`](Self::advance)) does not reset while this is
    /// true.
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.attack.is_moving() || self.sustain.is_moving()
    }

    /// Moves the shaper on as `frames` frames of silence at offsets of zero
    /// ([`TransientSignals`]) would, bit for bit, without running them, in constant time: the
    /// amounts go along their ramps.
    ///
    /// Both envelopes have to be at 0, as after [`reset`](Self::reset) with nothing but silence
    /// since. Envelopes still falling are not moved on.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.attack.advance(frames);
        self.sustain.advance(frames);
        self.modulated = false;
    }

    /// Sets the amounts to their target at once, without a ramp.
    pub fn jump_to_target(&mut self) {
        self.attack.jump_to_target();
        self.sustain.jump_to_target();
    }

    /// Aims at `controls`: the amounts ramp. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for an amount that is not finite
    /// or is past 24 dB either way ([`MAX_AMOUNT`](TransientControls::MAX_AMOUNT)). Nothing changes
    /// then. [`retarget_clamped`](Self::retarget_clamped) moves the amounts into the range instead
    /// of refusing them.
    pub fn retarget(&mut self, controls: &TransientControls) -> Result<(), ControlsError> {
        let max = TransientControls::MAX_AMOUNT.get();
        let attack = within(
            "attack",
            controls.attack.get(),
            -max,
            max,
            "within 24 dB either way",
        )?;
        let sustain = within(
            "sustain",
            controls.sustain.get(),
            -max,
            max,
            "within 24 dB either way",
        )?;
        self.adopt(attack, sustain);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with each amount moved into 24 dB either way
    /// ([`MAX_AMOUNT`](TransientControls::MAX_AMOUNT)), so no controls are refused. An amount that
    /// is NaN reads as 0 dB. Controls that [`retarget`](Self::retarget) accepts take effect as they
    /// do there. Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &TransientControls) {
        let max = TransientControls::MAX_AMOUNT;
        self.adopt(
            clamp_db(controls.attack, -max, max).get(),
            clamp_db(controls.sustain, -max, max).get(),
        );
    }

    /// Aims the amounts, `attack` and `sustain` dB, which are in range.
    fn adopt(&mut self, attack: f64, sustain: f64) {
        for (ramp, to) in [(&mut self.attack, attack), (&mut self.sustain, sustain)] {
            ramp.retarget(F::from_design(to));
        }
    }

    /// No latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the signal goes silent what is left of the two envelopes stops being heard: a
    /// signal that comes back past it comes out within `floor` of the peak before the silence of
    /// what a shaper with no history makes of it. The amounts' ramp where that is longer.
    /// [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// The gain is a function of the two envelopes' ratio, so what is left of them counts against
    /// the envelopes of the sound that comes back, however quiet, and those start at one step of
    /// the fast pole, `1 - decay` of the sound's level. So each envelope is counted to `floor`
    /// times that step, over the gain's slope in the ratio (the larger amount times `ln 10 / 20`)
    /// and the most the gain lifts: `ceil(ln(f) / ln(decay))` frames of the longer time constant at
    /// that floor `f`, and one frame more (see [`Dynamics::tail`](crate::Dynamics::tail)). With
    /// both amounts 0 the gain does not move, and the count is to `floor`. The amounts count the
    /// ramp's full length while one is moving and nothing once both have arrived (or
    /// [`jump_to_target`](Self::jump_to_target) took them there).
    ///
    /// The tail is of the gain and not of the output, which is silent as soon as its input is.
    ///
    /// The figure is for offsets of zero. After a call in which an offset moved an amount
    /// ([`TransientSignals`]) it is [`Tail::Unknown`], until a call whose offsets are all zero or a
    /// [`reset`](Self::reset): the gain moves whenever an offset does.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated {
            return Tail::Unknown;
        }
        let left = self.left_floor(floor);
        let envelopes = self
            .fast
            .release_tail(left)
            .max(self.slow.release_tail(left));
        let ramp = if self.attack.is_moving() || self.sustain.is_moving() {
            ramp_tail(self.steps)
        } else {
            Tail::None
        };
        envelopes.max(ramp)
    }

    /// The floor the envelopes are counted to for the output to be within `floor`, as
    /// [`tail`](Self::tail) says, with the amounts where they are or where they go.
    fn left_floor(&self, floor: Db) -> Db {
        let ends = |ramp: &Ramp<F>| -> [f64; 2] { [ramp.now().into(), ramp.target().into()] };
        let amounts = [ends(&self.attack), ends(&self.sustain)];
        let (travel, lift) = amounts
            .iter()
            .flatten()
            .fold((0.0f64, 0.0f64), |(travel, lift), &amount| {
                (travel.max(amount.abs()), lift.max(amount))
            });
        if travel == 0.0 {
            return floor;
        }
        let step = 1.0 - Into::<f64>::into(self.fast.attack_pole().decay());
        let counted = gain_floor(floor, travel, lift);
        Db::new(counted.get() + Db::from_amplitude(Amplitude::clamped(step)).get())
    }

    /// Runs the block's input into its output, scaled by one gain from the loudest channel's
    /// envelopes. `signals` offset the amounts frame by frame ([`TransientSignals`]). A call whose
    /// offsets are all zero reads no signal. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the shaper's width or a signal is shorter
    /// than the block. Nothing is processed then.
    pub fn process(
        &mut self,
        signals: TransientSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        signals.attack.check(frames)?;
        signals.sustain.check(frames)?;
        self.modulated = !(signals.attack.is_zero(frames) && signals.sustain.is_zero(frames));
        let (input, mut output) = block.split();
        let attack = self.attack.block(frames);
        let sustain = self.sustain.block(frames);
        let most = TransientControls::MAX_AMOUNT.get();
        let offset = |signal: &Modulation<'_, F>, base: F, i: usize| {
            moved(signal, base.into(), i, -most, most).map_or(base, F::from_design)
        };
        for_chunks(frames.get(), |chunk, gains| {
            key_levels(&input, chunk.clone(), gains);
            for (k, g) in gains.iter_mut().enumerate() {
                let i = chunk.start + k;
                let fast = self.fast.step(&mut self.fast_level, *g);
                let slow = self.slow.step(&mut self.slow_level, *g);
                let (mut up, mut down) = (attack.value_at(i), sustain.value_at(i));
                if self.modulated {
                    up = offset(&signals.attack, up, i);
                    down = offset(&signals.sustain, down, i);
                }
                *g = db_to_gain(gain_db(fast, slow, up, down));
            }
            scale_by_gains(&input, &mut output, chunk, gains);
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests;
