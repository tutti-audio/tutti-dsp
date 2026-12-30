use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, Ramp, db_to_gain};
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_section::OnePoleState;
use tutti_units::{Amplitude, Db, Latency, SampleRate, Samples, Tail};

use crate::Follower;
use crate::common::{clamp_db, for_chunks, moved, ramp_tail, scale_by_gains};
use crate::error::{ControlsError, within};
use crate::follower::gain_floor;
use crate::key::key_levels;
use crate::transient_detector::{TransientTimes, envelope_follower};

/// The settings of a [`TransientShaper`]: how much to boost or cut hits and decays.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransientControls {
    /// The change at the start of a note, its *attack* or *transient*, in dB.
    ///
    /// Within [`MAX_AMOUNT`](TransientControls::MAX_AMOUNT) either way.
    pub attack: Db,
    /// The change in the decay of a note and the room sound, in dB.
    ///
    /// The name is the usual one on products, though it acts on the decay. Within
    /// [`MAX_AMOUNT`](TransientControls::MAX_AMOUNT) either way.
    pub sustain: Db,
}

impl TransientControls {
    /// The largest amount either way: 24 dB.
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

/// Changes to a [`TransientShaper`]'s amounts, one value per frame.
///
/// Both fields are required. An amount that nothing moves takes a signal of zeros, which leaves it
/// exactly as it is. A signal must be at least as long as the block.
///
/// Each value is added to the amount (after its glide), and the sum stays within
/// [`MAX_AMOUNT`](TransientControls::MAX_AMOUNT) either way. Values are not smoothed. A frame that
/// is not finite, or whose result is not finite, counts as 0. See [`TransientShaper`] for an
/// example.
#[derive(Clone, Copy, Debug)]
pub struct TransientSignals<'a, F> {
    /// The change of the attack amount, in dB with
    /// [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    pub attack: Modulation<'a, F>,
    /// The change of the sustain amount, in dB.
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

/// A transient shaper: it makes the hit at the start of each note louder or softer.
///
/// Turn the *attack* up to make drums punchier, or down to soften them. Turn the *sustain* down to
/// take out some room sound. Unlike a compressor, it does not depend on how loud the signal is,
/// only on whether it is rising or falling.
///
/// One gain, from the loudest channel, applies to every channel.
///
/// # Examples
///
/// A step up from silence is a hit, and a +6 dB attack makes it louder:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{
///     TransientControls, TransientShaper, TransientSignals, TransientTimes,
/// };
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::{Db, SampleRate, Samples};
///
/// let mut shaper = TransientShaper::<f32>::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     TransientTimes::default(),
///     Samples::new(240),
/// );
/// shaper.retarget(&TransientControls { attack: Db::new(6.0), sustain: Db::new(-6.0) }).unwrap();
/// shaper.jump_to_target();
///
/// let input = [0.0f32, 1.0, 1.0, 1.0];
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing moves the amounts while this block plays.
/// let zeros = [0.0f32; 4];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// shaper.process(TransientSignals { attack: still, sustain: still }, &mut block).unwrap();
/// assert_eq!(output[0], 0.0);
/// assert!(output[1] > 1.0); // the hit is louder
/// ```
///
/// # How it works
///
/// It follows the level with a *fast* envelope and a *slow* one. While the fast one is ahead, a
/// note is starting. While it is behind, a note is dying. With `f` the fast and `s` the slow, the
/// gain in dB is:
///
/// ```text
/// attack  * (1 - s / f)   while f > s
/// sustain * (1 - f / s)   while s > f
/// 0                       while f = s
/// ```
///
/// So a steady level is left alone. Transient shapers are common but not standardised, and this
/// gain law is our own.
///
/// # Latency, tail and bad input
///
/// There is no latency. The output is silent as soon as the input is, but the envelopes keep
/// falling, and [`tail`](Self::tail) says for how long. A NaN or infinite sample reads as quiet.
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
    /// Creates a shaper of `width` channels at `rate`, changing nothing yet.
    ///
    /// `times` are the time constants of the fast and slow envelopes, the same kind a
    /// [`TransientDetector`](crate::TransientDetector) takes. A change of amount glides over
    /// `steps` frames. It does not allocate.
    ///
    /// See [`TransientShaper`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Forgets the past: both envelopes at 0, glides finished. It does not allocate.
    pub fn reset(&mut self) {
        self.fast_level = OnePoleState::ZERO;
        self.slow_level = OnePoleState::ZERO;
        self.jump_to_target();
        self.modulated = false;
    }

    /// Returns `true` while an amount is still gliding to its new value.
    ///
    /// [`reset`](Self::reset) finishes a glide at once, so do not reset while this is `true` if you
    /// mean to replay it over frames you skip with [`advance`](Self::advance).
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.attack.is_moving() || self.sustain.is_moving()
    }

    /// Moves the shaper on by `frames` of silence without processing them, in constant time.
    ///
    /// Call it while [`is_at_rest`](Self::is_at_rest) is `true`, after [`reset`](Self::reset), or
    /// after silence for [`tail`](Self::tail) frames. Falling envelopes are not moved on.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{TransientControls, TransientShaper, TransientTimes};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut shaper = TransientShaper::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     TransientTimes::default(),
    /// #     Samples::new(240),
    /// # );
    /// shaper.reset();
    /// shaper.advance(Samples::new(48_000)); // a second of silence, skipped
    /// assert!(!shaper.is_ramping());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // A gain still on its way is put where the silence ends; one at rest, or gliding, is left
        // to the bit.
        let is_settling = !self.is_ramping() && !self.is_at_rest();
        self.attack.advance(frames);
        self.sustain.advance(frames);
        if is_settling {
            self.fast_level = OnePoleState::ZERO;
            self.slow_level = OnePoleState::ZERO;
        }
        self.modulated = false;
    }

    /// Returns `true` if more silence would change nothing but a glide: both envelopes have
    /// stopped falling.
    ///
    /// It is for frames with no per-frame changes. See [`TransientShaper`] for an example.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        let (mut fast, mut slow) = (self.fast_level, self.slow_level);
        self.fast.step(&mut fast, F::ZERO);
        self.slow.step(&mut slow, F::ZERO);
        !self.modulated && fast == self.fast_level && slow == self.slow_level
    }

    /// Finishes a glide of the amounts at once.
    ///
    /// See [`TransientShaper`] for an example.
    pub fn jump_to_target(&mut self) {
        self.attack.jump_to_target();
        self.sustain.jump_to_target();
    }

    /// Changes the amounts, which glide to their new values. It does not allocate.
    ///
    /// [`retarget_clamped`](Self::retarget_clamped) moves bad values into range instead of refusing
    /// them.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] if an amount is not
    /// finite or past 24 dB either way ([`MAX_AMOUNT`](TransientControls::MAX_AMOUNT)). Nothing
    /// changes then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{TransientControls, TransientShaper, TransientTimes};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut shaper = TransientShaper::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     TransientTimes::default(),
    /// #     Samples::new(240),
    /// # );
    /// let big = TransientControls { attack: Db::new(30.0), ..TransientControls::DEFAULT };
    /// assert!(shaper.retarget(&big).is_err());
    /// assert!(!shaper.is_ramping()); // nothing changed
    /// ```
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

    /// Changes the amounts, moving a bad value into range instead of refusing it.
    ///
    /// A NaN reads as 0 dB. Good settings act as with [`retarget`](Self::retarget). It does not
    /// allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{TransientControls, TransientShaper, TransientTimes};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut shaper = TransientShaper::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     TransientTimes::default(),
    /// #     Samples::new(240),
    /// # );
    /// let big = TransientControls { attack: Db::new(30.0), ..TransientControls::DEFAULT };
    /// shaper.retarget_clamped(&big); // the attack stops at 24 dB
    /// assert!(shaper.is_ramping());
    /// ```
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

    /// Returns no latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the envelopes keep mattering after the input goes silent.
    ///
    /// A sound that returns after this time comes out within `floor` of the peak before the silence
    /// of what a new shaper would make of it. It also covers an amount's glide. `floor` is usually
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR). The output itself is silent as soon as the input
    /// is.
    ///
    /// It returns [`Tail::Unknown`] after a call in which a signal moved an amount, until a call
    /// whose signals are all zero or a [`reset`](Self::reset).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{TransientControls, TransientShaper, TransientTimes};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let mut shaper = TransientShaper::<f32>::new(
    /// #     ChannelCount::MONO,
    /// #     SampleRate::HZ_48000,
    /// #     TransientTimes::default(),
    /// #     Samples::new(240),
    /// # );
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// assert!(matches!(shaper.tail(TAIL_FLOOR), Tail::Finite(_)));
    /// ```
    // The gain is a function of the two envelopes' ratio, so what is left of them counts against
    // the envelopes of the sound that comes back, however quiet, and those start at one step of
    // the fast pole, `1 - decay` of the sound's level. So each envelope is counted to `floor`
    // times that step, over the gain's slope in the ratio (the larger amount times `ln 10 / 20`)
    // and the most the gain lifts: `ceil(ln(f) / ln(decay))` frames of the longer time constant at
    // that floor `f`, and one frame more (see [`Dynamics::tail`](crate::Dynamics::tail)). With
    // both amounts 0 the gain does not move, and the count is to `floor`. The amounts count the
    // ramp's full length while one is moving and nothing once both have arrived (or
    // [`jump_to_target`](Self::jump_to_target) took them there).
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

    /// Turns the block's input into its output, scaled by one gain from the loudest channel.
    ///
    /// `signals` moves the amounts frame by frame ([`TransientSignals`]). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the shaper's width or a signal is
    /// shorter than the block. Nothing is processed then.
    ///
    /// See [`TransientShaper`] for an example.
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

impl<F: Float> StatefulProcessor for TransientShaper<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        Self::is_ramping(self)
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
