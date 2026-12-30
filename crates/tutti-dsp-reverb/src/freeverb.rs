use alloc::vec::Vec;
use core::cell::Cell;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, CombFilter, CombForm};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_section::{OnePole, Pole};
use tutti_units::{
    AllPassCoefficient, Bipolar, Db, Feedback, Gain, Latency, Mix, Normalized, PerTripDecay, Real,
    SampleRate, Samples, Tail,
};

use crate::chunk::{CHUNK, Chunks, mix_down, ramp_chunks};
use crate::loop_bound::{Trip, loop_sum, loop_tail};
use crate::network::{all_pass_chain_tail, all_pass_sum, share_of};
use crate::{Absorption, AllPass, Fdn, Line, Matrix, Network, Stage};

/// The all-pass coefficient.
const ALLPASS_GAIN: f64 = 0.5;
/// The frames the right channel's lines are longer than the left's, at 44.1 kHz.
const STEREO_SPREAD: usize = 23;
/// The comb lengths of the left channel at 44.1 kHz.
const COMBS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
/// The all-pass lengths of the left channel at 44.1 kHz.
const ALL_PASSES: [usize; 4] = [556, 441, 341, 225];
/// The longest line, in frames. No device rate reaches it (768 kHz needs 28,560 for the longest
/// comb): a rate no device has saturates here, so a build cannot allocate without bound.
const MAX_LINE: usize = 1 << 16;

/// A tuning scaled to `rate`, in whole frames: at least one and at most [`MAX_LINE`].
fn scale_tuning(rate: SampleRate, tuning: usize) -> NonZeroUsize {
    let frames =
        (<f64 as Real>::round(rate.get() / 44_100.0 * tuning as f64) as usize).min(MAX_LINE);
    NonZeroUsize::new(frames).unwrap_or(NonZeroUsize::MIN)
}

/// The two settings of a [`Freeverb`]: how big the room is and how soft its walls are.
///
/// Each is a [`Mix`], a number from 0 to 1, so every value makes a reverb that dies away.
///
/// # Examples
///
/// A big room with hard walls:
///
/// ```
/// use tutti_dsp_reverb::FreeverbControls;
/// use tutti_units::Mix;
///
/// let hall = FreeverbControls {
///     room: Mix::new(0.9).unwrap(),
///     damp: Mix::new(0.1).unwrap(),
/// };
/// // The settings become the feedback gain of the echoes and the damping of the high ones.
/// assert!((hall.feedback().get() - (0.9 * 0.28 + 0.7)).abs() < 1e-12);
/// assert!((hall.damping().get() - 0.04).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FreeverbControls {
    /// The room size: the larger, the longer it rings.
    ///
    /// It sets the comb filters' *feedback* (how much of each echo goes round again) to
    /// `room * 0.28 + 0.7`, from 0.7 to 0.98.
    pub room: Mix,
    /// The damping: the larger, the faster the high frequencies die, as on soft walls.
    ///
    /// It sets the pole of the one-pole low-pass in each comb's loop to `damp * 0.4`.
    pub damp: Mix,
}

impl FreeverbControls {
    /// A room size and a damping of one half.
    pub const DEFAULT: Self = Self {
        room: Mix::new(0.5).unwrap(),
        damp: Mix::new(0.5).unwrap(),
    };

    /// Returns the feedback the room size makes, `room * 0.28 + 0.7`, from 0.7 to 0.98.
    #[must_use]
    pub fn feedback(&self) -> Feedback {
        Feedback::clamped(self.room.get() * 0.28 + 0.7)
    }

    /// Returns the damping pole the settings make, `damp * 0.4`, from 0 to 0.4.
    #[must_use]
    pub fn damping(&self) -> Normalized {
        Normalized::clamped(self.damp.get() * 0.4)
    }
}

impl Default for FreeverbControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// A comb of `L` frames, gain `g` and damping pole `d` is the loop `v[n] = x[n] + g s[n]` with
// `s[n] = (1 - d) y[n] + d s[n - 1]` of its output `y[n] = v[n - L]` (PASP, "Freeverb"): an impulse
// comes back at `L`, and echo `k` at `kL` has been through `k - 1` passes of the one-pole, each
// scaled by `g`. An all-pass of `D` frames and coefficient 0.5 is Freeverb's own,
// `H(z) = ((1 + g) z^-D - 1) / (1 - g z^-D)`, which is not of unit magnitude. The input is scaled by
// [`FIXED_GAIN`](Self::FIXED_GAIN), so a caller feeds it at the level it wants wet. Lengths are
// Freeverb's, tuned at 44.1 kHz and scaled to the rate as given.
//
// The comb gain and the damping are the controls: each moves on a ramp the reverb owns, 20 ms in
// chunks of 32 frames ([`retarget`](Self::retarget)), so the output does not click when they move
// and does not depend on how the stream is cut into blocks. A NaN or an infinity that reaches a
// line is passed on in the block that wrote it, and the line is reset after that block.
//
// Freeverb is the [`Network`] of one feedback stage of eight lines through the identity (the
// combs are independent, [`Matrix::Identity`]) and four all-passes ([`network`](Self::network)): the
// decay and the tail of the reverb are what that value says.
/// The classic "Freeverb" room reverb: two settings, room size and damping.
///
/// Start here when you want a room around a dry sound and no more decisions. To choose the
/// reverberation time in seconds, use [`FdnReverb`](crate::FdnReverb).
///
/// It takes the mean of the input's channels and writes two output channels that differ, which
/// gives a stereo image. The output is only the echoes, scaled by [`FIXED_GAIN`](Self::FIXED_GAIN),
/// so mix the dry sound back in yourself.
///
/// # Examples
///
/// A click comes back after the shortest echo has gone round:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{Freeverb, FreeverbControls};
/// use tutti_units::{Mix, SampleRate};
///
/// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
/// reverb.retarget(&FreeverbControls {
///     room: Mix::new(0.8).unwrap(),
///     damp: Mix::new(0.5).unwrap(),
/// });
/// reverb.jump_to_target(); // start on these settings
///
/// let mut input = [0.0f32; 1_200];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 1_200];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// reverb.process(&mut block).unwrap();
///
/// // The left channel first echoes at 1,116 frames, the right one 23 frames later.
/// assert!(output[..1_116].iter().all(|&y| y == 0.0));
/// assert!((output[1_116] - 0.015).abs() < 1e-6);
/// assert!(output[1_200..1_200 + 1_139].iter().all(|&y| y == 0.0));
/// assert!((output[1_200 + 1_139] - 0.015).abs() < 1e-6);
/// ```
///
/// # What it is made of
///
/// Each output channel has eight damped comb filters side by side (a comb is a short echo that
/// repeats), then four all-passes in series, which blur the echoes without changing their level
/// much.
///
/// The right channel's lines are 23 frames longer, at 44.1 kHz. All lengths are Freeverb's, tuned
/// at 44.1 kHz and scaled to your rate.
///
/// # Changing settings while it plays
///
/// [`retarget`](Self::retarget) sets new settings, which arrive over 20 ms in steps of 32 frames.
/// The output does not click and does not depend on how you cut the stream into blocks.
///
/// [`set_frozen`](Self::set_frozen) is the original's freeze: what is in the reverb rings for ever.
///
/// # Bad input
///
/// A NaN or an infinity is passed on in the block that has it, and the line it reached is reset
/// after that block.
///
/// # Real time
///
/// Only [`new`](Self::new) and [`network`](Self::network) allocate.
///
/// # Background
///
/// The public-domain reverb by Jezar at Dreampoint, as Julius O. Smith, *Physical Audio Signal
/// Processing*, describes it ("Freeverb").
#[derive(Clone, Debug)]
pub struct Freeverb<F> {
    rate: SampleRate,
    combs: [Vec<CombFilter<F>>; 2],
    all_passes: [Vec<AllPassFilter<F>>; 2],
    /// The comb loop gain and the damping pole, stepped once a chunk.
    feedback: Ramp<F>,
    damp: Ramp<F>,
    /// The controls last taken.
    taken: FreeverbControls,
    /// Whether the reverb is frozen: the loop gain one, no damping and the input muted.
    frozen: bool,
    /// The gain of the input, one, or zero while frozen, stepped once a chunk.
    gate: Ramp<F>,
    chunks: Chunks,
    fed: Fed,
    /// The last [`tail`](Self::tail) worked out and what it was worked out from, so asking again
    /// costs a comparison.
    memo: Cell<Option<TailMemo>>,
}

/// A [`Freeverb::tail`] answer with the loop gain, the damping and the floor it was asked at.
/// The largest loop gain and damping a frame with open input has run since the lines were last
/// found silent: what they hold was fed round at up to these.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    loop_gain: f64,
    damping: f64,
}

#[derive(Clone, Copy, Debug)]
struct TailMemo {
    loop_gain: f64,
    damping: f64,
    floor: Db,
    tail: Tail,
}

impl<F: Float> Freeverb<F> {
    /// The constant gain (0.015) applied to the input, as in the original.
    pub const FIXED_GAIN: Gain = Gain::new(0.015);

    /// Creates a silent reverb at `rate`, on [`FreeverbControls::DEFAULT`].
    ///
    /// It allocates the delay lines, so call it while setting up and not in an audio callback. Each
    /// line is at least one frame and at most 65,536 (only a rate no device has reaches that).
    ///
    /// See [`Freeverb`](Self#examples) for an example.
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        let comb = |tuning: usize| {
            CombFilter::new(
                CombForm::Feedback,
                scale_tuning(rate, tuning),
                Bipolar::NEUTRAL,
            )
        };
        let all_pass = |tuning: usize| {
            AllPassFilter::new(
                AllPassForm::Freeverb,
                scale_tuning(rate, tuning),
                AllPassCoefficient::clamped(ALLPASS_GAIN),
            )
        };
        let side = |spread: usize| {
            (
                COMBS.iter().map(|&t| comb(t + spread)).collect(),
                ALL_PASSES.iter().map(|&t| all_pass(t + spread)).collect(),
            )
        };
        let (comb_left, all_pass_left) = side(0);
        let (comb_right, all_pass_right) = side(STEREO_SPREAD);
        let start = FreeverbControls::DEFAULT;
        let steps = Samples::new(ramp_chunks(rate));
        let mut reverb = Self {
            rate,
            combs: [comb_left, comb_right],
            all_passes: [all_pass_left, all_pass_right],
            feedback: Ramp::new(F::from_unit(start.feedback())).with_steps(steps),
            damp: Ramp::new(F::from_unit(start.damping())).with_steps(steps),
            taken: start,
            frozen: false,
            gate: Ramp::new(F::ONE).with_steps(steps),
            chunks: Chunks::new(),
            fed: Fed::default(),
            memo: Cell::new(None),
        };
        reverb.set_combs();
        reverb
    }

    /// Sets new settings, which the reverb glides to over 20 ms.
    ///
    /// A setting already at its target is left as it is, so sending the same values every block
    /// does not stretch the glide.
    ///
    /// # Examples
    ///
    /// The longer reverberation shows in the tail at once:
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{Freeverb, FreeverbControls};
    /// use tutti_units::{Mix, SampleRate};
    ///
    /// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// let before = reverb.tail(TAIL_FLOOR).samples().unwrap();
    /// reverb.retarget(&FreeverbControls { room: Mix::new(0.9).unwrap(), ..FreeverbControls::DEFAULT });
    /// assert!(reverb.tail(TAIL_FLOOR).samples().unwrap() > before);
    /// ```
    pub fn retarget(&mut self, controls: &FreeverbControls) {
        self.taken = *controls;
        self.aim();
    }

    // Freezes the reverb or thaws it, as the original's freeze mode does (Jezar's `revmodel.cpp`,
    // `update`: `if (mode >= freezemode) { roomsize1 = 1; damp1 = 0; gain = muted; }`, with `muted`
    // zero): every comb's loop gain is one and its damping zero, and the input is muted, so what the
    // combs hold goes round for ever. The controls [`retarget`](Self::retarget) takes while frozen
    // are kept and apply when it thaws. The loop gain, the damping and the input's gain move on
    // 20 ms ramps (the original steps them at once); [`jump_to_target`](Self::jump_to_target) rests
    // them now. A frozen reverb's [`tail`](Self::tail) is [`Tail::Unbounded`].
    //
    // The combs are [frozen](CombFilter::set_frozen) once the ramps reach the loop gain one; until
    // then the loop gain is the ramp's, at most [`Feedback::MAX_STABLE`]. The all-passes that follow
    // the combs are not unit-magnitude, so the output's energy is constant only as an average over
    // many comb periods.
    /// Freezes the reverb, so that what is in it rings for ever, or thaws it again.
    ///
    /// While frozen the input is muted, the echoes keep their level and the damping is off.
    /// Settings you send meanwhile are kept and apply when it thaws.
    ///
    /// The change glides over 20 ms, and [`jump_to_target`](Self::jump_to_target) makes it at once.
    /// The all-passes after the combs do not keep the level frame by frame, only on average.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::Freeverb;
    /// use tutti_units::{SampleRate, Tail};
    ///
    /// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// reverb.set_frozen(true);
    /// assert!(reverb.is_frozen());
    /// assert_eq!(reverb.tail(TAIL_FLOOR), Tail::Unbounded);
    ///
    /// reverb.set_frozen(false);
    /// assert!(!reverb.is_frozen());
    /// ```
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        self.aim();
    }

    /// Returns `true` if [`set_frozen`](Self::set_frozen) was last given `true`.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Aims the ramps at the controls last taken, or at the frozen loop and the muted input.
    fn aim(&mut self) {
        let (feedback, damp, gate) = if self.frozen {
            (1.0, 0.0, 0.0)
        } else {
            (self.taken.feedback().get(), self.taken.damping().get(), 1.0)
        };
        self.feedback.retarget(F::from_design(feedback));
        self.damp.retarget(F::from_design(damp));
        self.gate.retarget(F::from_design(gate));
    }

    /// Makes the settings and the freeze take effect at once, skipping the glide.
    ///
    /// Call it after the first [`retarget`](Self::retarget) so that the reverb starts on your
    /// settings.
    pub fn jump_to_target(&mut self) {
        self.feedback.jump_to_target();
        self.damp.jump_to_target();
        self.gate.jump_to_target();
        self.set_combs();
    }

    /// Silences the reverb, as silence long enough for it to die away would.
    ///
    /// The settings stay, and a glide under way ends at the values it was heading for. A frozen
    /// reverb stays frozen, and empty.
    pub fn reset(&mut self) {
        for comb in self.combs.iter_mut().flatten() {
            comb.reset();
        }
        for all_pass in self.all_passes.iter_mut().flatten() {
            all_pass.reset();
        }
        self.fed = Fed::default();
        self.jump_to_target();
    }

    // Moves the reverb on by `frames` frames without running them: the count of chunks and the ramps
    // of the loop gain, the damping and the input's gain are where `frames` frames of silent input
    // through [`process`](Self::process) would leave them, bit for bit, and the combs hold the
    // coefficients of the last chunk begun. The combs, the all-passes and their states are not
    // touched: a caller that skips a silent stretch has just [reset](Self::reset) them or has them
    // [at rest](Self::is_at_rest). Constant time; those are the only things that run free of the signal.
    /// Moves the settings on by `frames` frames of silence without processing any audio.
    ///
    /// Use it to skip silent input, when the reverb is [at rest](Self::is_at_rest) or has just been
    /// [reset](Self::reset): the result is then exactly that of processing the silence, in constant
    /// time. It may also be called after silence for [`tail`](Self::tail) frames: what is still
    /// in the lines is under the floor that was asked.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::Freeverb;
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// assert!(reverb.is_at_rest());
    /// reverb.advance(Samples::new(100_000));
    /// assert!(reverb.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let starts = self.chunks.advance(frames.get());
        if frames != Samples::ZERO {
            for comb in self.combs.iter_mut().flatten() {
                StatefulProcessor::advance(comb, frames);
            }
            for all_pass in self.all_passes.iter_mut().flatten() {
                StatefulProcessor::advance(all_pass, frames);
            }
            self.fed = Fed::default();
        }
        if starts == 0 {
            return;
        }
        let steps = Samples::new(starts);
        self.feedback.advance(steps);
        self.damp.advance(steps);
        self.gate.advance(steps);
        self.set_combs();
    }

    // Whether every state the next frame reads is exactly 0: every comb and all-pass
    // ([`CombFilter::is_at_rest`], [`AllPassFilter::is_at_rest`]). Silence in then gives exactly 0 out
    // for ever, and [`advance`](Self::advance) is the same as running the silence, bit for bit. The
    // chunk count and the ramps are not state, they move by `advance`. A line stores a word under
    // [`negligible()`](tutti_dsp_section::negligible) as 0, so under flush-to-zero (the renderer's)
    // a ring comes to rest, the damping one-poles falling to exactly 0 with it; a [frozen](Self::set_frozen)
    // reverb that holds sound never does. The work is a comparison a line, and nothing of a buffer
    // is read.
    /// Returns `true` if silent input would give exactly silent output from now on.
    ///
    /// With flush-to-zero on, a fading reverb gets there by itself. A [frozen](Self::set_frozen)
    /// reverb that holds sound never does. The check is cheap: it does not read the buffers.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_reverb::Freeverb;
    /// use tutti_units::SampleRate;
    ///
    /// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// let mut input = [0.0f32; 64];
    /// input[0] = 1.0;
    /// let mut output = [0.0f32; 2 * 64];
    /// let mut block = Block::new(
    ///     Planes::mono(&input),
    ///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    /// )
    /// .unwrap();
    /// reverb.process(&mut block).unwrap();
    /// assert!(!reverb.is_at_rest());
    ///
    /// reverb.reset();
    /// assert!(reverb.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.combs.iter().flatten().all(CombFilter::is_at_rest)
            && self
                .all_passes
                .iter()
                .flatten()
                .all(AllPassFilter::is_at_rest)
    }

    /// Sets every comb to the ramps' present loop gain and damping, and freezes them once the loop
    /// gain the ramps carry has reached one.
    fn set_combs(&mut self) {
        let gain = Bipolar::clamped(self.feedback.now().into());
        // Freeverb's pole is a decay: `s = old + d (s - old)`, so the designed `d` rounds once.
        let damping = OnePole::Decay(self.damp.now());
        let frozen = self.frozen && !self.feedback.is_moving();
        for comb in self.combs.iter_mut().flatten() {
            comb.retarget(gain);
            comb.retarget_damping(damping);
            comb.set_frozen(frozen);
        }
    }

    /// Returns zero: the reverb adds no processing delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    // Returns how long it rings after its input stops, until it is `floor` down:
    // [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual floor, and a floor twice as deep takes
    // twice the trips. The result may be longer than the true ring-out but never shorter. A frozen
    // reverb never stops: [`Tail::Unbounded`].
    //
    // It is [`tail_at`](Self::tail_at) of the room and the damping it was last given or those it is
    // leaving, whichever are larger. Until the lines are silent ([at rest](Self::is_at_rest) or
    // [reset](Self::reset)) they also carry what earlier frames fed them, so the largest room and
    // damping a frame with open input has run are counted where they are larger: a smaller room
    // shortens the figure once the reverb has fallen silent, and after a thaw, whose ramp starts at
    // a gain of one, the figure is at [`Feedback::MAX_STABLE`] until then. The bound is the combs' and then the all-passes', each to its share of the
    // floor over the absolute sums of the others (an input of one sign adds every echo). A comb is bounded
    // with its damping one-pole's response on a circle just outside the unit circle (the smear of the
    // damping is in it), an all-pass of gain `g` sums to at most `1 + 1 / (1 - g)` and its echoes past
    // the `n`th to at most `g^n / (1 - g)`. The figure is remembered until the
    // controls or the floor change.
    /// Returns how long the reverb keeps ringing after its input stops, until it is `floor` down.
    ///
    /// The result may be longer than the true ring-out, never shorter. A frozen reverb gives
    /// [`Tail::Unbounded`].
    ///
    /// While the settings glide, the longer of the two is used. Until the reverb is silent, echoes
    /// of earlier and longer settings are counted too. The answer is remembered until a setting
    /// changes.
    ///
    /// # Examples
    ///
    /// A larger room rings longer:
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{Freeverb, FreeverbControls};
    /// use tutti_units::{Mix, SampleRate};
    ///
    /// let small = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// let mut large = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// large.retarget(&FreeverbControls { room: Mix::new(0.95).unwrap(), damp: Mix::new(0.2).unwrap() });
    /// large.jump_to_target();
    /// assert!(large.tail(TAIL_FLOOR).samples().unwrap() > small.tail(TAIL_FLOOR).samples().unwrap());
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.frozen {
            return Tail::Unbounded;
        }
        let room = self.feedback.target().max(self.feedback.now());
        let damp = self.damp.target().max(self.damp.now());
        self.ring_with_fed(room.into(), damp.into(), floor)
    }

    /// Returns the [`tail`](Self::tail) the reverb would have after gliding to `controls`.
    ///
    /// It changes nothing. It does not fall as `room` or `damp` rises.
    ///
    /// # Examples
    ///
    /// Asking first, then setting:
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{Freeverb, FreeverbControls};
    /// use tutti_units::{Mix, SampleRate};
    ///
    /// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// let big = FreeverbControls { room: Mix::new(0.9).unwrap(), damp: Mix::new(0.2).unwrap() };
    /// let asked = reverb.tail_at(&big, TAIL_FLOOR);
    /// reverb.retarget(&big);
    /// reverb.jump_to_target();
    /// assert_eq!(reverb.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &FreeverbControls, floor: Db) -> Tail {
        if self.frozen {
            return Tail::Unbounded;
        }
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring_with_fed(
            through(controls.feedback().get()),
            through(controls.damping().get()),
            floor,
        )
    }

    /// The tail at a loop gain and a damping, or at those the lines were fed at where they are
    /// larger and the lines are not silent. A comb runs no gain past [`Feedback::MAX_STABLE`],
    /// though a thaw's ramp starts from one.
    fn ring_with_fed(&self, loop_gain: f64, damping: f64, floor: Db) -> Tail {
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        let loop_gain = loop_gain.max(fed.loop_gain);
        let most: f64 = F::from_design(Feedback::MAX_STABLE.get()).into();
        self.ring(loop_gain.min(most), damping.max(fed.damping), floor)
    }

    /// Returns the longest [`tail`](Self::tail) any settings can give.
    ///
    /// Use it to report a worst case before you know the settings.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::Freeverb;
    /// use tutti_units::SampleRate;
    ///
    /// let reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// let worst = reverb.tail_ceiling(TAIL_FLOOR).samples().unwrap();
    /// assert!(worst >= reverb.tail(TAIL_FLOOR).samples().unwrap());
    /// ```
    #[must_use]
    pub fn tail_ceiling(&self, floor: Db) -> Tail {
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring(through(0.28 + 0.7), through(0.4), floor)
    }

    /// The tail for a loop gain and a damping, the one [`network`](Self::network) gives: the combs'
    /// bound and the all-passes' in turn, each to the share of `floor` that the others leave it
    /// (see [`Network::tail`]). The input reaches the network through
    /// [`FIXED_GAIN`](Self::FIXED_GAIN), so what the network may still give is that much larger
    /// than the floor. The answer is kept with what it was worked out from.
    fn ring(&self, loop_gain: f64, damping: f64, floor: Db) -> Tail {
        if let Some(memo) = self.memo.get()
            && memo.loop_gain == loop_gain
            && memo.damping == damping
            && memo.floor == floor
        {
            return memo.tail;
        }
        let tail = self.figure(loop_gain, damping, floor);
        self.memo.set(Some(TailMemo {
            loop_gain,
            damping,
            floor,
            tail,
        }));
        tail
    }

    /// The combs' tail, with the chain's absolute sum over the floor, and the all-passes' tails,
    /// with the combs' absolute sum over theirs.
    fn figure(&self, loop_gain: f64, damping: f64, floor: Db) -> Tail {
        // The floor at the network's input, which hears the input scaled by the fixed gain.
        let gain = Self::FIXED_GAIN.get();
        let floor = Db::new(floor.get() - 20.0 * <f64 as Real>::log10(gain));
        let absorption = Absorption::new(
            PerTripDecay::clamped(loop_gain),
            Pole::new(damping).unwrap_or(Pole::ZERO),
        );
        let mut trips = [Trip {
            reach: 0.0,
            tap: 0.0,
            read: [1.0; 2],
            input: 1.0,
            output: 1.0,
            channel: 0,
            absorption,
        }; COMBS.len()];
        for (trip, comb) in trips.iter_mut().zip(&self.combs[1]) {
            trip.reach = comb.delay().get() as f64;
            trip.tap = trip.reach;
        }
        let chain = || {
            self.all_passes[1]
                .iter()
                .map(|a| (a.delay().get(), ALLPASS_GAIN))
        };
        let chain_sum: f64 = chain().map(|(_, g)| all_pass_sum(g)).product();
        let Some(bank_sum) = loop_sum(false, 1.0, &trips) else {
            return Tail::Unknown;
        };
        let Some(combs) = loop_tail(false, 1.0, &trips, share_of(floor, 2.0 * chain_sum)) else {
            return Tail::Unknown;
        };
        Tail::Finite(Samples::new(combs)).then(all_pass_chain_tail(
            chain(),
            share_of(floor, 2.0 * bank_sum),
        ))
    }

    /// Returns the reverb as a [`Network`], at the settings it was last given.
    ///
    /// Use it to ask how fast it decays. A frozen loop cannot be written there, so it gives the
    /// unfrozen one. It allocates, so it is not for an audio callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::Freeverb;
    /// use tutti_units::SampleRate;
    ///
    /// let reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// // The reverberation time, at low and at high frequencies: the highs die sooner.
    /// let [low, high] = reverb.network().rt60().map(Option::unwrap);
    /// assert!(high.get() < low.get());
    /// ```
    #[must_use]
    pub fn network(&self) -> Network {
        let gain = PerTripDecay::clamped(self.taken.feedback().get());
        // The damping pole is `damp * 0.4`, in `0..=0.4`.
        let pole = Pole::new(self.taken.damping().get()).unwrap_or(Pole::ZERO);
        let absorption = Absorption::new(gain, pole);
        let lines = self.combs[1]
            .iter()
            .map(|c| Line::new(c.delay(), absorption))
            .collect();
        let chain = self.all_passes[1]
            .iter()
            .map(|a| AllPass {
                delay: a.delay(),
                gain: AllPassCoefficient::clamped(ALLPASS_GAIN),
            })
            .collect();
        Network {
            sample_rate: self.rate,
            stages: alloc::vec![
                Stage::Fdn(Fdn::new(lines, Matrix::Identity)),
                Stage::AllPass(chain),
            ],
        }
    }

    /// Processes a block: reads the input and writes two channels of echoes.
    ///
    /// The input's channels are averaged, scaled by [`FIXED_GAIN`](Self::FIXED_GAIN), and fed to
    /// both sides.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the block's output is not two channels wide. Nothing is
    /// processed then.
    ///
    /// See [`Freeverb`](Self#examples) for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(ChannelCount::STEREO)?;
        let scale: F =
            F::from_design(Self::FIXED_GAIN.get() / block.input().channels().count().max(1) as f64);
        // Silent lines carry nothing of what fed them.
        if self.is_at_rest() {
            self.fed = Fed::default();
        }
        let mut chunks = self.chunks;
        chunks.each(block, |starts, _, run| {
            if starts {
                self.feedback.advance(Samples::new(1));
                self.damp.advance(Samples::new(1));
                self.gate.advance(Samples::new(1));
                self.set_combs();
            }
            let frames = run.frames().get();
            // A muted input adds nothing to what the combs carry.
            if self.gate.now() > F::ZERO {
                self.fed = Fed {
                    loop_gain: self.fed.loop_gain.max(self.feedback.now().into()),
                    damping: self.fed.damping.max(self.damp.now().into()),
                };
            }
            let (input, mut output) = run.split();
            let mut x = [F::ZERO; CHUNK];
            mix_down(&input, scale * self.gate.now(), &mut x[..frames]);
            for side in 0..2 {
                let mut wet = [F::ZERO; CHUNK];
                let (groups, rest) = self.combs[side].as_chunks_mut::<8>();
                for combs in groups {
                    for (w, &x) in wet.iter_mut().zip(&x[..frames]) {
                        for comb in combs.iter_mut() {
                            *w += comb.tick(x);
                        }
                    }
                }
                for comb in rest {
                    for (w, &x) in wet.iter_mut().zip(&x[..frames]) {
                        *w += comb.tick(x);
                    }
                }
                for all_pass in &mut self.all_passes[side] {
                    for w in &mut wet[..frames] {
                        *w = all_pass.tick(*w);
                    }
                }
                output.plane_mut(side).copy_from_slice(&wet[..frames]);
            }
        });
        self.chunks = chunks;
        // A line that a NaN or an infinity reached is reset once, after the whole block: the block that
        // wrote it is passed on, and the render does not depend on where the stream is cut.
        for comb in self.combs.iter_mut().flatten() {
            if !comb.is_finite() {
                comb.reset();
            }
        }
        for all_pass in self.all_passes.iter_mut().flatten() {
            if !all_pass.is_finite() {
                all_pass.reset();
            }
        }
        Ok(())
    }
}

/// Each method is the one of the same name on [`Freeverb`].
/// [`is_ramping`](StatefulProcessor::is_ramping) is `true` while the feedback, the damping or the
/// input's level glides. As on [`Freeverb::is_at_rest`], rest says nothing of a glide.
impl<F: Float> StatefulProcessor for Freeverb<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.feedback.is_moving() || self.damp.is_moving() || self.gate.is_moving()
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
