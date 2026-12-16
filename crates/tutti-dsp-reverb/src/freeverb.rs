//! [`Freeverb`]: Jezar's Schroeder-Moorer reverberator, as in Julius O. Smith, *Physical Audio
//! Signal Processing*, "Freeverb".

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{AllPassForm, CombForm, DelayFilter, echo_train};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_section::OnePole;
use tutti_units::{
    AllPassCoefficient, Bipolar, Latency, Mix, PerTripDecay, SampleRate, Samples, Tail,
};

use crate::chunk::{CHUNK, mix_down, ramp_chunks};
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
    let frames = (libm::round(rate.get() / 44_100.0 * tuning as f64) as usize).min(MAX_LINE);
    NonZeroUsize::new(frames).unwrap_or(NonZeroUsize::MIN)
}

/// Freeverb's two controls, as positions on `0..1`: Jezar's own scalings of them are the comb's
/// loop gain, `room * 0.28 + 0.7`, and the damping pole, `damp * 0.4`. A [`Mix`] is finite and in
/// `0..=1`, so every control gives a stable loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeverbControls {
    /// The room size: the comb loop gain is `room * 0.28 + 0.7`, from 0.7 to 0.98.
    pub room: Mix,
    /// The damping: the pole of the one-pole in each comb's loop, `damp * 0.4`.
    pub damp: Mix,
}

impl FreeverbControls {
    /// The General MIDI reverb: room 0.5, damping 0.5.
    pub const GENERAL_MIDI: Self = Self {
        room: Mix::new(0.5).unwrap(),
        damp: Mix::new(0.5).unwrap(),
    };

    /// The comb loop gain these controls make, `room * 0.28 + 0.7`, in `0.7..=0.98`.
    #[must_use]
    pub fn feedback(&self) -> f64 {
        self.room.get() * 0.28 + 0.7
    }

    /// The pole of the comb's damping, `damp * 0.4`, in `0..=0.4`.
    #[must_use]
    pub fn damping(&self) -> f64 {
        self.damp.get() * 0.4
    }
}

impl Default for FreeverbControls {
    fn default() -> Self {
        Self::GENERAL_MIDI
    }
}

/// Freeverb: a mono input (the mean of the input's channels) through eight parallel damped feedback
/// combs and four all-passes in series on each of two channels, whose lines the right channel
/// lengthens by 23 frames (at 44.1 kHz) so that the two are decorrelated.
///
/// A comb of `L` frames, gain `g` and damping pole `d` is the loop `v[n] = x[n] + g s[n]` with
/// `s[n] = (1 - d) y[n] + d s[n - 1]` of its output `y[n] = v[n - L]` (PASP, "Freeverb"): an impulse
/// comes back at `L`, and echo `k` at `kL` has been through `k - 1` passes of the one-pole, each
/// scaled by `g`. An all-pass of `D` frames and coefficient 0.5 is Freeverb's own,
/// `H(z) = ((1 + g) z^-D - 1) / (1 - g z^-D)`, which is not of unit magnitude. The input is scaled by
/// [`FIXED_GAIN`](Self::FIXED_GAIN), so a caller feeds it at the level it wants wet. Lengths are
/// Freeverb's, tuned at 44.1 kHz and scaled to the rate as given.
///
/// The comb gain and the damping are the controls: each moves on a ramp the reverb owns, 20 ms in
/// chunks of 32 frames ([`retarget`](Self::retarget)), so the output does not click when they move
/// and does not depend on how the stream is cut into blocks. A NaN or an infinity that reaches a
/// line resets it after the chunk that wrote it ([`DelayFilter::process`]).
///
/// Freeverb is the [`Network`] of one feedback stage of eight lines through the identity (the
/// combs are independent, [`Matrix::Diagonal`]) and four all-passes ([`network`](Self::network)): the
/// reverb's decay and tail are what that value says, and a test renders the reverb and compares the
/// two.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{Freeverb, FreeverbControls};
/// use tutti_units::SampleRate;
///
/// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
/// reverb.retarget(&FreeverbControls::GENERAL_MIDI);
/// reverb.jump_to_target();
/// let mut input = [0.0f32; 1_200];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 1_200];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// reverb.process(&mut block).unwrap();
/// // Nothing sounds before the shortest comb has gone round, 1116 frames; then the impulse, scaled.
/// assert!(output[..1116].iter().all(|&y| y == 0.0));
/// assert!((output[1116] - 0.015).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct Freeverb<F> {
    rate: SampleRate,
    combs: [Vec<DelayFilter<F>>; 2],
    all_passes: [Vec<DelayFilter<F>>; 2],
    /// The comb loop gain and the damping pole, stepped once a chunk.
    feedback: Ramp<F>,
    damp: Ramp<F>,
    /// Frames of the current chunk already run: 0 at a chunk's start.
    into: usize,
}

impl<F: Float + Lerp> Freeverb<F> {
    /// The gain the input is scaled by.
    pub const FIXED_GAIN: f64 = 0.015;

    /// A silent Freeverb at `rate`, on the General MIDI controls and at rest on them. Allocates the
    /// lines: each is at least one frame and at most 65,536 (a rate no device has saturates).
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        let comb = |tuning: usize| {
            DelayFilter::comb(
                CombForm::Feedback,
                scale_tuning(rate, tuning),
                Bipolar::NEUTRAL,
            )
        };
        let all_pass = |tuning: usize| {
            DelayFilter::allpass(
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
        let start = FreeverbControls::GENERAL_MIDI;
        let steps = Samples::new(ramp_chunks(rate));
        let mut reverb = Self {
            rate,
            combs: [comb_left, comb_right],
            all_passes: [all_pass_left, all_pass_right],
            feedback: Ramp::new(F::from_design(start.feedback())).steps(steps),
            damp: Ramp::new(F::from_design(start.damping())).steps(steps),
            into: 0,
        };
        reverb.set_combs();
        reverb
    }

    /// Aims the comb loop gain and the damping at those of `controls`: each moves in a line from
    /// where it is over 20 ms. A control already aimed there is left as it is, so a value sent every
    /// block does not stretch the ramp. No allocation.
    pub fn retarget(&mut self, controls: &FreeverbControls) {
        let (feedback, damp) = (
            F::from_design(controls.feedback()),
            F::from_design(controls.damping()),
        );
        if feedback != self.feedback.target() {
            self.feedback.retarget(feedback);
        }
        if damp != self.damp.target() {
            self.damp.retarget(damp);
        }
    }

    /// Rests both controls on their targets now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.feedback.jump_to_target();
        self.damp.jump_to_target();
        self.set_combs();
    }

    /// Silences the lines, and counts the chunks from here. The controls keep their targets. No
    /// allocation.
    pub fn reset(&mut self) {
        for filter in self.combs.iter_mut().chain(&mut self.all_passes).flatten() {
            filter.reset();
        }
        self.into = 0;
    }

    /// Sets every comb to the ramps' present loop gain and damping.
    fn set_combs(&mut self) {
        let gain = Bipolar::clamped(self.feedback.now().into());
        // Freeverb's pole is a decay: `s = old + d (s - old)`, so the designed `d` rounds once.
        let damping = OnePole::Decay(self.damp.now());
        for comb in self.combs.iter_mut().flatten() {
            comb.retarget(gain);
            comb.retarget_damping(damping);
        }
    }

    /// The processing latency: none, the reverb is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long it rings after its input stops, until it is [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR)
    /// down, for the room and the damping it is aimed at and those it is leaving, whichever are larger:
    /// the longest comb's echo train and the all-passes' echo trains in turn. Each comb trip is the
    /// line, the two frames a read spreads an echo over and the damping's group delay at DC,
    /// rounded up.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let room = self.feedback.target().max(self.feedback.now());
        let damp = self.damp.target().max(self.damp.now());
        self.ring(room.into(), damp.into())
    }

    /// How long it would ring at `controls`, as [`tail`](Self::tail) after they were
    /// [aimed](Self::retarget) at and the ramps had settled: the reverb is not touched. It is
    /// the figure a node asks for the longest value of a control it drives, and it does not fall
    /// as the room or the damping rises. [`tail`](Self::tail) while the ramps move is the longer of
    /// `tail_at` of the controls they leave and of those they go to.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{Freeverb, FreeverbControls};
    /// use tutti_units::{Mix, SampleRate};
    ///
    /// let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_44100);
    /// let big = FreeverbControls { room: Mix::new(0.9).unwrap(), damp: Mix::new(0.2).unwrap() };
    /// let asked = reverb.tail_at(&big);
    /// reverb.retarget(&big);
    /// reverb.jump_to_target();
    /// assert_eq!(reverb.tail(), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &FreeverbControls) -> Tail {
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring(through(controls.feedback()), through(controls.damping()))
    }

    /// The longest [`tail`](Self::tail) any controls make: the room at its largest. A node declares
    /// this as the ceiling and narrows it per block.
    #[must_use]
    pub fn tail_ceiling(&self) -> Tail {
        self.ring(0.28 + 0.7, 0.4)
    }

    fn ring(&self, loop_gain: f64, damping: f64) -> Tail {
        let group_delay = libm::ceil(damping / (1.0 - damping)) as usize;
        let longest = self.combs[1]
            .iter()
            .map(|c| c.delay().get() + group_delay)
            .max()
            .unwrap_or(1);
        let chain = self.all_passes[1]
            .iter()
            .map(|a| echo_train(a.delay().get(), ALLPASS_GAIN));
        Tail::Finite(chain.fold(echo_train(longest, loop_gain), |sum, t| sum + t))
    }

    /// The reverb as a [`Network`], at the controls it is aimed at: the longer, right channel's
    /// eight combs through the identity (each with its gain and damping pole as an [`Absorption`])
    /// and its four all-passes. Allocates: it is a control-side answer.
    #[must_use]
    pub fn network(&self) -> Network {
        let gain = PerTripDecay::clamped(self.feedback.target().into());
        let pole: f64 = self.damp.target().into();
        let absorption = Absorption::new(gain, pole).unwrap_or(Absorption::LOSSLESS);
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
            rate: self.rate,
            stages: alloc::vec![
                Stage::Fdn(Fdn::new(lines, Matrix::Diagonal)),
                Stage::AllPass(chain),
            ],
        }
    }

    /// Runs the mean of the block's input channels, scaled by [`FIXED_GAIN`](Self::FIXED_GAIN),
    /// through the combs and all-passes of the left channel into output channel 0 and of the right
    /// into channel 1. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when the block's output is not two channels wide. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(ChannelCount::STEREO)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let scale = F::from_design(Self::FIXED_GAIN / input.channels().count().max(1) as f64);
        let mut x = [F::ZERO; CHUNK];
        let mut at = 0;
        while at < frames {
            if self.into == 0 {
                self.feedback.advance(Samples::new(1));
                self.damp.advance(Samples::new(1));
                self.set_combs();
            }
            let run = (CHUNK - self.into).min(frames - at);
            mix_down(&input, at, scale, &mut x[..run]);
            for side in 0..2 {
                let mut wet = [F::ZERO; CHUNK];
                for comb in &mut self.combs[side] {
                    let mut y = x;
                    comb.process(&mut y[..run]);
                    for (w, &y) in wet.iter_mut().zip(&y[..run]) {
                        *w += y;
                    }
                }
                for all_pass in &mut self.all_passes[side] {
                    all_pass.process(&mut wet[..run]);
                }
                output.plane_mut(side)[at..at + run].copy_from_slice(&wet[..run]);
            }
            self.into = (self.into + run) % CHUNK;
            at += run;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
