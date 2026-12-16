//! [`Compressor`], the feed-forward compressor of any width.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_section::OnePoleState;
use tutti_units::{Ballistics, CompressionRatio, Db, Latency, SampleRate, Samples, Seconds, Tail};

use crate::Follower;
use crate::common::{db_gain, driven, for_chunks, level_db, scale_by_gains};
use crate::curve::{CompressorCurve, gain_reduction};
use crate::error::{ControlsError, within};
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// The most makeup, in dB either way, a compressor applies: 10^(400/20) is 1e20, so the gain of a
/// makeup and a reduction stays finite whatever either is.
const MAX_MAKEUP: f64 = 400.0;

/// The controls of a [`Compressor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorControls {
    /// The level above which reduction begins.
    pub threshold: Db,
    /// dB in per dB out above the threshold, at least 1; infinite makes a limiter.
    pub ratio: CompressionRatio,
    /// The width of the soft knee, centred on the threshold: 0 to 400 dB, 0 is a hard knee.
    pub knee: Db,
    /// The attack and release time constants of the gain reduction: the attack while the reduction
    /// deepens, the release while it eases.
    pub times: Ballistics,
    /// Gain added after the reduction, within 400 dB either way. It ramps to a new value.
    pub makeup: Db,
    /// The filter the detector reads the key through.
    pub key_filter: KeyFilter,
}

impl Default for CompressorControls {
    /// A compressor that does nothing: threshold at 0 dB, ratio 1, a hard knee, instant times, no
    /// makeup and no key filter.
    fn default() -> Self {
        Self {
            threshold: Db::UNITY,
            ratio: CompressionRatio::UNITY,
            knee: Db::UNITY,
            times: Ballistics::new(Seconds::ZERO, Seconds::ZERO)
                .expect("zero times are finite and not negative"),
            makeup: Db::UNITY,
            key_filter: KeyFilter::Off,
        }
    }
}

/// The per-frame control signal a compressor reads beside its audio, `None` where nothing drives
/// it. A signal is as long as the frames a call renders; a frame past its end, or one that is not
/// finite, is not driven and reads the set control.
#[derive(Clone, Copy, Debug)]
pub struct CompressorSignals<'a, F: Float> {
    /// A threshold in dB for each frame of the block. A frame that is missing or not finite uses
    /// [`CompressorControls::threshold`].
    pub threshold: Option<&'a [F]>,
}

impl<F: Float> Default for CompressorSignals<'_, F> {
    fn default() -> Self {
        Self { threshold: None }
    }
}

/// The controls of a compressor, checked and in the compressor's float.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Design<F> {
    threshold: F,
    knee: F,
    ratio: F,
    follower: Follower<F>,
    makeup: F,
}

/// A feed-forward compressor of any width: it turns the gain down when the level of its key is over
/// a threshold, measuring the level before the gain is applied, not after.
///
/// One gain comes from the loudest key channel and is applied to every channel, with a follower that
/// smooths it and a makeup that ramps.
///
/// The level of the key (the loudest channel at each frame, after the key filter) becomes decibels,
/// the static curve ([`CompressorCurve`]) turns the level over the threshold into a gain reduction,
/// a [`Follower`] smooths the reduction, in dB, with the attack while it deepens and the release
/// while it lets go, and the gain `makeup - reduction` multiplies **every** channel, so the stereo
/// image does not move when one side is louder.
///
/// The key is the side-chain, or the input itself for a compressor on its own signal: pass
/// `block.input()`. A key with no channels is not connected and reads as silence, which compresses
/// nothing. The threshold may be driven per frame ([`CompressorSignals`]); every other control is
/// block-rate, and the follower smooths what they move. The makeup multiplies the output directly,
/// so a step in it would click: it ramps over the `steps` the compressor was built with
/// ([`GAIN_RAMP`](crate::GAIN_RAMP) is the default length).
///
/// A compressor has no latency (the detector is on the signal and the key, never ahead of them) and
/// no tail (the gain only scales, so a silent signal is a silent output whatever the follower is
/// doing). A key sample that is not finite reads as quiet, so one bad sample cannot hold the
/// reduction, and one in the signal reaches the output only as itself, scaled. Nothing allocates
/// after construction. A release of any length keeps its time constant at every float, `f32`
/// included.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{Compressor, CompressorControls, CompressorSignals, GAIN_RAMP};
/// use tutti_units::{CompressionRatio, Db, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut compressor = Compressor::<f32>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate));
/// compressor
///     .retarget(&CompressorControls {
///         threshold: Db::new(-20.0),
///         ratio: CompressionRatio::new(4.0),
///         ..CompressorControls::default()
///     })
///     .unwrap();
///
/// let input = [1.0f32; 64]; // 0 dB, 20 dB over the threshold
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // The compressor listens to its own input.
/// compressor.process(CompressorSignals::default(), block.input(), &mut block).unwrap();
/// // An instant attack reduces by (1 - 1/4) * 20 = 15 dB at once.
/// let want = 10f32.powf(-15.0 / 20.0);
/// assert!((output[0] - want).abs() < 1e-5);
/// ```
#[derive(Clone, Debug)]
pub struct Compressor<F: Float> {
    width: ChannelCount,
    rate: SampleRate,
    design: Design<F>,
    /// The makeup in dB, ramping over `steps`.
    makeup: Ramp<F>,
    /// The smoothed reduction, in dB and positive.
    reduction: OnePoleState<F>,
    /// The deepest reduction since the last [`take_deepest`](Self::take_deepest).
    deepest: F,
    key: KeyPath<F>,
}

impl<F: Float + Lerp> Compressor<F> {
    /// A compressor of `width` channels at `rate` that does nothing until [`retarget`](Self::retarget),
    /// whose makeup ramps over `steps` frames and whose key filter covers `width` key channels
    /// (key channels past `width` are not read through it). Allocates. Do not call it from the
    /// audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, steps: Samples) -> Self {
        let mut compressor = Self {
            width,
            rate,
            design: Design {
                threshold: F::ZERO,
                knee: F::ZERO,
                ratio: F::ONE,
                follower: Follower::HOLD,
                makeup: F::ZERO,
            },
            makeup: Ramp::new(F::ZERO).steps(steps),
            reduction: OnePoleState::ZERO,
            deepest: F::ZERO,
            key: KeyPath::new(width, rate),
        };
        // The defaults are valid: nothing here can be refused.
        let default = compressor.retarget(&CompressorControls::default());
        debug_assert!(default.is_ok());
        compressor
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Back to silence: no reduction, nothing metered, and the makeup at rest on its target. No
    /// allocation.
    pub fn reset(&mut self) {
        self.reduction = OnePoleState::ZERO;
        self.deepest = F::ZERO;
        self.makeup.jump_to_target();
        self.key.reset();
    }

    /// Sets the makeup to its target at once, without a ramp, so the first block uses the new value
    /// and not a ramp from the default.
    pub fn jump_to_target(&mut self) {
        self.makeup.jump_to_target();
    }

    /// Aims at `controls`. The threshold, ratio, knee and times take effect at once (the follower
    /// smooths the result); the makeup changes over the ramp length. No allocation.
    ///
    /// # Errors
    ///
    /// The refusals of [`CompressorCurve::new`] for the threshold, ratio and knee,
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for a makeup that is not
    /// within 400 dB either way, and [`ControlsError::Design`] for a key filter the rate cannot
    /// design. Nothing changes when a control is refused.
    pub fn retarget(&mut self, controls: &CompressorControls) -> Result<(), ControlsError> {
        let makeup = self.check(controls)?;
        self.key.retarget(controls.key_filter)?;
        self.design = Design {
            threshold: F::from_unit(controls.threshold),
            knee: F::from_unit(controls.knee),
            ratio: F::from_unit(controls.ratio),
            follower: Follower::new(controls.times, self.rate),
            makeup: F::from_design(makeup),
        };
        self.makeup.retarget(self.design.makeup);
        Ok(())
    }

    /// Checks `controls` as [`retarget`](Self::retarget) does, changing nothing: the makeup in dB when
    /// they can run.
    pub(crate) fn check(&self, controls: &CompressorControls) -> Result<f64, ControlsError> {
        CompressorCurve::new(controls.threshold, controls.ratio, controls.knee)?;
        let makeup = within(
            "makeup",
            controls.makeup.get(),
            -MAX_MAKEUP,
            MAX_MAKEUP,
            "within 400 dB either way",
        )?;
        self.key.check(controls.key_filter)?;
        Ok(makeup)
    }

    /// The deepest smoothed reduction any frame reached since the last call (or since
    /// [`reset`](Self::reset)), in dB and positive; 0 dB is none. Reading it clears it, so call it
    /// once per display refresh to drive a gain-reduction meter. No allocation.
    pub fn take_deepest(&mut self) -> Db {
        Db::new(core::mem::replace(&mut self.deepest, F::ZERO).into())
    }

    /// No latency: the detector is never ahead of the signal.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// No tail: the gain only scales its input.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::None
    }

    /// Runs the block's input into its output, scaled by one gain from the loudest channel of
    /// `key`, through the key filter while it is on (the signal it gains is never filtered).
    /// Channel `c` of the input feeds channel `c` of the output. The makeup moves along its ramp,
    /// one step a frame.
    ///
    /// `signals` can drive the threshold per frame. `key` is the signal the level is measured on:
    /// pass `block.input()` to measure the input itself, or an empty [`Planes::default()`] for none
    /// (which compresses nothing). No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the compressor's width or the key has
    /// channels at another frame count than the block. Nothing is processed then.
    pub fn process(
        &mut self,
        signals: CompressorSignals<'_, F>,
        key: Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        expect_key(block, &key)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let d = self.design;
        let makeup = self.makeup.block(frames);
        for_chunks(frames.get(), |chunk, gains| {
            self.key.levels(&key, chunk.clone(), gains);
            for (k, g) in gains.iter_mut().enumerate() {
                let i = chunk.start + k;
                let threshold = driven(signals.threshold, i).unwrap_or(d.threshold);
                let target = gain_reduction(level_db(*g), threshold, d.ratio, d.knee);
                let reduced = d.follower.step(&mut self.reduction, target);
                self.deepest = self.deepest.max(reduced);
                *g = db_gain(makeup.at(i) - reduced);
            }
            scale_by_gains(&input, &mut output, chunk, gains);
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests;
