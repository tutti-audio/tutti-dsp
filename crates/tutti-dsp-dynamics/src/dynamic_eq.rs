//! [`DynamicEq`], one band of equalization whose gain follows the level of its own band.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes};
use tutti_dsp_interpolation::Lerp;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{Filter, OnePole, OnePoleState, Section, Svf, SvfCoefficients};
use tutti_units::{
    Ballistics, CompressionRatio, Db, Hz, Latency, Q, SampleRate, Samples, Seconds, Tail,
};

use crate::Follower;
use crate::common::{CHUNK, level_db};
use crate::curve::{CompressorCurve, gain_reduction, upward_gain_lift};
use crate::error::{ControlsError, within};
use crate::key::expect_key;
use crate::key_filter::{KeyFilter, KeyPath};

/// How many periods of the band's centre the detector's mean square is smoothed over.
const DETECTOR_PERIODS: f64 = 8.0;

/// The longest time constant of the detector's mean square: 25 ms, for a band whose centre is low.
const DETECTOR_MAX: Seconds = Seconds::new(0.025);

/// The largest key amplitude the detector squares: 1e15, whose square is finite in `f32`.
const MAX_KEY: f64 = 1.0e15;

/// The most gain a band moves, in dB: its bell is designed to this far either way.
const MAX_RANGE: f64 = 100.0;

/// The way a [`DynamicEq`] moves its band.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DynamicMode {
    /// The band is turned down while its level is over the threshold, as a compressor does (a
    /// de-esser, a resonance tamer).
    #[default]
    Downward,
    /// The band is lifted while its level is under the threshold, as an upward compressor does.
    Upward,
}

/// The controls of a [`DynamicEq`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicEqControls {
    /// The centre of the band, above 0 Hz and below Nyquist.
    pub centre: Hz,
    /// The quality of the band: of the bell and of the band-pass the detector hears the signal
    /// through.
    pub q: Q,
    /// Whether the band is turned down or lifted.
    pub mode: DynamicMode,
    /// The band's level over (downward) or under (upward) which it moves.
    pub threshold: Db,
    /// The soft knee's width, 0 to 400 dB.
    pub knee: Db,
    /// The ratio of the compressor's curve, at least 1.
    pub ratio: CompressionRatio,
    /// How fast the band's gain moves toward more movement (attack) and less (release).
    pub times: Ballistics,
    /// The most the band moves, from 0 to 100 dB.
    pub range: Db,
}

impl Default for DynamicEqControls {
    /// A band that does nothing: 1 kHz, Butterworth Q, ratio 1, a range of 12 dB.
    fn default() -> Self {
        Self {
            centre: Hz::new(1_000.0),
            q: Q::BUTTERWORTH,
            mode: DynamicMode::Downward,
            threshold: Db::UNITY,
            knee: Db::UNITY,
            ratio: CompressionRatio::UNITY,
            times: Ballistics::new(Seconds::ZERO, Seconds::ZERO)
                .expect("zero times are finite and not negative"),
            range: Db::new(12.0),
        }
    }
}

/// The controls of a band, checked and in the band's float.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Design<F> {
    mode: DynamicMode,
    centre: Hz,
    q: Q,
    threshold: F,
    knee: F,
    ratio: F,
    range: F,
    follower: Follower<F>,
    mean: OnePole<F>,
}

/// One band of dynamic equalization: a peaking filter (a bell) at a centre whose gain moves with the
/// level of the signal in its own band.
///
/// The detector hears the signal through a band-pass at the bell's centre and `Q`, takes its mean
/// square over eight periods of the centre (at most 25 ms), and turns the root of twice that, the
/// amplitude of a sine of the same power, into decibels. The curve of a compressor
/// ([`CompressorCurve`], or its mirror for [`Upward`](DynamicMode::Upward)) turns the level into a
/// movement, limited to the range, and a [`Follower`] smooths it with the attack and the release. The
/// bell's gain is minus the movement (downward) or plus it (upward).
///
/// The bell is a state-variable section ([`Svf::peaking`]): a coefficient set that moves is safe
/// there where a direct form can diverge. Its gain is designed every `interval` frames and the
/// coefficients ramp between the designs over the interval, so the cut of the stream into blocks
/// does not change a bit. The detector listens to the input, so there is no feedback to wait for. With
/// the gain at 0 dB the bell is the identity, bit for bit.
///
/// The key is the signal itself (pass `block.input()`) or a side-chain. There is no latency; the tail
/// is the longer of the bell's at the largest boost and cut. A NaN or an infinity in the key reads as
/// quiet or as the largest level; one in the signal resets the bell's channel after the block.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{DynamicEq, DynamicEqControls};
/// use tutti_units::{CompressionRatio, Db, SampleRate, Samples};
///
/// let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, Samples::new(16)).unwrap();
/// eq.retarget(&DynamicEqControls {
///     threshold: Db::new(-20.0),
///     ratio: CompressionRatio::new(4.0),
///     ..DynamicEqControls::default()
/// })
/// .unwrap();
///
/// let input = [0.0f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// eq.process(block.input(), &mut block).unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct DynamicEq<F: Float + Lerp> {
    rate: SampleRate,
    interval: usize,
    design: Design<F>,
    key: KeyPath<F>,
    mean_square: OnePoleState<F>,
    /// The movement in dB, positive.
    moved: OnePoleState<F>,
    bell: Filter<SvfCoefficients<F>>,
    /// The bell's gain the filter is aimed at, in dB, or `None` before the first design.
    designed: Option<F>,
    /// The frames since the last design.
    phase: usize,
}

impl<F: Float + Lerp> DynamicEq<F> {
    /// A band of `width` channels at `rate` that does nothing until [`retarget`](Self::retarget),
    /// whose bell is designed every `interval` frames (16 is a good figure) and ramped between.
    /// Allocates: build it on the control side.
    ///
    /// # Errors
    ///
    /// [`ControlsError::OutOfRange`] for an interval of 0 or one over 64 frames and
    /// [`ControlsError::Design`] for a rate under 2 kHz, where the default centre has no bell.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        interval: Samples,
    ) -> Result<Self, ControlsError> {
        within(
            "interval",
            interval.get() as f64,
            1.0,
            CHUNK as f64,
            "from 1 to 64 frames",
        )?;
        let controls = DynamicEqControls::default();
        let identity = SvfCoefficients::<F>::from(Svf::<F>::peaking(
            controls.centre,
            controls.q,
            Db::UNITY,
            rate,
        )?);
        let mut eq = Self {
            rate,
            interval: interval.get(),
            design: Design {
                mode: controls.mode,
                centre: controls.centre,
                q: controls.q,
                threshold: F::ZERO,
                knee: F::ZERO,
                ratio: F::ONE,
                range: F::ZERO,
                follower: Follower::HOLD,
                mean: OnePole::HOLD,
            },
            key: KeyPath::new(width, rate),
            mean_square: OnePoleState::ZERO,
            moved: OnePoleState::ZERO,
            bell: Filter::new(width, identity, interval),
            designed: None,
            phase: 0,
        };
        eq.retarget(&controls)?;
        eq.jump_to_target();
        Ok(eq)
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.bell.width()
    }

    /// The gain of the bell now, in dB: minus the movement for [`Downward`](DynamicMode::Downward),
    /// plus it for [`Upward`](DynamicMode::Upward). A measurement, for a display.
    #[must_use]
    pub fn gain(&self) -> Db {
        Db::new(self.signed().into())
    }

    fn signed(&self) -> F {
        match self.design.mode {
            DynamicMode::Downward => -self.moved.get(),
            DynamicMode::Upward => self.moved.get(),
        }
    }

    /// Back to silence: the detector and the bell's state empty, no movement, the bell at its
    /// centre's identity. No allocation.
    pub fn reset(&mut self) {
        self.mean_square = OnePoleState::ZERO;
        self.moved = OnePoleState::ZERO;
        self.phase = 0;
        self.bell.reset();
        self.key.reset();
        self.jump_to_target();
    }

    /// Rests the bell on the design of the current movement now.
    pub fn jump_to_target(&mut self) {
        self.design_bell();
        self.bell.jump_to_target();
    }

    /// Aims at `controls`. No allocation.
    ///
    /// # Errors
    ///
    /// [`ControlsError::Design`] for a centre that is not above 0 Hz and below Nyquist,
    /// [`ControlsError::NotFinite`] for a threshold, knee or range that is not finite or a ratio that
    /// is NaN, and [`ControlsError::OutOfRange`] for a ratio under 1, a knee outside 0 to 400 dB or a
    /// range outside 0 to 100 dB. Nothing changes then.
    pub fn retarget(&mut self, controls: &DynamicEqControls) -> Result<(), ControlsError> {
        // The curve checks the threshold, ratio and knee.
        CompressorCurve::new(controls.threshold, controls.ratio, controls.knee)?;
        let range = within(
            "range",
            controls.range.get(),
            0.0,
            MAX_RANGE,
            "within 0 to 100 dB",
        )?;
        let band = KeyFilter::BandPass {
            cutoff: controls.centre,
            q: controls.q,
        };
        // The bell is designed at the extreme gain, so a refusal is at the control and not later.
        Svf::<f64>::peaking(controls.centre, controls.q, Db::new(range), self.rate)?;
        self.key.retarget(band)?;
        // A centre is inside the rate's range, so it has a period.
        let tau = controls.centre.period().map_or(DETECTOR_MAX, |period| {
            (period * DETECTOR_PERIODS).min(DETECTOR_MAX)
        });
        self.design = Design {
            mode: controls.mode,
            centre: controls.centre,
            q: controls.q,
            threshold: F::from_unit(controls.threshold),
            knee: F::from_unit(controls.knee),
            ratio: F::from_unit(controls.ratio),
            range: F::from_design(range),
            follower: Follower::new(controls.times, self.rate),
            mean: OnePole::from_time_constant(tau, self.rate),
        };
        Ok(())
    }

    /// The bell for the current gain: a design the filter ramps to.
    fn design_bell(&mut self) {
        let gain = self.signed();
        if self.designed == Some(gain) {
            return;
        }
        // The centre and `Q` were checked at the retarget, at the largest gain.
        let bell = Svf::<F>::peaking(
            self.design.centre,
            self.design.q,
            Db::new(gain.into()),
            self.rate,
        );
        debug_assert!(bell.is_ok());
        if let Ok(bell) = bell {
            self.bell.retarget(bell.into());
            self.designed = Some(gain);
        }
    }

    /// No latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the bell rings after its input stops, at the largest boost or cut the range allows.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let at = |gain: f64| {
            Svf::<F>::peaking(self.design.centre, self.design.q, Db::new(gain), self.rate)
                .map_or(Tail::Unknown, |bell| {
                    SvfCoefficients::from(bell).tail(TAIL_FLOOR)
                })
        };
        let range: f64 = self.design.range.into();
        at(range).max(at(-range))
    }

    /// One frame of the detector: the key's `level` becomes the band's movement.
    #[inline]
    fn frame(&mut self, level: F) {
        let d = &self.design;
        let x = level.min(F::from_design(MAX_KEY));
        let mean = d.mean.step(&mut self.mean_square, x * x);
        let db = level_db((F::lit(2.0) * mean).sqrt());
        let curve = match d.mode {
            DynamicMode::Downward => gain_reduction(db, d.threshold, d.ratio, d.knee),
            DynamicMode::Upward => upward_gain_lift(db, d.threshold, d.ratio, d.knee),
        };
        d.follower.step(&mut self.moved, curve.min(d.range));
    }

    /// Runs the block's input into its output through the bell, the detector listening to `key`
    /// (`block.input()` for the band's own signal). No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the band's width or the key has channels
    /// at another frame count than the block. Nothing is processed then.
    pub fn process(
        &mut self,
        key: Planes<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.bell.width();
        block.check_channels(width, width)?;
        expect_key(block, &key)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let mut levels = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(self.interval - self.phase);
            let end = start + n;
            if self.phase == 0 {
                self.design_bell();
            }
            let levels = &mut levels[..n];
            self.key.levels(&key, start..end, levels);
            for &level in levels.iter() {
                self.frame(level);
            }
            let mut part = Block::new(input.slice(start..end), output.slice_mut(start..end));
            debug_assert!(part.is_ok(), "both slices are `n` frames of the block");
            if let Ok(part) = &mut part {
                let ran = self.bell.process(part);
                debug_assert!(ran.is_ok(), "the slices are the bell's width");
            }
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
