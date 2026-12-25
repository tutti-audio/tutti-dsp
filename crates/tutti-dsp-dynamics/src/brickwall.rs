use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, db_to_gain};
use tutti_units::{Db, Latency, Tail};

use crate::common::{MAX_THRESHOLD, moved};
use crate::error::{ControlsError, finite};

/// The controls of a [`Brickwall`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BrickwallControls {
    /// The level no sample passes: a ceiling of 0 dB is full scale.
    pub ceiling: Db,
}

impl BrickwallControls {
    /// A ceiling of 0 dB: samples between -1 and 1 pass unchanged.
    pub const DEFAULT: Self = Self { ceiling: Db::UNITY };
}

impl Default for BrickwallControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The per-frame offset a [`Brickwall`] adds to its ceiling, in the audio's float. It is required:
/// a ceiling that nothing drives takes a signal of zeros, which leaves the ceiling as it is, bit for
/// bit. The signal is at least as long as the frames a call renders:
/// [`process`](Brickwall::process) refuses a shorter one and renders nothing.
#[derive(Clone, Copy, Debug)]
pub struct BrickwallSignals<'a, F> {
    /// The offset of the ceiling, in dB ([`Linear`](tutti_dsp_interpolation::Offset::Linear) adds
    /// it), of every channel. A moved ceiling is clamped into [`MAX_THRESHOLD`] either way, and a
    /// frame that is not finite, or whose result is not finite, is an offset of 0.
    pub ceiling: Modulation<'a, F>,
}

/// A hard clip at a ceiling, on every channel of any width: the stage after a [`Limiter`](crate::Limiter)
/// that makes the ceiling a guarantee whatever the limiter's release did, or a clipper on its own.
///
/// Every sample is limited to `-ceiling..=ceiling`; one under it passes untouched. It has no memory, no
/// latency and no [`tail`](Self::tail). A NaN passes as NaN, and an infinite sample is limited to the ceiling. It is
/// not a limiter, though "brickwall" often names one: a clip distorts, where a limiter turns the
/// gain down.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{Brickwall, BrickwallControls, BrickwallSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_units::Db;
///
/// let mut wall = Brickwall::<f32>::new(ChannelCount::MONO);
/// wall.retarget(&BrickwallControls { ceiling: Db::new(-6.0206) }).unwrap();
/// let input = [0.25f32, 0.75, -2.0];
/// let mut output = [0.0f32; 3];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // Nothing drives the ceiling.
/// let zeros = [0.0f32; 3];
/// let ceiling = Modulation { law: Offset::Linear, frames: &zeros };
/// wall.process(BrickwallSignals { ceiling }, &mut block).unwrap();
/// assert_eq!(output[0], 0.25);
/// assert!((output[1] - 0.5).abs() < 1e-4 && (output[2] + 0.5).abs() < 1e-4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brickwall<F> {
    width: ChannelCount,
    /// The ceiling in dB, which the offset is added to.
    base: f64,
    ceiling: F,
}

/// The ceiling as an amplitude in `F`: one past the float's range passes everything, as `+inf`
/// would.
fn amplitude<F: Float>(db: F) -> F {
    let linear = db_to_gain(db);
    if linear.is_nan() { F::INFINITY } else { linear }
}

impl<F: Float> Brickwall<F> {
    /// A brickwall of `width` channels at full scale.
    #[must_use]
    pub const fn new(width: ChannelCount) -> Self {
        Self {
            width,
            base: 0.0,
            ceiling: F::ONE,
        }
    }

    /// The number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes the ceiling of `controls`. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::NotFinite`] for a ceiling that is not finite. Nothing changes then.
    /// [`retarget_clamped`](Self::retarget_clamped) takes such a ceiling instead of refusing it.
    pub fn retarget(&mut self, controls: &BrickwallControls) -> Result<(), ControlsError> {
        self.adopt(finite("ceiling", controls.ceiling.get())?);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) for any ceiling, so none is refused: a NaN reads as 0 dB,
    /// an infinite ceiling over the float's range passes everything and one under it clips
    /// everything to 0. A finite ceiling takes effect as it does in [`retarget`](Self::retarget).
    /// Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &BrickwallControls) {
        let db = controls.ceiling.get();
        self.adopt(if db.is_nan() { 0.0 } else { db });
    }

    /// Takes the ceiling `db`, which is not NaN.
    fn adopt(&mut self, db: f64) {
        self.base = db;
        let linear = Db::new(db).to_amplitude().get();
        // A ceiling past the float's range passes everything.
        self.ceiling = if linear > F::MAX.into() {
            F::INFINITY
        } else {
            F::from_design(linear)
        };
    }

    /// No latency: a clip has no memory.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// No tail whatever `floor` is: a clip has no memory, so its output stops when its input does.
    /// The argument is the one every runner's `tail` takes.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Runs the block's input into its output, each sample limited to the ceiling, which `signals`
    /// offsets frame by frame. A call whose offsets are all zero reads no signal. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the brickwall's width or the signal is
    /// shorter than the block. Nothing is processed then.
    pub fn process(
        &self,
        signals: BrickwallSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        signals.ceiling.check(frames)?;
        let modulated = !signals.ceiling.is_zero(frames);
        let limit = MAX_THRESHOLD.get();
        let (input, mut output) = block.split();
        for c in 0..self.width.count() {
            let xs = input.plane(c);
            let ys = output.plane_mut(c);
            if !modulated {
                for (y, &x) in ys.iter_mut().zip(xs) {
                    *y = x.clamp(-self.ceiling, self.ceiling);
                }
                continue;
            }
            // A moved ceiling is a power, so the last offset's is kept.
            let mut last = (0.0f64.to_bits(), self.ceiling);
            for (i, (y, &x)) in ys.iter_mut().zip(xs).enumerate() {
                let bits = signals.ceiling.offset(i).to_bits();
                if bits != last.0 {
                    let ceiling = moved(&signals.ceiling, self.base, i, -limit, limit)
                        .map_or(self.ceiling, |db| amplitude(F::from_design(db)));
                    last = (bits, ceiling);
                }
                *y = x.clamp(-last.1, last.1);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
