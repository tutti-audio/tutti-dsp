use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_units::{Db, Latency, Tail};

use crate::common::{db_gain, driven};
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

/// The per-frame control signal a brickwall reads beside its audio, `None` where nothing drives it.
/// A signal is as long as the frames a call renders; a frame past its end, or one that is not
/// finite, is not driven and reads the set ceiling.
#[derive(Clone, Copy, Debug)]
pub struct BrickwallSignals<'a, F: Float> {
    /// The ceiling in dB.
    pub ceiling: Option<&'a [F]>,
}

impl<F: Float> Default for BrickwallSignals<'_, F> {
    fn default() -> Self {
        Self { ceiling: None }
    }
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
/// use tutti_units::Db;
///
/// let mut wall = Brickwall::<f32>::new(ChannelCount::MONO);
/// wall.retarget(&BrickwallControls { ceiling: Db::new(-6.0206) }).unwrap();
/// let input = [0.25f32, 0.75, -2.0];
/// let mut output = [0.0f32; 3];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// wall.process(BrickwallSignals::default(), &mut block).unwrap();
/// assert_eq!(output[0], 0.25);
/// assert!((output[1] - 0.5).abs() < 1e-4 && (output[2] + 0.5).abs() < 1e-4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brickwall<F> {
    width: ChannelCount,
    ceiling: F,
}

/// The ceiling as an amplitude in `F`: one past the float's range passes everything, as `+inf`
/// would.
fn amplitude<F: Float>(db: F) -> F {
    let linear = db_gain(db);
    if linear.is_nan() { F::INFINITY } else { linear }
}

impl<F: Float> Brickwall<F> {
    /// A brickwall of `width` channels at full scale.
    #[must_use]
    pub const fn new(width: ChannelCount) -> Self {
        Self {
            width,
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

    /// Runs the block's input into its output, each sample limited to the ceiling. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the brickwall's width. Nothing is processed
    /// then.
    pub fn process(
        &self,
        signals: BrickwallSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let (input, mut output) = block.split();
        for c in 0..self.width.count() {
            let xs = input.plane(c);
            let ys = output.plane_mut(c);
            for (i, (y, &x)) in ys.iter_mut().zip(xs).enumerate() {
                // Each frame's ceiling is found once per channel: a driven one is a power, so a
                // frame is cheap only when nothing drives it.
                let ceiling = driven(signals.ceiling, i).map_or(self.ceiling, amplitude);
                *y = x.clamp(-ceiling, ceiling);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
