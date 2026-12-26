use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Modulation, db_to_gain};
use tutti_units::{Db, Latency, Tail};

use crate::common::{MAX_THRESHOLD, moved};
use crate::error::{ControlsError, finite};

/// The settings of a [`Brickwall`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BrickwallControls {
    /// The level no sample passes. A ceiling of 0 dB is full scale, -1 to 1.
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

/// Changes to a [`Brickwall`]'s ceiling, one value per frame.
///
/// The field is required. A ceiling that nothing moves takes a signal of zeros, which leaves it
/// exactly as it is. A signal must be at least as long as the block. See [`Brickwall`] for an
/// example.
#[derive(Clone, Copy, Debug)]
pub struct BrickwallSignals<'a, F> {
    /// The change of the ceiling, in dB with [`Linear`](tutti_dsp_interpolation::Offset::Linear).
    ///
    /// A moved ceiling stays within [`MAX_THRESHOLD`] either way. A frame that is not finite, or
    /// whose result is not finite, counts as 0.
    pub ceiling: Modulation<'a, F>,
}

/// A hard clip at a ceiling: any sample louder than the ceiling is cut to it.
///
/// Use it after a [`Limiter`](crate::Limiter) as a last guard, or alone when you want the sound of
/// clipping. It is not a limiter, though "brickwall" often names one. A clip cuts the tops off a
/// wave, which you hear as distortion. A limiter turns the volume down instead.
///
/// # Examples
///
/// A ceiling of half of full scale (-6 dB):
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
/// // Nothing moves the ceiling while this block plays.
/// let zeros = [0.0f32; 3];
/// let ceiling = Modulation { law: Offset::Linear, frames: &zeros };
/// wall.process(BrickwallSignals { ceiling }, &mut block).unwrap();
///
/// assert_eq!(output[0], 0.25); // quiet: unchanged
/// assert!((output[1] - 0.5).abs() < 1e-4 && (output[2] + 0.5).abs() < 1e-4); // loud: cut
/// ```
///
/// It has no memory, no latency and no tail. A NaN passes as NaN, and an infinite sample is cut to
/// the ceiling.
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
    /// Creates a brickwall of `width` channels with a ceiling of 0 dB.
    ///
    /// See [`Brickwall`] for an example.
    #[must_use]
    pub const fn new(width: ChannelCount) -> Self {
        Self {
            width,
            base: 0.0,
            ceiling: F::ONE,
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Changes the ceiling. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`ControlsError::NotFinite`] if the ceiling is not finite. Nothing changes then.
    /// [`retarget_clamped`](Self::retarget_clamped) takes such a ceiling instead.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Brickwall, BrickwallControls};
    /// # use tutti_units::Db;
    /// # let mut wall = Brickwall::<f32>::new(ChannelCount::MONO);
    /// assert!(wall.retarget(&BrickwallControls { ceiling: Db::new(f64::NAN) }).is_err());
    /// assert!(wall.retarget(&BrickwallControls { ceiling: Db::new(-1.0) }).is_ok());
    /// ```
    pub fn retarget(&mut self, controls: &BrickwallControls) -> Result<(), ControlsError> {
        self.adopt(finite("ceiling", controls.ceiling.get())?);
        Ok(())
    }

    /// Changes the ceiling and refuses nothing.
    ///
    /// A NaN reads as 0 dB. An infinite ceiling above everything passes it all, and one below
    /// everything cuts it all to 0. A finite ceiling acts as with [`retarget`](Self::retarget). It
    /// does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Brickwall, BrickwallControls};
    /// # use tutti_units::Db;
    /// # let mut wall = Brickwall::<f32>::new(ChannelCount::MONO);
    /// wall.retarget_clamped(&BrickwallControls { ceiling: Db::new(f64::INFINITY) }); // passes all
    /// ```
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

    /// Returns no latency: a clip has no memory.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns no tail: the output stops when the input does.
    ///
    /// `floor` is ignored. It is here so every processor's `tail` takes the same argument.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Brickwall, BrickwallControls};
    /// # use tutti_units::Db;
    /// # let mut wall = Brickwall::<f32>::new(ChannelCount::MONO);
    /// use tutti_units::Tail;
    ///
    /// assert_eq!(wall.tail(Db::new(-120.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Turns the block's input into its output, with each sample cut to the ceiling.
    ///
    /// `signals` moves the ceiling frame by frame ([`BrickwallSignals`]). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the brickwall's width or the
    /// signal is shorter than the block. Nothing is processed then.
    ///
    /// See [`Brickwall`] for an example.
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
