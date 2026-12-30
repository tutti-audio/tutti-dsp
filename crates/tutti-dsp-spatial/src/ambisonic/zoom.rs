use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, Block, BlockMismatch, Float};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Direction, Latency, Real, Samples, Tail, Unit};

use super::glide::Glide;
use super::harmonics::sn3d;
use super::{AmbisonicFormatError, NonFiniteAngle, scale};

/// The channels of a first-order field.
const CHANNELS: usize = 4;

/// How strongly an [`AmbisonicZoom`] pulls the field toward a direction, in dB, at most 40 either
/// way.
///
/// It is the gain a source gets straight ahead in that direction, and the inverse of the gain of
/// one straight behind. Positive pulls toward the direction, negative away, and 0 changes nothing.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::Dominance;
///
/// assert_eq!(Dominance::new(41.0), None);
/// assert_eq!(Dominance::NEUTRAL.get(), 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a finite dominance of at most 40 dB either way, in decibels",
    valid = |raw| raw.is_finite() && raw.abs() <= 40.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Dominance(f64);

impl Dominance {
    /// 0 dB: the field as it is.
    pub const NEUTRAL: Self = Self(0.0);

    /// The rapidity of the boost, `ln λ` for the gain `λ = 10^(dB / 20)`.
    fn rapidity(self) -> f64 {
        Db::new(self.0).nepers()
    }
}

impl Default for Dominance {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// The error for building an [`AmbisonicZoom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ZoomError {
    /// The format is not ACN order with SN3D or N3D scaling.
    #[error(transparent)]
    Format(#[from] AmbisonicFormatError),
    /// The format is not first order. The zoom works on the first-order channels alone.
    #[error("dominance is first order only, not order {}", found.get())]
    Order {
        /// The order of the format.
        found: AmbisonicOrder,
    },
    /// The direction's azimuth is NaN or infinite.
    #[error(transparent)]
    NonFinite(#[from] NonFiniteAngle),
}

/// Pulls a first-order ambisonic field toward one direction.
///
/// A source in that direction gets louder, one opposite gets quieter, and every source moves toward
/// it. This is Gerzon's *dominance* control. It works on first order only.
///
/// # Examples
///
/// A source ahead, pulled forward by 6.02 dB (a gain of 2), comes out twice as loud:
///
/// ```
/// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, Block, Planes, PlanesMut};
/// use tutti_dsp_spatial::{AmbisonicZoom, Dominance};
/// use tutti_units::{Azimuth, Direction, Elevation, Samples};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let format = AmbisonicFormat::ambix(order);
/// let front = Direction::new(Azimuth::new(0.0), Elevation::default());
/// let dominance = Dominance::new(20.0 * 2.0f64.log10()).unwrap();
/// let mut zoom = AmbisonicZoom::new(format, front, dominance, Samples::new(64)).unwrap();
///
/// let input = [1.0f32, 0.0, 0.0, 1.0]; // w, y, z, x: a source ahead
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, order.channels()).unwrap(),
///     PlanesMut::new(&mut output, order.channels()).unwrap(),
/// )
/// .unwrap();
/// zoom.process(&mut block).unwrap();
/// assert!((output[0] - 2.0).abs() < 1e-5 && (output[3] - 2.0).abs() < 1e-5);
/// ```
///
/// # While it glides
///
/// A new setting is reached over the `steps` the zoom was built with, and cutting the stream into
/// blocks differently gives the same output. A blend of two zooms is not a zoom, so while it glides
/// `w² - |v|²` (below) is not exactly conserved. A NaN or an infinity in the input reaches the four
/// channels of its own frame.
///
/// # Algorithm
///
/// With `u` the unit vector of the direction and `v = (y, z, x)` the directional channels in SN3D,
/// the boost of *rapidity* `p = ln λ`, for the gain `λ = 10^(dB/20)`, is the Lorentz transformation
///
/// ```text
/// w' = cosh p · w + sinh p · (u·v)
/// v' = v + (cosh p - 1) (u·v) u + sinh p · w u
/// ```
///
/// of the metric `w² - |v|²`. A plane wave from `d` has `w² - |v|² = 0`, and stays so: it comes out
/// as a plane wave of gain `cosh p + sinh p c`, with `c = u·d`, from the direction the aberration
/// of light gives. With `β = tanh p`, the part of that direction along `u` is
/// `(c + β) / (1 + β c)`, and the part across is that of `d` divided by `cosh p (1 + β c)`. A
/// source at `c = 1` gets the gain `e^p`, one at `c = -1` the gain `e^-p`.
///
/// In N3D the directional channels are `√3` times larger, and `w² - |v|²/3` is the invariant. A
/// Lorentz boost does not extend to the higher degrees, so other orders are refused.
///
/// # Background
///
/// The patent of Gerzon and Barton, US 5,757,927, "Surround sound apparatus", calls the forward
/// dominance transformation a Lorentz transformation that raises the front gain by `λ` and alters
/// the rear gain by `1/λ`. The matrix above is that boost written out.
#[derive(Clone, Debug)]
pub struct AmbisonicZoom {
    format: AmbisonicFormat,
    /// The factor of the directional channels over SN3D.
    directional: f64,
    glide: Glide<{ CHANNELS * CHANNELS }>,
}

/// The unit vector `(y, z, x)` of `direction`, in the order of the directional channels.
fn axis(direction: Direction) -> Result<[f64; 3], NonFiniteAngle> {
    if !direction.azimuth.get().is_finite() {
        return Err(NonFiniteAngle);
    }
    let h = sn3d(1, direction);
    Ok([h[1], h[2], h[3]])
}

/// The boost of rapidity `p` along `u` as a matrix over `w y z x`, for directional channels
/// `directional` times SN3D: `M = D B D⁻¹` for the SN3D boost `B` and `D = diag(1, k, k, k)`.
fn boost(directional: f64, p: f64, u: [f64; 3]) -> [f64; CHANNELS * CHANNELS] {
    let (cosh, sinh) = (Real::cosh(p), Real::sinh(p));
    let mut m = [0.0; CHANNELS * CHANNELS];
    m[0] = cosh;
    for i in 0..3 {
        m[i + 1] = sinh * u[i] / directional;
        m[(i + 1) * CHANNELS] = sinh * u[i] * directional;
        for j in 0..3 {
            let identity = if i == j { 1.0 } else { 0.0 };
            m[(i + 1) * CHANNELS + j + 1] = identity + (cosh - 1.0) * u[i] * u[j];
        }
    }
    m
}

impl AmbisonicZoom {
    /// Creates a zoom of `format` toward `direction` at `dominance`, gliding to new settings in
    /// `steps` frames.
    ///
    /// See [`AmbisonicZoom`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`ZoomError::Format`] for a format other than ACN with SN3D or N3D,
    /// [`ZoomError::Order`] for one that is not first order, and [`ZoomError::NonFinite`] for a NaN
    /// or infinite azimuth.
    pub fn new(
        format: AmbisonicFormat,
        direction: Direction,
        dominance: Dominance,
        steps: Samples,
    ) -> Result<Self, ZoomError> {
        let directional = scale(format, 1)?;
        if format.order().get() != 1 {
            return Err(ZoomError::Order {
                found: format.order(),
            });
        }
        let matrix = boost(directional, dominance.rapidity(), axis(direction)?);
        Ok(Self {
            format,
            directional,
            glide: Glide::new(matrix, steps),
        })
    }

    /// Returns the format it zooms.
    #[must_use]
    pub fn format(&self) -> AmbisonicFormat {
        self.format
    }

    /// Sets the direction and dominance to glide to, from where the glide is now.
    ///
    /// This does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`NonFiniteAngle`] for a NaN or infinite azimuth. The zoom is left as it was.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder};
    /// use tutti_dsp_spatial::{AmbisonicZoom, Dominance};
    /// use tutti_units::{Azimuth, Direction, Elevation, Samples};
    ///
    /// let format = AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap());
    /// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
    /// let mut zoom = AmbisonicZoom::new(format, at(0.0), Dominance::NEUTRAL, Samples::new(64)).unwrap();
    ///
    /// assert!(zoom.retarget(at(90.0), Dominance::new(6.0).unwrap()).is_ok());
    /// assert!(zoom.retarget(at(f64::NAN), Dominance::NEUTRAL).is_err());
    /// ```
    pub fn retarget(
        &mut self,
        direction: Direction,
        dominance: Dominance,
    ) -> Result<(), NonFiniteAngle> {
        let matrix = boost(self.directional, dominance.rapidity(), axis(direction)?);
        self.glide.retarget(matrix);
        Ok(())
    }

    /// Moves to the target setting at once.
    pub fn jump_to_target(&mut self) {
        self.glide.jump_to_target();
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: not at all.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    /// Zooms the input of `block` into its output, both the four channels of a first-order field.
    ///
    /// This does not allocate. See [`AmbisonicZoom`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the format's channels. Nothing is
    /// processed then, and the glide does not move.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let channels = self.format.channels();
        block.check_channels(channels, channels)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        self.glide.chunks(frames, |start, t, from, to| {
            let n = t.len();
            for i in 0..CHANNELS {
                let mut sum = [F::ZERO; super::glide::CHUNK];
                for j in 0..CHANNELS {
                    let k = i * CHANNELS + j;
                    let (a, b) = (from[k], to[k]);
                    if a == 0.0 && b == 0.0 {
                        continue;
                    }
                    let x = &input.plane(j)[start..start + n];
                    for ((s, &x), &t) in sum.iter_mut().zip(x).zip(t) {
                        *s += F::from_design(crate::glided(a, b, t)) * x;
                    }
                }
                output.plane_mut(i)[start..start + n].copy_from_slice(&sum[..n]);
            }
        });
        Ok(())
    }
}

impl StatefulProcessor for AmbisonicZoom {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.glide.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        true
    }

    fn advance(&mut self, frames: Samples) {
        self.glide.advance(frames);
    }

    fn reset(&mut self) {
        Self::jump_to_target(self);
    }
}

#[cfg(test)]
mod tests;
