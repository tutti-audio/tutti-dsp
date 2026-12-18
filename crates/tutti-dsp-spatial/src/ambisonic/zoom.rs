//! [`AmbisonicZoom`]: the dominance control of first-order ambisonics, a Lorentz boost of the four
//! first-order channels.

use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, Block, BlockMismatch, Float};
use tutti_units::{Direction, Latency, Samples, Tail, Unit};

use super::glide::Glide;
use super::harmonics::sn3d;
use super::{AmbisonicFormatError, NonFiniteAngle, scale};

/// The channels of a first-order field.
const CHANNELS: usize = 4;

/// The dominance of a [`AmbisonicZoom`] in decibels, at most 40 dB either way: the gain it gives a
/// source straight in the zoom direction, and the inverse of the gain it gives a source straight
/// opposite. Positive moves the sound field toward the direction, negative away from it, and 0 dB
/// leaves it as it is.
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
        self.0 * core::f64::consts::LN_10 / 20.0
    }
}

impl Default for Dominance {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// An [`AmbisonicZoom`] that cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ZoomError {
    /// A format other than ACN order with SN3D or N3D scaling.
    #[error(transparent)]
    Format(#[from] AmbisonicFormatError),
    /// A format of another order than the first: the boost is the first-order channels' alone.
    #[error("dominance is first order only, not order {}", found.get())]
    Order {
        /// The order of the format.
        found: AmbisonicOrder,
    },
    /// A direction with a NaN or an infinite azimuth.
    #[error(transparent)]
    NonFinite(#[from] NonFiniteAngle),
}

/// The dominance control of first-order ambisonics (Gerzon): the four channels `w y z x` are boosted
/// along a direction, so a source in the direction gets louder and moves toward it, and a source
/// opposite gets quieter and moves toward it too.
///
/// With `u` the unit vector of the direction and `v = (y, z, x)` the three directional channels in
/// SN3D, the boost of rapidity `p` is the Lorentz transformation
///
/// ```text
/// w' = cosh p · w + sinh p · (u·v)
/// v' = v + (cosh p - 1) (u·v) u + sinh p · w u
/// ```
///
/// of the metric `w² - |v|²`, with `p = ln λ` for the dominance gain `λ = 10^(dB/20)`. The patent of
/// Gerzon and Barton (US 5,757,927, "Surround sound apparatus") calls the forward dominance
/// transformation a Lorentz transformation that raises the front gain by `λ` and alters the rear
/// gain by `1/λ`; the matrix above is that boost written out. (Its own equations were not read; the
/// tests pin the formulas, not the patent.)
///
/// A plane wave from the direction `d` has `(w, v) = (1, d)`, a null vector `w² - |v|² = 0`, and the
/// boost keeps it null, so the result is a plane wave too: of the gain `cosh p + sinh p c` with
/// `c = u·d`, from the direction `d'` that the aberration of light gives. With `β = tanh p` the
/// component of `d'` along `u` is `(c + β) / (1 + β c)` and its component across `u` is that of `d`
/// divided by `cosh p (1 + β c)`. A source at `c = 1` gets the gain `e^p` and one at `c = -1` the gain
/// `e^-p`; every source moves toward `u`.
///
/// In N3D the three directional channels are `√3` times the SN3D ones. The boost is the same
/// transformation on the SN3D values, and `w² - |v|²/3` is the invariant there.
///
/// **Order.** Only the first-order channels have this boost: a Lorentz boost does not extend to
/// the higher degrees as a matrix on them, so a format of another order is refused.
///
/// The target glides from the matrix it was at over the `steps` the zoom was built with, as the
/// rotator's does; the matrix is read in closed form from the frame, so any cut of the stream into
/// blocks renders the same bits. The blend of two boosts is not a boost, so while a glide is under
/// way `w² - |v|²` is not exactly conserved. There is no state but the glide, so a NaN or an
/// infinity in the input reaches the four channels of its own frame and no other.
///
/// # Examples
///
/// A source straight ahead gets 6.02 dB louder at a dominance of 6.02 dB (`λ = 2`):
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
/// let input = [1.0f32, 0.0, 0.0, 1.0]; // w y z x: a source at the front
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, order.channels()).unwrap(),
///     PlanesMut::new(&mut output, order.channels()).unwrap(),
/// )
/// .unwrap();
/// zoom.process(&mut block).unwrap();
/// assert!((output[0] - 2.0).abs() < 1e-5 && (output[3] - 2.0).abs() < 1e-5);
/// ```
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
    let (cosh, sinh) = (libm::cosh(p), libm::sinh(p));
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
    /// A zoom of `format` toward `direction` at `dominance`, which glides to another in `steps` frames.
    ///
    /// # Errors
    ///
    /// [`ZoomError::Format`] for a format other than ACN order with SN3D or N3D scaling,
    /// [`ZoomError::Order`] for one that is not first order and [`ZoomError::NonFinite`] for a
    /// direction whose azimuth is NaN or infinite.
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

    /// The format it zooms.
    #[must_use]
    pub fn format(&self) -> AmbisonicFormat {
        self.format
    }

    /// Glides to the zoom toward `direction` at `dominance` from where the glide is now over its
    /// `steps`. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`NonFiniteAngle`] for a direction whose azimuth is NaN or infinite. The zoom is left as it
    /// was.
    pub fn retarget(
        &mut self,
        direction: Direction,
        dominance: Dominance,
    ) -> Result<(), NonFiniteAngle> {
        let matrix = boost(self.directional, dominance.rapidity(), axis(direction)?);
        self.glide.retarget(matrix);
        Ok(())
    }

    /// Moves to the zoom it glides to now, skipping the rest of the glide.
    pub fn jump_to_target(&mut self) {
        self.glide.jump_to_target();
    }

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: not at all.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::None
    }

    /// Zooms the block's input into its output, both the four channels of a first-order field. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the format's channels. Nothing is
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
                        *s += F::from_design(a + (b - a) * t) * x;
                    }
                }
                output.plane_mut(i)[start..start + n].copy_from_slice(&sum[..n]);
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests;
