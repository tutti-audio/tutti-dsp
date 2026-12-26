use tutti_buffers::{AmbisonicFormat, Block, BlockMismatch, ChannelCount, Float, MAX_CHANNELS};
use tutti_units::{Direction, Latency, Real, Samples, Tail};

use super::glide::Glide;
use super::{AmbisonicFormatError, NonFiniteAngle, degree_of, scale};
use crate::direction_set::finite_direction;

/// The real SN3D spherical harmonics of `direction` up to `order`, in ACN order.
///
/// `Y(n, m) = sqrt((2 - [m = 0]) (n - |m|)! / (n + |m|)!) P(n, |m|)(sin θ)` times `cos(|m| φ)` for
/// `m >= 0` and `sin(|m| φ)` for `m < 0`, with `P` the associated Legendre function without the
/// Condon-Shortley phase, by the upward recurrence in the degree.
pub(crate) fn sn3d(order: u8, direction: Direction) -> [f64; MAX_CHANNELS] {
    let azimuth = direction.azimuth.to_radians().get();
    let elevation = direction.elevation.to_radians().get();
    let (sin_el, cos_el) = (<f64 as Real>::sin(elevation), <f64 as Real>::cos(elevation));
    let mut out = [0.0; MAX_CHANNELS];
    // `P(m, m) = (2m - 1)!! cos(el)^m`, kept across the `m` loop.
    let mut diagonal = 1.0;
    for m in 0..=order {
        if m > 0 {
            diagonal *= f64::from(2 * m - 1) * cos_el;
        }
        // `p_prev` is `P(n - 2, m)` and `p` is `P(n - 1, m)` on entering degree `n`.
        let (mut p_prev, mut p) = (0.0, diagonal);
        for n in m..=order {
            if n > m + 1 {
                let next = (sin_el * f64::from(2 * n - 1) * p - f64::from(n + m - 1) * p_prev)
                    / f64::from(n - m);
                p_prev = p;
                p = next;
            } else if n == m + 1 {
                p_prev = p;
                p = sin_el * f64::from(2 * m + 1) * diagonal;
            }
            // `(n - m)! / (n + m)!` as a product, `n + m` at most 14.
            let mut ratio = 1.0;
            for j in (n - m + 1)..=(n + m) {
                ratio /= f64::from(j);
            }
            let norm = <f64 as Real>::sqrt(if m == 0 { 1.0 } else { 2.0 } * ratio) * p;
            let centre = usize::from(n) * usize::from(n) + usize::from(n);
            out[centre + usize::from(m)] = norm * <f64 as Real>::cos(f64::from(m) * azimuth);
            if m > 0 {
                out[centre - usize::from(m)] = norm * <f64 as Real>::sin(f64::from(m) * azimuth);
            }
        }
    }
    out
}

/// Why a [`Harmonics`] or an [`AmbisonicEncoder`] was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum HarmonicsError {
    /// A format other than ACN order with SN3D or N3D scaling.
    #[error(transparent)]
    Format(#[from] AmbisonicFormatError),
    /// A direction with a NaN or an infinite azimuth.
    #[error(transparent)]
    NonFinite(#[from] NonFiniteAngle),
}

/// The factor over SN3D of each of the channels of `format`, by ACN index: a degree's scale repeats
/// over its channels.
fn scales(format: AmbisonicFormat) -> Result<[f64; MAX_CHANNELS], AmbisonicFormatError> {
    let mut scales = [0.0; MAX_CHANNELS];
    for (acn, s) in scales
        .iter_mut()
        .enumerate()
        .take(format.channels().count())
    {
        *s = scale(format, degree_of(acn))?;
    }
    Ok(scales)
}

/// `direction`, or [`NonFiniteAngle`] when its azimuth is NaN or infinite.
fn refuse_unplaced(direction: Direction) -> Result<Direction, NonFiniteAngle> {
    if direction.azimuth.get().is_finite() {
        Ok(direction)
    } else {
        Err(NonFiniteAngle)
    }
}

/// The spherical harmonics of `direction` up to `order` times `scales`, the channels past the
/// order zero. The direction is finite.
fn scaled(order: u8, scales: &[f64; MAX_CHANNELS], direction: Direction) -> Harmonics {
    let channels = (usize::from(order) + 1) * (usize::from(order) + 1);
    let mut values = sn3d(order, direction);
    for (v, s) in values.iter_mut().zip(scales).take(channels) {
        *v *= s;
    }
    values[channels..].fill(0.0);
    Harmonics { values, channels }
}

/// The spherical harmonics of a direction in a format: the gains a plane wave from that direction
/// takes into each ambisonic channel.
///
/// The channels are in the AmbiX convention: ACN order, `acn = n² + n + m` for the degree `n` and
/// index `m` in `-n..=n`, scaled SN3D (or N3D, SN3D times `sqrt(2n + 1)`). The first four are
/// `1, y, z, x`, with `x` ahead, `y` to the left and `z` up: a source at azimuth `φ`
/// (counter-clockwise from the front) and elevation `θ` has `y = sin φ cos θ`, `z = sin θ` and
/// `x = cos φ cos θ`.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder};
/// use tutti_dsp_spatial::Harmonics;
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// // A source to the left: `y` is 1 and `x` and `z` are 0 (in ACN order `w y z x`).
/// let left = Direction::new(Azimuth::new(90.0), Elevation::default());
/// let h = Harmonics::new(AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap()), left).unwrap();
/// let [w, y, z, x] = h.as_slice() else { unreachable!() };
/// assert!((w - 1.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12);
/// assert!(z.abs() < 1e-12 && x.abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Harmonics {
    values: [f64; MAX_CHANNELS],
    channels: usize,
}

impl Harmonics {
    /// The harmonics of `direction` in `format`: `(order + 1)²` of them.
    ///
    /// # Errors
    ///
    /// [`HarmonicsError::Format`] for a format other than ACN order with SN3D or N3D scaling, and
    /// [`HarmonicsError::NonFinite`] for a direction whose azimuth is NaN or infinite.
    pub fn new(format: AmbisonicFormat, direction: Direction) -> Result<Self, HarmonicsError> {
        let scales = scales(format)?;
        Ok(scaled(
            format.order().get(),
            &scales,
            refuse_unplaced(direction)?,
        ))
    }

    /// The values in ACN order.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.values[..self.channels]
    }
}

impl AsRef<[f64]> for Harmonics {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a Harmonics {
    type Item = &'a f64;
    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// The encoder of a mono source at a direction into the channels of an ambisonic format: the source
/// times the [`Harmonics`] of its direction, which glide to a new direction over the `steps` the
/// encoder was built with.
///
/// The glide is read in closed form from the frame it is at, so any cut of the stream into blocks
/// renders the same bits. The encoder has no state but the glide, so a NaN or an infinity in the
/// input is only in the frame that carried it.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::AmbisonicEncoder;
/// use tutti_units::{Azimuth, Direction, Elevation, Samples};
///
/// let format = AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap());
/// let left = Direction::new(Azimuth::new(90.0), Elevation::default());
/// let mut encoder = AmbisonicEncoder::new(format, left, Samples::new(64)).unwrap();
///
/// let input = [0.5f32; 8];
/// let mut output = [0.0f32; 4 * 8]; // four channels, w y z x
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, format.channels()).unwrap(),
/// )
/// .unwrap();
/// encoder.process(&mut block).unwrap();
/// assert!((output[8] - 0.5).abs() < 1e-6); // y
/// ```
#[derive(Clone, Debug)]
pub struct AmbisonicEncoder {
    format: AmbisonicFormat,
    scales: [f64; MAX_CHANNELS],
    glide: Glide<MAX_CHANNELS>,
}

impl AmbisonicEncoder {
    /// An encoder of `format` placed at `direction`, which glides to another in `steps` frames.
    ///
    /// # Errors
    ///
    /// [`HarmonicsError::Format`] for a format other than ACN order with SN3D or N3D scaling, and
    /// [`HarmonicsError::NonFinite`] for a direction whose azimuth is NaN or infinite.
    pub fn new(
        format: AmbisonicFormat,
        direction: Direction,
        steps: Samples,
    ) -> Result<Self, HarmonicsError> {
        let scales = scales(format)?;
        let harmonics = scaled(format.order().get(), &scales, refuse_unplaced(direction)?);
        Ok(Self {
            format,
            scales,
            glide: Glide::new(harmonics.values, steps),
        })
    }

    /// The format it encodes to.
    #[must_use]
    pub fn format(&self) -> AmbisonicFormat {
        self.format
    }

    /// Sets the direction to `direction`, which the encoder glides to from where the glide is now
    /// over its `steps`. Allocates nothing.
    ///
    /// A direction whose azimuth is NaN or infinite is the front.
    pub fn retarget(&mut self, direction: Direction) {
        let harmonics = scaled(
            self.format.order().get(),
            &self.scales,
            finite_direction(direction),
        );
        self.glide.retarget(harmonics.values);
    }

    /// Moves the glide on as `frames` frames of silent input would, bit for bit, without running
    /// them, in constant time. Nothing but the glide is left from frame to frame, so a caller that
    /// skips silence calls it with the frames it skipped.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder};
    /// use tutti_dsp_spatial::AmbisonicEncoder;
    /// use tutti_units::{Azimuth, Direction, Elevation, Samples};
    ///
    /// let format = AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap());
    /// let mut encoder = AmbisonicEncoder::new(format, Direction::new(Azimuth::new(0.0), Elevation::default()), Samples::new(64)).unwrap();
    /// encoder.advance(Samples::new(100_000));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.glide.advance(frames);
    }

    /// Moves to the direction it glides to now, skipping the rest of the glide.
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

    /// Plays the block's mono input into the channels of its output: channel `c` is the frame times
    /// the gain of harmonic `c`, blended along the glide. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input is not mono or its output is not the format's
    /// channels. Nothing is processed then, and the glide does not move.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let channels = self.format.channels();
        block.check_channels(ChannelCount::MONO, channels)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let x = input.plane(0);
        self.glide.chunks(frames, |start, t, from, to| {
            for c in 0..channels.count() {
                let (a, b) = (from[c], to[c]);
                let y = &mut output.plane_mut(c)[start..start + t.len()];
                for ((y, &x), &t) in y.iter_mut().zip(&x[start..]).zip(t) {
                    *y = x * F::from_design(crate::glided(a, b, t));
                }
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests;
