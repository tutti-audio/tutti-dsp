//! [`AmbisonicMirror`]: the reflection of an ambisonic sound field in a plane through the listener.

use tutti_buffers::{AmbisonicOrder, Block, BlockMismatch, ChannelIndex, Float, MAX_CHANNELS};
use tutti_units::{Latency, Tail};

use super::degree_of;

const _: () = assert!(MAX_CHANNELS == u16::BITS as usize);

/// The axis a reflection negates: the plane it mirrors in is the one the axis is normal to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MirrorAxis {
    /// `x -> -x`: front and back swap.
    X,
    /// `y -> -y`: left and right swap.
    Y,
    /// `z -> -z`: up and down swap.
    Z,
}

/// The reflection of an ambisonic sound field: a source at `d` is carried to the source at the
/// reflection of `d` in the plane normal to a [`MirrorAxis`].
///
/// A reflection is a sign on each channel and nothing else. The real harmonic of degree `n` and
/// index `m` is `P(n, |m|)(sin θ)` times `cos(mφ)` for `m >= 0` and `sin(|m| φ)` for `m < 0`
/// (see [`Harmonics`](crate::Harmonics)), whose parities in the angles give the signs:
///
/// - `y -> -y` is `φ -> -φ`: only `sin(|m| φ)` changes sign, so the channels with `m < 0` flip.
/// - `x -> -x` is `φ -> π - φ`: `cos(mφ)` becomes `(-1)^m cos(mφ)` and `sin(|m| φ)` becomes
///   `(-1)^(|m|+1) sin(|m| φ)`.
/// - `z -> -z` is `θ -> -θ`: `P(n, |m|)(-s) = (-1)^(n-|m|) P(n, |m|)(s)`, so the channels with
///   `n - |m|` odd flip.
///
/// The signs are the same in SN3D and N3D, whose channels differ by a factor per degree. The mirror is
/// memoryless and its matrix is diagonal with entries of magnitude 1, so it preserves the energy of
/// every degree, and mirroring twice is the identity. A NaN or an infinity in the input is the
/// frame it is in the output and nothing more.
///
/// # Examples
///
/// A source to the left, mirrored in `y`, is to the right: channel `y` (ACN 1) changes sign.
///
/// ```
/// use tutti_buffers::{AmbisonicOrder, Block, Planes, PlanesMut};
/// use tutti_dsp_spatial::{AmbisonicMirror, MirrorAxis};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let mirror = AmbisonicMirror::new(order, MirrorAxis::Y);
/// let input = [1.0f32, 1.0, 0.0, 0.0]; // channels w y z x, one frame
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, order.channels()).unwrap(),
///     PlanesMut::new(&mut output, order.channels()).unwrap(),
/// )
/// .unwrap();
/// mirror.process(&mut block).unwrap();
/// assert_eq!(output, [1.0, -1.0, 0.0, 0.0]);
/// ```
///
/// With the `serde` feature a mirror saves as its `order` and `axis`, and the channels it flips are
/// derived again on read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "AmbisonicMirrorForm", from = "AmbisonicMirrorForm")
)]
pub struct AmbisonicMirror {
    order: AmbisonicOrder,
    axis: MirrorAxis,
    /// Bit `c` is set when ACN channel `c` changes sign; an order holds at most 16 channels.
    flipped: u16,
}

impl AmbisonicMirror {
    /// The reflection of a field of `order` along `axis`.
    #[must_use]
    pub fn new(order: AmbisonicOrder, axis: MirrorAxis) -> Self {
        let mut flipped = 0u16;
        for acn in 0..order.channels().count() {
            if flips(axis, acn) {
                flipped |= 1 << acn;
            }
        }
        Self {
            order,
            axis,
            flipped,
        }
    }

    /// The order.
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.order
    }

    /// The axis it negates.
    #[must_use]
    pub const fn axis(&self) -> MirrorAxis {
        self.axis
    }

    /// Whether the reflection flips the sign of ACN channel `channel`; `false` for a channel the order
    /// lacks.
    #[must_use]
    pub fn flips(&self, channel: ChannelIndex) -> bool {
        channel.get() < MAX_CHANNELS && self.flipped >> channel.get() & 1 == 1
    }

    /// The processing latency: none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: not at all.
    #[must_use]
    pub const fn tail(&self) -> Tail {
        Tail::None
    }

    /// Copies the block's input to its output with the flipped channels negated. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the channels of the order. Nothing is
    /// processed then.
    pub fn process<F: Float>(&self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let channels = self.order.channels();
        block.check_channels(channels, channels)?;
        let (input, mut output) = block.split();
        for (c, (x, y)) in input.iter().zip(output.iter_mut()).enumerate() {
            if self.flipped >> c & 1 == 1 {
                for (y, &x) in y.iter_mut().zip(x) {
                    *y = -x;
                }
            } else {
                y.copy_from_slice(x);
            }
        }
        Ok(())
    }
}

/// Whether the reflection along `axis` flips ACN channel `acn`.
fn flips(axis: MirrorAxis, acn: usize) -> bool {
    let n = usize::from(degree_of(acn));
    let m = acn as isize - (n * n + n) as isize;
    let abs = m.unsigned_abs();
    match axis {
        MirrorAxis::Y => m < 0,
        // `cos(m φ) -> (-1)^m cos(m φ)` and `sin(|m| φ) -> (-1)^(|m|+1) sin(|m| φ)`.
        MirrorAxis::X => (abs % 2 == 1) == (m >= 0),
        MirrorAxis::Z => (n - abs) % 2 == 1,
    }
}

/// The saved form of [`AmbisonicMirror`]: the arguments of [`AmbisonicMirror::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "AmbisonicMirror")]
struct AmbisonicMirrorForm {
    order: AmbisonicOrder,
    axis: MirrorAxis,
}

#[cfg(feature = "serde")]
impl From<AmbisonicMirror> for AmbisonicMirrorForm {
    fn from(mirror: AmbisonicMirror) -> Self {
        Self {
            order: mirror.order,
            axis: mirror.axis,
        }
    }
}

#[cfg(feature = "serde")]
impl From<AmbisonicMirrorForm> for AmbisonicMirror {
    fn from(form: AmbisonicMirrorForm) -> Self {
        Self::new(form.order, form.axis)
    }
}
#[cfg(test)]
mod tests;
