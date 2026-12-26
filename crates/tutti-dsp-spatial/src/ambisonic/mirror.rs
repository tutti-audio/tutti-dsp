use tutti_buffers::{AmbisonicOrder, Block, BlockMismatch, ChannelIndex, Float, MAX_CHANNELS};
use tutti_units::{Latency, Tail};

use super::degree_of;

const _: () = assert!(MAX_CHANNELS == u64::BITS as usize);

/// Which way [`AmbisonicMirror`] flips the field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MirrorAxis {
    /// Front and back swap (`x -> -x`).
    X,
    /// Left and right swap (`y -> -y`).
    Y,
    /// Up and down swap (`z -> -z`).
    Z,
}

/// Flips an ambisonic field, such as swapping left and right.
///
/// # Examples
///
/// A source to the left, flipped left to right. Channel `y` (ACN 1) changes sign:
///
/// ```
/// use tutti_buffers::{AmbisonicOrder, Block, ChannelIndex, Planes, PlanesMut};
/// use tutti_dsp_spatial::{AmbisonicMirror, MirrorAxis};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let mirror = AmbisonicMirror::new(order, MirrorAxis::Y);
/// assert!(mirror.is_flipped(ChannelIndex::new(1).unwrap()));
///
/// let input = [1.0f32, 1.0, 0.0, 0.0]; // w, y, z, x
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
/// # Which channels flip
///
/// A reflection only changes signs, so it keeps the energy of every degree, and twice is no change.
/// For channel degree `n` and index `m`:
///
/// - `y -> -y` flips the channels with `m < 0`.
/// - `x -> -x` turns `cos(mφ)` into `(-1)^m cos(mφ)` and `sin(|m| φ)` into
///   `(-1)^(|m|+1) sin(|m| φ)`.
/// - `z -> -z` flips the channels with `n - |m|` odd.
///
/// The signs are the same in SN3D and N3D.
///
/// # Saving
///
/// With the `serde` feature a mirror saves as its `order` and `axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "AmbisonicMirrorForm", from = "AmbisonicMirrorForm")
)]
pub struct AmbisonicMirror {
    order: AmbisonicOrder,
    axis: MirrorAxis,
    /// Bit `c` is set when ACN channel `c` changes sign; an order holds at most 64 channels.
    flipped: u64,
}

impl AmbisonicMirror {
    /// Creates the flip of a field of `order` along `axis`.
    ///
    /// See [`AmbisonicMirror`] for an example.
    #[must_use]
    pub fn new(order: AmbisonicOrder, axis: MirrorAxis) -> Self {
        let mut flipped = 0u64;
        for acn in 0..order.channels().count() {
            if is_flipped(axis, acn) {
                flipped |= 1u64 << acn;
            }
        }
        Self {
            order,
            axis,
            flipped,
        }
    }

    /// Returns the order.
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.order
    }

    /// Returns the axis it flips.
    #[must_use]
    pub const fn axis(&self) -> MirrorAxis {
        self.axis
    }

    /// Returns `true` if the sign of ACN channel `channel` flips; `false` for a channel the order
    /// lacks.
    ///
    /// See [`AmbisonicMirror`] for an example.
    #[must_use]
    pub fn is_flipped(&self, channel: ChannelIndex) -> bool {
        channel.get() < MAX_CHANNELS && self.flipped >> channel.get() & 1 == 1
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: not at all.
    #[must_use]
    pub const fn tail(&self) -> Tail {
        Tail::None
    }

    /// Copies the input of `block` to its output, negating the flipped channels.
    ///
    /// This does not allocate. See [`AmbisonicMirror`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the channels of the order. Nothing
    /// is processed then.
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
fn is_flipped(axis: MirrorAxis, acn: usize) -> bool {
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
