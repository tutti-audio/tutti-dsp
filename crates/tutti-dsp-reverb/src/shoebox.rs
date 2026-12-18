//! [`ShoeboxRoom`]: the early reflections of a rectangular room, by the image-source method.

use alloc::vec::Vec;

use tutti_buffers::ChannelIndex;
use tutti_units::{Gain, Metres, Normalized, Real, SampleRate, SampleSpan, Samples, Speed};

use crate::Tap;

/// The distance at which a path has gain 1, in metres: a path shorter than this is not louder.
const REFERENCE: f64 = 1.0;

/// A wall of the room: the low or high end of an axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Wall {
    /// The wall at `x = 0`.
    LowX,
    /// The wall at `x = L_x`.
    HighX,
    /// The wall at `y = 0`.
    LowY,
    /// The wall at `y = L_y`.
    HighY,
    /// The wall at `z = 0`.
    LowZ,
    /// The wall at `z = L_z`.
    HighZ,
}

/// How many reflections an image has at most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ReflectionOrder {
    /// One reflection: the six images in the walls.
    #[default]
    First,
    /// Up to two reflections: the first-order images and the eighteen images that have reflected
    /// twice.
    Second,
}

impl ReflectionOrder {
    const fn reflections(self) -> u32 {
        match self {
            Self::First => 1,
            Self::Second => 2,
        }
    }
}

/// An axis of a room: the length (`X`), the width (`Y`) or the height (`Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Axis {
    /// The axis between the walls [`LowX`](Wall::LowX) and [`HighX`](Wall::HighX).
    X,
    /// The axis between the walls [`LowY`](Wall::LowY) and [`HighY`](Wall::HighY).
    Y,
    /// The axis between the walls [`LowZ`](Wall::LowZ) and [`HighZ`](Wall::HighZ).
    Z,
}

impl Axis {
    /// The axes in order.
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];
}

/// A point in a room: its distance from the `x = 0`, `y = 0` and `z = 0` walls.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Position {
    /// The distance from the wall at `x = 0`.
    pub x: Metres,
    /// The distance from the wall at `y = 0`.
    pub y: Metres,
    /// The distance from the wall at `z = 0`.
    pub z: Metres,
}

impl Position {
    /// Creates the point `(x, y, z)`.
    #[must_use]
    pub const fn new(x: Metres, y: Metres, z: Metres) -> Self {
        Self { x, y, z }
    }

    /// Returns the distance along `axis`.
    #[must_use]
    pub const fn along(&self, axis: Axis) -> Metres {
        match axis {
            Axis::X => self.x,
            Axis::Y => self.y,
            Axis::Z => self.z,
        }
    }
}

/// Why a [`ShoeboxRoom`] cannot be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ShoeboxError {
    /// A dimension is zero.
    #[error("the room has no extent on axis {axis:?}")]
    Empty {
        /// The axis with no extent.
        axis: Axis,
    },
    /// The source is outside the room.
    #[error("the source is outside the room on axis {axis:?}")]
    Source {
        /// The axis the source is out on.
        axis: Axis,
    },
    /// The listener is outside the room.
    #[error("the listener is outside the room on axis {axis:?}")]
    Listener {
        /// The axis the listener is out on.
        axis: Axis,
    },
}

/// A rectangular room with a source and a listener inside it, whose early reflections are the
/// images of the source in the walls (Allen and Berkley, "Image method for efficiently simulating
/// small-room acoustics", 1979; Julius O. Smith, *Physical Audio Signal Processing*, "Early
/// Reflections").
///
/// The room spans `0..=L` on each axis, and each wall reflects a fraction `1 - alpha` of the
/// amplitude, `alpha` its absorption. Along one axis, for the source at `s` and an integer `n`, the
/// images are at `2 n L + s` (reflected `|n|` times off the near wall and `|n|` off the far one)
/// and at `2 n L - s` (`|n - 1|` times off the near wall and `|n|` off the far one). An image `r`
/// metres from the listener arrives after `r / c` and at the gain
/// `prod (1 - alpha_w)^(reflections off wall w) / max(r, 1 m)`: the inverse-distance law, the direct
/// path at 1 m having gain 1, and a path shorter than that no louder.
///
/// [`taps`](Self::taps) are the images up to the [`ReflectionOrder`] sorted by delay, on channel 0;
/// the direct path is left out unless asked for ([`with_direct`](Self::with_direct)), since early
/// reflections are wet only. [`EarlyReflections`](crate::EarlyReflections) realizes them.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::{Position, ShoeboxRoom};
/// use tutti_units::{Metres, Normalized, SampleRate};
///
/// let m = |x| Metres::new(x).unwrap();
/// // A 10 by 8 by 6 m room with the source and the listener at one point, and walls that absorb
/// // a tenth: the six images are twice the wall distances away.
/// let at = Position::new(m(3.0), m(4.0), m(2.0));
/// let room = ShoeboxRoom::new([m(10.0), m(8.0), m(6.0)], at, at, Normalized::new(0.1).unwrap())
///     .unwrap();
/// let taps = room.taps(SampleRate::HZ_48000);
/// assert_eq!(taps.len(), 6);
/// // The nearest wall is the floor, 2 m away: its image is 4 m away and 0.9 / 4 loud.
/// assert!((taps[0].gain.get() - 0.9 / 4.0).abs() < 1e-12);
/// ```
///
/// With the `serde` feature a room saves as its size, the two positions, the absorption of each wall
/// (in the order of [`Wall`]), the order, the speed of sound and whether the direct sound is a tap.
/// It is read back through [`new`](Self::new), which refuses a room with no extent and a source or
/// listener outside it, then the `with_*` methods, so a room read is one the constructor makes.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "ShoeboxRoomForm", try_from = "ShoeboxRoomForm")
)]
pub struct ShoeboxRoom {
    size: [Metres; 3],
    source: Position,
    listener: Position,
    absorption: [Normalized; 6],
    order: ReflectionOrder,
    speed: Speed,
    direct: bool,
}

impl ShoeboxRoom {
    /// A room of `size` (its extent on each axis, from 0) with the source and the listener at the
    /// given positions in it, every wall absorbing `absorption`, first order, the speed of sound in
    /// air and no direct path.
    ///
    /// # Errors
    ///
    /// [`ShoeboxError`] for a dimension of zero, and for a source or listener outside the room (a
    /// position on a wall is inside).
    pub fn new(
        size: [Metres; 3],
        source: Position,
        listener: Position,
        absorption: Normalized,
    ) -> Result<Self, ShoeboxError> {
        for axis in Axis::ALL {
            let length = size[axis as usize];
            if length.get() == 0.0 {
                return Err(ShoeboxError::Empty { axis });
            }
            if source.along(axis) > length {
                return Err(ShoeboxError::Source { axis });
            }
            if listener.along(axis) > length {
                return Err(ShoeboxError::Listener { axis });
            }
        }
        Ok(Self {
            size,
            source,
            listener,
            absorption: [absorption; 6],
            order: ReflectionOrder::First,
            speed: Speed::SOUND_IN_AIR_20C,
            direct: false,
        })
    }

    /// Returns the room with `wall`'s absorption set to `absorption`.
    #[must_use]
    pub fn with_wall(mut self, wall: Wall, absorption: Normalized) -> Self {
        self.absorption[wall as usize] = absorption;
        self
    }

    /// Returns the room with images of at most `order` reflections.
    #[must_use]
    pub fn with_order(self, order: ReflectionOrder) -> Self {
        Self { order, ..self }
    }

    /// Returns the room with the delays computed from the speed of sound `speed`.
    #[must_use]
    pub fn with_speed(self, speed: Speed) -> Self {
        Self { speed, ..self }
    }

    /// Returns the room with the direct (source to listener) path included as a tap if `direct` is
    /// true, and left out if it is false.
    #[must_use]
    pub fn with_direct(self, direct: bool) -> Self {
        Self { direct, ..self }
    }

    /// Returns the taps at `rate`: one channel, sorted by delay, each image's delay `r / c` in frames
    /// and gain `prod (1 - alpha_w) / max(r, 1 m)` over the walls it was reflected off. At most 25
    /// taps (the direct path, 6 first-order and 18 second-order images). Allocates.
    #[must_use]
    pub fn taps(&self, rate: SampleRate) -> Vec<Tap> {
        let order = self.order.reflections();
        let mut images = Vec::new();
        for x in axis_images(order) {
            for y in axis_images(order) {
                for z in axis_images(order) {
                    let reflections = x.reflections() + y.reflections() + z.reflections();
                    if reflections <= order && (reflections > 0 || self.direct) {
                        images.push(self.tap([x, y, z], rate));
                    }
                }
            }
        }
        images.sort_by(|a, b| {
            a.delay
                .get()
                .total_cmp(&b.delay.get())
                .then(a.gain.get().total_cmp(&b.gain.get()))
        });
        images
    }

    /// The tap of the image `[x, y, z]`.
    fn tap(&self, image: [AxisImage; 3], rate: SampleRate) -> Tap {
        let mut squared = 0.0;
        let mut gain = 1.0;
        for (axis, image) in image.into_iter().enumerate() {
            // The image's signed coordinate and its gap to the listener: no unit covers a signed
            // coordinate, so this one sum of squares is plain metres.
            let length = self.size[axis].get();
            let source = self.source.along(Axis::ALL[axis]).get();
            let mirrored = if image.mirrored { -source } else { source };
            let gap = 2.0 * f64::from(image.n) * length + mirrored
                - self.listener.along(Axis::ALL[axis]).get();
            squared += gap * gap;
            let (low, high) = image.walls();
            gain *= <f64 as Real>::powf(1.0 - self.absorption[2 * axis].get(), f64::from(low))
                * <f64 as Real>::powf(1.0 - self.absorption[2 * axis + 1].get(), f64::from(high));
        }
        let distance = <f64 as Real>::sqrt(squared);
        let level = REFERENCE / distance.max(REFERENCE);
        let travel = Metres::new(distance).unwrap_or(Metres::NEUTRAL) / self.speed;
        Tap {
            delay: SampleSpan::from_seconds(travel, rate)
                .unwrap_or(SampleSpan::from_samples(Samples::ZERO)),
            gain: Gain::new(gain * level),
            channel: ChannelIndex::MIN,
        }
    }
}

/// One axis's image: the source at `2 n L + s`, or mirrored at `2 n L - s`.
#[derive(Clone, Copy, Debug)]
struct AxisImage {
    n: i32,
    mirrored: bool,
}

impl AxisImage {
    /// The reflections off the near wall and off the far one: `|n - q|` and `|n|`, with `q` 1 for a
    /// mirrored image.
    fn walls(self) -> (i32, i32) {
        ((self.n - i32::from(self.mirrored)).abs(), self.n.abs())
    }

    fn reflections(self) -> u32 {
        let (low, high) = self.walls();
        (low + high).unsigned_abs()
    }
}

/// The images on one axis with at most `order` reflections.
fn axis_images(order: u32) -> impl Iterator<Item = AxisImage> {
    (-1..=1)
        .flat_map(|n| [false, true].map(move |mirrored| AxisImage { n, mirrored }))
        .filter(move |image| image.reflections() <= order)
}

/// The saved form of [`ShoeboxRoom`]: its seven values, the walls' absorption in the order of
/// [`Wall`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "ShoeboxRoom")]
struct ShoeboxRoomForm {
    size: [Metres; 3],
    source: Position,
    listener: Position,
    absorption: [Normalized; 6],
    order: ReflectionOrder,
    speed: Speed,
    direct: bool,
}

#[cfg(feature = "serde")]
impl From<ShoeboxRoom> for ShoeboxRoomForm {
    fn from(room: ShoeboxRoom) -> Self {
        Self {
            size: room.size,
            source: room.source,
            listener: room.listener,
            absorption: room.absorption,
            order: room.order,
            speed: room.speed,
            direct: room.direct,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<ShoeboxRoomForm> for ShoeboxRoom {
    type Error = ShoeboxError;

    fn try_from(form: ShoeboxRoomForm) -> Result<Self, ShoeboxError> {
        const WALLS: [Wall; 6] = [
            Wall::LowX,
            Wall::HighX,
            Wall::LowY,
            Wall::HighY,
            Wall::LowZ,
            Wall::HighZ,
        ];
        let mut room = Self::new(form.size, form.source, form.listener, form.absorption[0])?
            .with_order(form.order)
            .with_speed(form.speed)
            .with_direct(form.direct);
        for (wall, absorption) in WALLS.into_iter().zip(form.absorption) {
            room = room.with_wall(wall, absorption);
        }
        Ok(room)
    }
}

#[cfg(test)]
mod tests;
