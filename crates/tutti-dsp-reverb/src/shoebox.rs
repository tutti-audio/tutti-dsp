use alloc::vec::Vec;

use tutti_buffers::ChannelIndex;
use tutti_units::{Gain, Metres, Normalized, Real, SampleRate, SampleSpan, Samples, Speed};

use crate::Tap;

/// The distance at which a path has gain 1, in metres: a path shorter than this is not louder.
const REFERENCE: f64 = 1.0;

/// One of the six walls of a room, the floor and ceiling included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Wall {
    /// The wall at `x = 0`.
    LowX,
    /// The wall at the far end of `x`.
    HighX,
    /// The wall at `y = 0`.
    LowY,
    /// The wall at the far end of `y`.
    HighY,
    /// The floor, at `z = 0`.
    LowZ,
    /// The ceiling, at the far end of `z`.
    HighZ,
}

/// How many times an echo may bounce off the walls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ReflectionOrder {
    /// Once: the six first echoes.
    #[default]
    First,
    /// Up to twice: the six, plus eighteen echoes that bounced twice.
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

/// A direction of a room: length (`X`), width (`Y`) or height (`Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Axis {
    /// Along the length, between [`LowX`](Wall::LowX) and [`HighX`](Wall::HighX).
    X,
    /// Along the width, between [`LowY`](Wall::LowY) and [`HighY`](Wall::HighY).
    Y,
    /// Along the height, between [`LowZ`](Wall::LowZ) and [`HighZ`](Wall::HighZ).
    Z,
}

impl Axis {
    /// The axes in order.
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];
}

/// A point in a room, as its distance from the walls at zero.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Position {
    /// The distance from the wall at `x = 0`.
    pub x: Metres,
    /// The distance from the wall at `y = 0`.
    pub y: Metres,
    /// The distance from the floor.
    pub z: Metres,
}

impl Position {
    /// Creates the point `(x, y, z)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{Axis, Position};
    /// use tutti_units::Metres;
    ///
    /// let metres = |x| Metres::new(x).unwrap();
    /// let mouth = Position::new(metres(2.0), metres(1.5), metres(1.7));
    /// assert_eq!(mouth.along(Axis::Z), metres(1.7));
    /// ```
    #[must_use]
    pub const fn new(x: Metres, y: Metres, z: Metres) -> Self {
        Self { x, y, z }
    }

    /// Returns the distance along `axis`.
    ///
    /// See [`new`](Self::new) for an example.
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
    /// A dimension of the room is zero.
    #[error("the room has zero size on axis {axis:?}")]
    Empty {
        /// The direction with no size.
        axis: Axis,
    },
    /// The sound source is outside the room.
    #[error("the source is outside the room on axis {axis:?}")]
    Source {
        /// The direction the source is outside on.
        axis: Axis,
    },
    /// The listener is outside the room.
    #[error("the listener is outside the room on axis {axis:?}")]
    Listener {
        /// The direction the listener is outside on.
        axis: Axis,
    },
}

// A rectangular room with a source and a listener inside it, whose early reflections are the
// images of the source in the walls (Allen and Berkley, "Image method for efficiently simulating
// small-room acoustics", 1979; Julius O. Smith, *Physical Audio Signal Processing*, "Early
// Reflections").
//
// The room spans `0..=L` on each axis, and each wall reflects a fraction `1 - alpha` of the
// amplitude, `alpha` its absorption. Along one axis, for the source at `s` and an integer `n`, the
// images are at `2 n L + s` (reflected `|n|` times off the near wall and `|n|` off the far one)
// and at `2 n L - s` (`|n - 1|` times off the near wall and `|n|` off the far one). An image `r`
// metres from the listener arrives after `r / c` and at the gain
// `prod (1 - alpha_w)^(reflections off wall w) / max(r, 1 m)`: the inverse-distance law, the direct
// path at 1 m having gain 1, and a path shorter than that no louder.
//
// [`taps`](Self::taps) are the images up to the [`ReflectionOrder`] sorted by delay, on channel 0;
// the direct path is left out unless asked for ([`with_direct`](Self::with_direct)), since early
// reflections are wet only. [`EarlyReflections`](crate::EarlyReflections) realizes them.
//
// With the `serde` feature a room saves as its size, the two positions, the absorption of each wall
// (in the order of [`Wall`]), the order, the speed of sound and whether the direct sound is a tap.
// It is read back through [`new`](Self::new), which refuses a room of zero size and a source or
// listener outside it, then the `with_*` methods, so a room read is one the constructor makes.
/// A rectangular room with a sound source and a listener, which works out the first echoes.
///
/// Give it the size, the two positions and how much the walls absorb. [`taps`](Self::taps) returns
/// each echo's delay and level, to run through [`EarlyReflections`](crate::EarlyReflections).
///
/// # Examples
///
/// A source and listener at one point, with walls that absorb a tenth:
///
/// ```
/// use tutti_dsp_reverb::{Position, ShoeboxRoom};
/// use tutti_units::{Metres, Normalized, SampleRate};
///
/// let metres = |x| Metres::new(x).unwrap();
/// let at = Position::new(metres(3.0), metres(4.0), metres(2.0));
/// let size = [metres(10.0), metres(8.0), metres(6.0)];
/// let room = ShoeboxRoom::new(size, at, at, Normalized::new(0.1).unwrap()).unwrap();
///
/// let taps = room.taps(SampleRate::HZ_48000);
/// assert_eq!(taps.len(), 6);
/// // The nearest echo is off the floor, 2 m away: 4 m of travel, and 0.9 / 4 as loud.
/// assert!((taps[0].gain.get() - 0.9 / 4.0).abs() < 1e-12);
/// ```
///
/// # The model
///
/// Each echo is a mirror image of the source in the walls (the image-source method: Allen and
/// Berkley, 1979; *PASP*, "Early Reflections").
///
/// A wall reflects `1 - absorption` of the level. An echo that travelled `r` metres arrives after
/// `r / c` (`c` the speed of sound) and is divided by `r`, or by 1 if `r` is under a metre.
///
/// The direct sound is left out unless you ask for it with [`with_direct`](Self::with_direct).
///
/// # Saving
///
/// With the `serde` feature a room saves as its size, positions, the absorption of each wall in the
/// order of [`Wall`], the order, the speed of sound and the direct flag. Reading checks it as
/// [`new`](Self::new) does.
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
    /// Creates a room of `size` (its length on each axis), with every wall absorbing `absorption`.
    ///
    /// It has one bounce, the speed of sound in air at 20 degrees C, and no direct sound.
    ///
    /// # Errors
    ///
    /// Returns [`ShoeboxError`] for a dimension of zero, or a source or listener outside the room.
    /// A position on a wall is inside.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{Axis, Position, ShoeboxError, ShoeboxRoom};
    /// use tutti_units::{Metres, Normalized};
    ///
    /// let metres = |x| Metres::new(x).unwrap();
    /// let inside = Position::new(metres(1.0), metres(1.0), metres(1.0));
    /// let outside = Position::new(metres(9.0), metres(1.0), metres(1.0));
    /// let size = [metres(4.0), metres(3.0), metres(3.0)];
    /// assert_eq!(
    ///     ShoeboxRoom::new(size, outside, inside, Normalized::new(0.3).unwrap()),
    ///     Err(ShoeboxError::Source { axis: Axis::X })
    /// );
    /// ```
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

    /// Returns the room with one `wall` absorbing `absorption`.
    ///
    /// # Examples
    ///
    /// A soft floor, two bounces, a slower speed of sound and the direct sound included:
    ///
    /// ```
    /// use tutti_dsp_reverb::{Position, ReflectionOrder, ShoeboxRoom, Wall};
    /// use tutti_units::{Metres, Normalized, SampleRate, Speed};
    ///
    /// let metres = |x| Metres::new(x).unwrap();
    /// let at = Position::new(metres(2.0), metres(2.0), metres(1.0));
    /// let size = [metres(5.0), metres(4.0), metres(3.0)];
    /// let room = ShoeboxRoom::new(size, at, at, Normalized::new(0.1).unwrap())
    ///     .unwrap()
    ///     .with_wall(Wall::LowZ, Normalized::new(0.8).unwrap())
    ///     .with_order(ReflectionOrder::Second)
    ///     .with_speed(Speed::SOUND_IN_AIR_20C)
    ///     .with_direct(true);
    /// // The direct sound, 6 single echoes and 18 double ones.
    /// assert_eq!(room.taps(SampleRate::HZ_48000).len(), 25);
    /// ```
    #[must_use]
    pub fn with_wall(mut self, wall: Wall, absorption: Normalized) -> Self {
        self.absorption[wall as usize] = absorption;
        self
    }

    /// Returns the room with echoes of up to `order` bounces.
    ///
    /// See [`with_wall`](Self::with_wall) for an example.
    #[must_use]
    pub fn with_order(self, order: ReflectionOrder) -> Self {
        Self { order, ..self }
    }

    /// Returns the room with its delays worked out from the speed of sound `speed`.
    ///
    /// See [`with_wall`](Self::with_wall) for an example.
    #[must_use]
    pub fn with_speed(self, speed: Speed) -> Self {
        Self { speed, ..self }
    }

    /// Returns the room with the direct sound as an echo too, if `direct` is `true`.
    ///
    /// See [`with_wall`](Self::with_wall) for an example.
    #[must_use]
    pub fn with_direct(self, direct: bool) -> Self {
        Self { direct, ..self }
    }

    /// Returns the echoes at `rate`, earliest first, all on channel 0.
    ///
    /// There are at most 25: the direct sound, 6 of one bounce and 18 of two. It allocates.
    ///
    /// See [`ShoeboxRoom`](Self#examples) for an example.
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
