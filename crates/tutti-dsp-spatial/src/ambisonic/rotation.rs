use tutti_buffers::{AmbisonicOrder, Block, BlockMismatch, Float, MAX_CHANNELS};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{ArcDegrees, Db, Direction, Latency, Real, Samples, Tail};

use super::glide::{CHUNK, Glide};
use crate::direction_set::finite_direction;

/// The highest degree: the order cap.
const MAX_DEGREE: usize = AmbisonicOrder::MAX.get() as usize;

/// A square matrix over the ambisonic channels, row by column.
type Matrix = [[f64; MAX_CHANNELS]; MAX_CHANNELS];

/// A turn of an ambisonic sound field around the listener.
///
/// Turning the head left while a sound stays put is the same as turning the field right. A rotation
/// says where the front goes (`front`), and how much to *roll* about the front axis. It is a table
/// of gains over the channels, which [`AmbisonicRotator`] applies.
///
/// # Examples
///
/// A quarter turn to the left moves a source at the front to the left. So channel `y` (ACN 1) takes
/// what channel `x` (ACN 3) had:
///
/// ```
/// use tutti_buffers::AmbisonicOrder;
/// use tutti_dsp_spatial::Rotation;
/// use tutti_units::{ArcDegrees, Azimuth, Direction, Elevation};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let turn = Rotation::new(order, at(90.0), ArcDegrees::new(0.0));
/// assert!((turn.get(1, 3) - 1.0).abs() < 1e-12);
/// assert!(turn.get(3, 3).abs() < 1e-12);
///
/// // The inverse turns back.
/// assert!((turn.inverse().get(3, 1) - 1.0).abs() < 1e-12);
///
/// // An angle that is not finite counts as 0.
/// let bad = Rotation::new(order, at(f64::NAN), ArcDegrees::new(f64::INFINITY));
/// assert_eq!(bad, Rotation::new(order, at(0.0), ArcDegrees::new(0.0)));
/// ```
///
/// # Axes
///
/// `R = Rz(azimuth) Ry(-elevation) Rx(roll)`, each a right-handed turn about an axis of the
/// listener's frame (`x` ahead, `y` left, `z` up). `roll` comes first (positive from `y` toward
/// `z`), then the front moves to `front`. A turn along the horizon by `t` moves a source at bearing
/// `φ` to `φ + t`.
///
/// For every direction `d`, `Harmonics(R d) = M Harmonics(d)`.
///
/// # Algorithm
///
/// The matrix is block diagonal by degree, built by the recursion of Ivanic and Ruedenberg
/// ("Rotation Matrices for Real Spherical Harmonics. Direct Determination by Recursion", J. Phys.
/// Chem. 100, 1996, with the corrections of J. Phys. Chem. A 102, 1998). It is the same in SN3D and
/// N3D, and it is orthogonal: it preserves the energy of every degree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation {
    order: AmbisonicOrder,
    matrix: Matrix,
}

impl Rotation {
    /// Creates the rotation that carries the front to `front`, after a `roll` about the front.
    ///
    /// A NaN or infinite azimuth or roll is 0. See [`Rotation`] for an example.
    #[must_use]
    pub fn new(order: AmbisonicOrder, front: Direction, roll: ArcDegrees) -> Self {
        let front = finite_direction(front);
        let roll = if roll.get().is_finite() {
            roll
        } else {
            ArcDegrees::new(0.0)
        };
        let r = cartesian(
            front.azimuth.to_radians().get(),
            -front.elevation.to_radians().get(),
            roll.get().to_radians(),
        );
        // `blocks[n]` is the degree-`n` block, `(2n + 1)^2` entries indexed by `m + n`.
        let mut blocks = [[[0.0; 2 * MAX_DEGREE + 1]; 2 * MAX_DEGREE + 1]; MAX_DEGREE + 1];
        blocks[0][0][0] = 1.0;
        // Degree 1 in ACN order `(y, z, x)`: index `m + 1` is the axis `[1, 2, 0][m + 1]`.
        const AXIS: [usize; 3] = [1, 2, 0];
        for (i, row) in blocks[1].iter_mut().take(3).enumerate() {
            for (j, entry) in row.iter_mut().take(3).enumerate() {
                *entry = r[AXIS[i]][AXIS[j]];
            }
        }
        for n in 2..=usize::from(order.get()) {
            let (lower, upper) = blocks.split_at_mut(n);
            recurse(n, &lower[n - 1], &lower[1], &mut upper[0]);
        }
        let mut matrix = [[0.0; MAX_CHANNELS]; MAX_CHANNELS];
        for n in 0..=usize::from(order.get()) {
            for i in 0..=2 * n {
                for j in 0..=2 * n {
                    matrix[n * n + i][n * n + j] = blocks[n][i][j];
                }
            }
        }
        Self { order, matrix }
    }

    /// Returns the rotation that undoes this one.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let mut matrix = [[0.0; MAX_CHANNELS]; MAX_CHANNELS];
        for (i, row) in matrix.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = self.matrix[j][i];
            }
        }
        Self {
            order: self.order,
            matrix,
        }
    }

    /// Returns the order.
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.order
    }

    /// Returns the gain from input channel `column` to output channel `row` (ACN), or 0 outside the
    /// order.
    ///
    /// See [`Rotation`] for an example.
    #[must_use]
    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.matrix
            .get(row)
            .and_then(|r| r.get(column))
            .copied()
            .unwrap_or(0.0)
    }

    fn flat(&self) -> [f64; MAX_CHANNELS * MAX_CHANNELS] {
        let mut flat = [0.0; MAX_CHANNELS * MAX_CHANNELS];
        for (row, out) in self.matrix.iter().zip(flat.chunks_mut(MAX_CHANNELS)) {
            out.copy_from_slice(row);
        }
        flat
    }
}

/// `Rz(yaw) Ry(pitch) Rx(roll)` as a matrix on `(x, y, z)`, the angles in radians.
fn cartesian(yaw: f64, pitch: f64, roll: f64) -> [[f64; 3]; 3] {
    let (sy, cy) = (<f64 as Real>::sin(yaw), <f64 as Real>::cos(yaw));
    let (sp, cp) = (<f64 as Real>::sin(pitch), <f64 as Real>::cos(pitch));
    let (sr, cr) = (<f64 as Real>::sin(roll), <f64 as Real>::cos(roll));
    let rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
        let mut c = [[0.0; 3]; 3];
        for (i, row) in c.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        c
    };
    mul(rz, mul(ry, rx))
}

type DegreeBlock = [[f64; 2 * MAX_DEGREE + 1]; 2 * MAX_DEGREE + 1];

/// The entry `(a, b)` of a block of degree `n`, with `a` and `b` in `-n..=n`.
fn entry(block: &DegreeBlock, n: usize, a: isize, b: isize) -> f64 {
    let n = n as isize;
    if a.abs() > n || b.abs() > n {
        return 0.0;
    }
    block[(a + n) as usize][(b + n) as usize]
}

/// Degree `n` of the recursion: the block from the block `below` of degree `n - 1` and the degree-1
/// block `first`.
fn recurse(n: usize, below: &DegreeBlock, first: &DegreeBlock, block: &mut DegreeBlock) {
    let l = n as isize;
    let r1 = |i: isize, j: isize| entry(first, 1, i, j);
    let prev = |a: isize, b: isize| entry(below, n - 1, a, b);
    // `P(i, a, b)` of the recursion.
    let p = |i: isize, a: isize, b: isize| {
        if b == l {
            r1(i, 1) * prev(a, l - 1) - r1(i, -1) * prev(a, -l + 1)
        } else if b == -l {
            r1(i, 1) * prev(a, -l + 1) + r1(i, -1) * prev(a, l - 1)
        } else {
            r1(i, 0) * prev(a, b)
        }
    };
    let delta = |a: isize, b: isize| if a == b { 1.0 } else { 0.0 };
    for m in -l..=l {
        for nn in -l..=l {
            let d = if nn.abs() < l {
                ((l + nn) * (l - nn)) as f64
            } else {
                (2 * l * (2 * l - 1)) as f64
            };
            let am = m.abs();
            let u = <f64 as Real>::sqrt(((l + m) * (l - m)) as f64 / d);
            let v = 0.5
                * <f64 as Real>::sqrt((1.0 + delta(m, 0)) * ((l + am - 1) * (l + am)) as f64 / d)
                * (1.0 - 2.0 * delta(m, 0));
            let w = -0.5
                * <f64 as Real>::sqrt(((l - am - 1) * (l - am)) as f64 / d)
                * (1.0 - delta(m, 0));
            let mut value = 0.0;
            if u != 0.0 {
                value += u * p(0, m, nn);
            }
            if v != 0.0 {
                let big_v = if m == 0 {
                    p(1, 1, nn) + p(-1, -1, nn)
                } else if m > 0 {
                    p(1, m - 1, nn) * <f64 as Real>::sqrt(1.0 + delta(m, 1))
                        - p(-1, -m + 1, nn) * (1.0 - delta(m, 1))
                } else {
                    p(1, m + 1, nn) * (1.0 - delta(m, -1))
                        + p(-1, -m - 1, nn) * <f64 as Real>::sqrt(1.0 + delta(m, -1))
                };
                value += v * big_v;
            }
            if w != 0.0 {
                let big_w = if m > 0 {
                    p(1, m + 1, nn) + p(-1, -m - 1, nn)
                } else {
                    p(1, m - 1, nn) - p(-1, -m + 1, nn)
                };
                value += w * big_w;
            }
            block[(m + l) as usize][(nn + l) as usize] = value;
        }
    }
}

/// Turns a whole ambisonic field as it plays, for instance to follow a listener's head.
///
/// It applies a [`Rotation`] and glides to each new one.
///
/// # Examples
///
/// A source straight ahead is turned to the left:
///
/// ```
/// use tutti_buffers::{AmbisonicOrder, Block, Planes, PlanesMut};
/// use tutti_dsp_spatial::{AmbisonicRotator, Rotation};
/// use tutti_units::{ArcDegrees, Azimuth, Direction, Elevation, Samples};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let level = Rotation::new(order, at(0.0), ArcDegrees::new(0.0));
/// let mut rotator = AmbisonicRotator::new(level, Samples::new(64));
///
/// // Turn to the left at once, without the glide.
/// rotator.retarget(at(90.0), ArcDegrees::new(0.0));
/// rotator.jump_to_target();
///
/// let input = [1.0f32, 0.0, 0.0, 1.0]; // w, y, z, x: a source ahead
/// let mut output = [0.0f32; 4];
/// let mut block = Block::new(
///     Planes::new(&input, order.channels()).unwrap(),
///     PlanesMut::new(&mut output, order.channels()).unwrap(),
/// )
/// .unwrap();
/// rotator.process(&mut block).unwrap();
/// assert!((output[1] - 1.0).abs() < 1e-6 && output[3].abs() < 1e-6); // now on `y`
/// ```
///
/// # While it glides
///
/// A rotation keeps the energy of the field, but a blend of two rotations is not a rotation. So
/// while the glide is under way the energy can dip below the input's. It is the input's again
/// afterwards. Cutting the stream into blocks differently gives the same output.
#[derive(Clone, Debug)]
pub struct AmbisonicRotator {
    order: AmbisonicOrder,
    glide: Glide<{ MAX_CHANNELS * MAX_CHANNELS }>,
}

impl AmbisonicRotator {
    /// Creates a rotator resting at `rotation`, which glides to another in `steps` frames.
    ///
    /// See [`AmbisonicRotator`] for an example.
    #[must_use]
    pub fn new(rotation: Rotation, steps: Samples) -> Self {
        Self {
            order: rotation.order,
            glide: Glide::new(rotation.flat(), steps),
        }
    }

    /// Sets the rotation to glide to: front to `front`, after a `roll`, from where the glide is
    /// now.
    ///
    /// A NaN or infinite azimuth or roll is 0. This does not allocate. See [`AmbisonicRotator`] for
    /// an example.
    pub fn retarget(&mut self, front: Direction, roll: ArcDegrees) {
        self.glide
            .retarget(Rotation::new(self.order, front, roll).flat());
    }

    /// Moves the glide on by `frames` frames without processing audio, in constant time.
    ///
    /// The result is bit for bit that of processing silence. Use it when you skip silence.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::AmbisonicOrder;
    /// use tutti_dsp_spatial::{AmbisonicRotator, Rotation};
    /// use tutti_units::{ArcDegrees, Azimuth, Direction, Elevation, Samples};
    ///
    /// let order = AmbisonicOrder::new(1).unwrap();
    /// let front = Direction::new(Azimuth::new(0.0), Elevation::default());
    /// let level = Rotation::new(order, front, ArcDegrees::new(0.0));
    /// let mut rotator = AmbisonicRotator::new(level, Samples::new(64));
    /// rotator.advance(Samples::new(100_000));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.glide.advance(frames);
    }

    /// Moves to the target rotation at once.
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

    /// Rotates the input of `block` into its output, both the channels of the rotator's order.
    ///
    /// This does not allocate. See [`AmbisonicRotator`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the channels of the order. Nothing
    /// is processed then, and the glide does not move.
    pub fn process<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let channels = self.order.channels();
        block.check_channels(channels, channels)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let degrees = usize::from(self.order.get());
        self.glide.chunks(frames, |start, t, from, to| {
            let n = t.len();
            let mut sum = [F::ZERO; CHUNK];
            for degree in 0..=degrees {
                let first = degree * degree;
                for i in first..=first + 2 * degree {
                    sum[..n].fill(F::ZERO);
                    for j in first..=first + 2 * degree {
                        let k = i * MAX_CHANNELS + j;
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
            }
        });
        Ok(())
    }
}

impl StatefulProcessor for AmbisonicRotator {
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
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::jump_to_target(self);
    }
}

#[cfg(test)]
mod tests;
