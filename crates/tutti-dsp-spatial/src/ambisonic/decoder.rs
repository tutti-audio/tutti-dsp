//! [`AmbisonicDecoder`]: an ambisonic signal to the feeds of a speaker array.

use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{AmbisonicFormat, Block, BlockMismatch, ChannelCount, Float, MAX_CHANNELS};
use tutti_units::{Azimuth, Direction, Elevation, Latency, Real, Tail};

use super::harmonics::sn3d;
use super::{AmbisonicFormatError, degree_of, scale};
use crate::direction_set::unit_vector;
use crate::speaker_layout::SpeakerLayout;

/// Latitudes of the virtual speakers of [`AmbisonicDecoder::allrad`]: the 4-point Gauss-Legendre rule,
/// exact for polynomials of degree 7 in the sine of the elevation.
const LATITUDES: usize = 4;

/// Bearings per latitude of the virtual speakers: 16 equal steps, exact for trigonometric polynomials
/// to degree 15 and a multiple of the 8-fold symmetry of a speaker ring.
const BEARINGS: usize = 16;

/// Decodes an ambisonic signal to the speakers of a [`SpeakerLayout`]. There are two constructors,
/// [`sampling`](Self::sampling) and [`allrad`](Self::allrad); each builds a fixed matrix before audio
/// processing starts, so decoding is memoryless: speaker `s` is the sum over ambisonic channels `c`
/// of `matrix[s][c] a_c`. Any cut of the stream renders the same bits and a NaN or an infinity stays
/// in the frame that carried it.
///
/// # Examples
///
/// A first-order sampling decoder on the vertices of a cube: a source at the front of the cube's
/// vertices nearest it gets the largest gain.
///
/// ```
/// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{AmbisonicDecoder, Harmonics, SpeakerLayout};
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// let at = |azimuth: f64, elevation: f64| {
///     Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
/// };
/// let up = (1.0f64 / 3.0f64.sqrt()).asin().to_degrees();
/// let cube: Vec<Direction> = [45.0, 135.0, -135.0, -45.0]
///     .iter()
///     .flat_map(|&a| [at(a, up), at(a, -up)])
///     .collect();
/// let layout = SpeakerLayout::new(&cube).unwrap();
/// let format = AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap());
/// let decoder = AmbisonicDecoder::sampling(format, &layout).unwrap();
///
/// // One frame of a plane wave from the first speaker's direction.
/// let wave = Harmonics::new(format, cube[0]).unwrap();
/// let field: Vec<f64> = wave.as_slice().to_vec();
/// let mut feeds = [0.0f64; 8];
/// let mut block = Block::new(
///     Planes::new(&field, format.channels()).unwrap(),
///     PlanesMut::new(&mut feeds, ChannelCount::clamped(8)).unwrap(),
/// )
/// .unwrap();
/// decoder.process(&mut block).unwrap();
/// let loudest = (0..8).max_by(|&a, &b| feeds[a].total_cmp(&feeds[b])).unwrap();
/// assert_eq!(loudest, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AmbisonicDecoder {
    format: AmbisonicFormat,
    /// One row per speaker, `(order + 1)^2` columns used.
    rows: Box<[[f64; MAX_CHANNELS]]>,
}

impl AmbisonicDecoder {
    /// The sampling decoder: speaker `s` takes `(2n + 1) Y(n, m)(direction s) / (speakers scale)` of
    /// channel `(n, m)`, with `Y` SN3D and `scale` the format's factor over SN3D in degree `n`: the
    /// harmonics sampled at the speaker, weighted by the degree.
    ///
    /// A plane wave decodes to `g_s = (1 / speakers) sum_n (2n + 1) P_n(cos γ_s)` with `γ_s` the
    /// angle between the source and speaker `s` and `P_n` the Legendre polynomial. For a layout
    /// whose speakers form a spherical `2 order + 1`-design (the vertices of a cube are a 3-design,
    /// of an icosahedron a 5-design) the gains sum to 1 and the *energy vector* of the speaker feeds,
    /// `Σ g² u / Σ g²` with `u` a speaker's unit vector, points at the source with length
    /// `order / (order + 1)` (Gerzon). A layout that is not regular decodes with a level and a width that
    /// depend on the direction: [`allrad`](Self::allrad) is the decoder for those.
    ///
    /// # Errors
    ///
    /// [`AmbisonicFormatError`] for a format other than ACN order with SN3D or N3D scaling.
    pub fn sampling(
        format: AmbisonicFormat,
        layout: &SpeakerLayout,
    ) -> Result<Self, AmbisonicFormatError> {
        let weight = 1.0 / layout.len() as f64;
        let rows = layout
            .directions()
            .iter()
            .map(|&d| virtual_row(format, d, weight))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            format,
            rows: rows.into_boxed_slice(),
        })
    }

    /// All-round ambisonic decoding, after Zotter and Frank, "All-Round Ambisonic Panning and
    /// Decoding", JAES 60(10), 2012: the signal is decoded to a dense set of virtual speakers by the sampling rule, with the weights
    /// of a quadrature, and each virtual speaker is panned to the speakers by the layout's VBAP gains.
    ///
    /// The virtual speakers are 4 Gauss-Legendre latitudes by 16 bearings, offset by half a step from
    /// the front so none sits on a bearing of a regular ring: the quadrature is exact through the
    /// products of two harmonics of order 3, so the virtual decode is exact and every irregularity of
    /// the array is the panner's alone.
    ///
    /// **Imaginary speakers.** A layout whose speakers do not surround the listener (a ring and a top
    /// with nothing below, a stereo pair) has virtual speakers that no pair or triplet contains. The
    /// triangulation is closed by imaginary speakers, which Zotter, Riedel and Frank ("All-Round
    /// Ambisonic Decoding: Spread and Correlation", DAGA 2022) describe at the zenith and nadir of a
    /// horizontal layout and whose signals they say to discard. Here, while some virtual speaker is
    /// uncovered, one is added at the
    /// candidate direction farthest from the speakers so far (a zenith, a nadir or a horizon axis, or
    /// a cube's diagonal; for a layout on one plane, a direction of that plane). The virtual
    /// speakers are panned over the real and imaginary speakers together and the imaginary speakers'
    /// gains are dropped: the energy a field has where no speaker is goes nowhere, it is not moved to
    /// the nearest speaker. A layout of the most speakers a layout holds has no room for an imaginary one,
    /// and a virtual speaker it does not contain is dropped likewise.
    ///
    /// # Errors
    ///
    /// [`AmbisonicFormatError`] for a format other than ACN order with SN3D or N3D scaling.
    pub fn allrad(
        format: AmbisonicFormat,
        layout: &SpeakerLayout,
    ) -> Result<Self, AmbisonicFormatError> {
        let virtual_speakers = quadrature();
        let imaginary = imaginary(layout, &virtual_speakers);
        let closed = if imaginary.is_empty() {
            layout.clone()
        } else {
            let all: Vec<Direction> = layout
                .directions()
                .iter()
                .chain(&imaginary)
                .copied()
                .collect();
            SpeakerLayout::new(&all).unwrap_or_else(|_| layout.clone())
        };
        let mut rows = alloc::vec![[0.0; MAX_CHANNELS]; layout.len()];
        for (direction, weight) in virtual_speakers {
            let row = virtual_row(format, direction, weight)?;
            // The imaginary speakers come after the real ones: their gains are the ones `zip` leaves.
            let Ok(gains) = closed.gains(direction) else {
                continue;
            };
            for (out, &g) in rows.iter_mut().zip(gains.as_slice()) {
                for (o, v) in out.iter_mut().zip(&row) {
                    *o += g * v;
                }
            }
        }
        Ok(Self {
            format,
            rows: rows.into_boxed_slice(),
        })
    }

    /// The format it decodes.
    #[must_use]
    pub fn format(&self) -> AmbisonicFormat {
        self.format
    }

    /// The number of speakers.
    #[must_use]
    pub fn speakers(&self) -> ChannelCount {
        ChannelCount::clamped(self.rows.len())
    }

    /// Speaker `speaker`'s gain on ambisonic channel `channel` (ACN), or zero outside the matrix.
    #[must_use]
    pub fn gain(&self, speaker: usize, channel: usize) -> f64 {
        if channel >= self.format.channels().count() {
            return 0.0;
        }
        self.rows.get(speaker).map_or(0.0, |row| row[channel])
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

    /// Decodes the block's input (the channels of the format) into its output (one channel per
    /// speaker). No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input is not the format's channels or its output not the
    /// speakers. Nothing is processed then.
    pub fn process<F: Float>(&self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let inputs = self.format.channels();
        block.check_channels(inputs, ChannelCount::clamped(self.rows.len()))?;
        let (input, mut output) = block.split();
        for (row, y) in self.rows.iter().zip(output.iter_mut()) {
            y.fill(F::ZERO);
            for (c, &g) in row.iter().enumerate().take(inputs.count()) {
                let g = F::from_design(g);
                for (y, &x) in y.iter_mut().zip(input.plane(c)) {
                    *y += g * x;
                }
            }
        }
        Ok(())
    }
}

/// The most imaginary speakers that close a layout: a zenith, a nadir and two more is more than any
/// layout needs.
const MAX_IMAGINARY: usize = 4;

/// The direction of a vector.
fn direction_of(v: [f64; 3]) -> Direction {
    Direction::new(
        Azimuth::new(<f64 as Real>::atan2(v[1], v[0]).to_degrees()),
        Elevation::clamped(libm::asin(v[2].clamp(-1.0, 1.0)).to_degrees()),
    )
}

/// The directions an imaginary speaker may take: the six axes (zenith, nadir, then the horizon's
/// four) and the eight diagonals of a cube; for a layout on one plane, twelve directions of the plane
/// 30 degrees apart.
fn candidates(layout: &SpeakerLayout) -> Vec<Direction> {
    if let Some([e1, e2]) = layout.plane() {
        return (0..12)
            .map(|k| {
                let angle = f64::from(k) * core::f64::consts::TAU / 12.0;
                let (s, c) = (<f64 as Real>::sin(angle), <f64 as Real>::cos(angle));
                direction_of([
                    c * e1[0] + s * e2[0],
                    c * e1[1] + s * e2[1],
                    c * e1[2] + s * e2[2],
                ])
            })
            .collect();
    }
    let mut vectors = alloc::vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let diagonal = 1.0 / <f64 as Real>::sqrt(3.0);
    for z in [diagonal, -diagonal] {
        for x in [diagonal, -diagonal] {
            for y in [diagonal, -diagonal] {
                vectors.push([x, y, z]);
            }
        }
    }
    vectors.into_iter().map(direction_of).collect()
}

/// The imaginary speakers that close `layout`'s triangulation over the virtual speakers: none when
/// every virtual speaker lies in a pair or triplet; otherwise, one at a time, the candidate farthest
/// from the speakers so far (the least cosine to the nearest), until all are covered, [`MAX_IMAGINARY`]
/// are in, or the layout is as wide as [`MAX_CHANNELS`].
fn imaginary(layout: &SpeakerLayout, virtual_speakers: &[(Direction, f64)]) -> Vec<Direction> {
    let covered = |layout: &SpeakerLayout| {
        virtual_speakers
            .iter()
            .all(|&(direction, _)| layout.gains(direction).is_ok())
    };
    let candidates = candidates(layout);
    let mut closed = layout.clone();
    let mut added = Vec::new();
    while !covered(&closed) && added.len() < MAX_IMAGINARY {
        let nearest = |candidate: &Direction| {
            let c = unit_vector(*candidate);
            closed
                .directions()
                .iter()
                .map(|&d| {
                    let v = unit_vector(d);
                    v[0] * c[0] + v[1] * c[1] + v[2] * c[2]
                })
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let Some(farthest) = candidates
            .iter()
            .min_by(|a, b| nearest(a).total_cmp(&nearest(b)))
            .copied()
        else {
            break;
        };
        let all: Vec<Direction> = closed
            .directions()
            .iter()
            .copied()
            .chain([farthest])
            .collect();
        match SpeakerLayout::new(&all) {
            Ok(wider) => closed = wider,
            Err(_) => break,
        }
        added.push(farthest);
    }
    added
}

/// The virtual speakers of [`AmbisonicDecoder::allrad`] and their weights, which sum to 1: the product
/// rule of [`LATITUDES`] Gauss-Legendre latitudes and [`BEARINGS`] equal bearings, offset by half a
/// step from the front.
fn quadrature() -> Vec<(Direction, f64)> {
    let root = <f64 as Real>::sqrt(6.0 / 5.0);
    let inner = <f64 as Real>::sqrt(3.0 / 7.0 - 2.0 / 7.0 * root);
    let outer = <f64 as Real>::sqrt(3.0 / 7.0 + 2.0 / 7.0 * root);
    let heavy = (18.0 + <f64 as Real>::sqrt(30.0)) / 36.0;
    let light = (18.0 - <f64 as Real>::sqrt(30.0)) / 36.0;
    let latitudes: [(f64, f64); LATITUDES] = [
        (-outer, light),
        (-inner, heavy),
        (inner, heavy),
        (outer, light),
    ];
    let mut points = Vec::with_capacity(LATITUDES * BEARINGS);
    for (z, rule) in latitudes {
        let elevation = Elevation::clamped(libm::asin(z).to_degrees());
        // Gauss-Legendre weights sum to 2 over `z` in -1..=1, the sphere's measure.
        let weight = rule / 2.0 / BEARINGS as f64;
        for k in 0..BEARINGS {
            let azimuth = Azimuth::new((k as f64 + 0.5) * 360.0 / BEARINGS as f64).wrap();
            points.push((Direction::new(azimuth, elevation), weight));
        }
    }
    points
}

/// One decoded direction's row: `weight (2n + 1) Y(n, m)(direction) / scale` per channel, where `Y`
/// is SN3D and `scale` the format's factor over it.
fn virtual_row(
    format: AmbisonicFormat,
    direction: Direction,
    weight: f64,
) -> Result<[f64; MAX_CHANNELS], AmbisonicFormatError> {
    let harmonics = sn3d(format.order().get(), direction);
    let mut row = [0.0; MAX_CHANNELS];
    for (acn, (r, y)) in row
        .iter_mut()
        .zip(&harmonics)
        .enumerate()
        .take(format.channels().count())
    {
        let n = degree_of(acn);
        *r = weight * f64::from(2 * n + 1) * y / scale(format, n)?;
    }
    Ok(row)
}

#[cfg(test)]
mod tests;
