//! [`AmbisonicDecoder`]: an ambisonic signal to the feeds of a speaker array.

use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{AmbisonicFormat, Block, BlockMismatch, ChannelCount, Float, MAX_CHANNELS};
use tutti_units::{Azimuth, Direction, Elevation, Latency, Tail};

use super::harmonics::Harmonics;
use super::{AmbisonicFormatError, degree_of, scale};
use crate::speaker_layout::{SpeakerLayout, unit_vector};

/// Latitudes of the virtual speakers of [`AmbisonicDecoder::allrad`]: the 4-point Gauss-Legendre rule,
/// exact for polynomials of degree 7 in the sine of the elevation.
const LATITUDES: usize = 4;

/// Bearings per latitude of the virtual speakers: 16 equal steps, exact for trigonometric polynomials
/// to degree 15 and a multiple of the 8-fold symmetry of a speaker ring.
const BEARINGS: usize = 16;

/// A decoder matrix: speaker `s` is `sum_c matrix[s][c] a_c` of the ambisonic channels `a_c`.
///
/// Both decoders are built once, on the control side, from a [`SpeakerLayout`] and a format, and the
/// matrix is fixed after that: the decode is memoryless, so any cut of the stream renders the same
/// bits and a NaN or an infinity stays in the frame that carried it.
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

    /// All-round ambisonic decoding (Zotter and Frank, "All-Round Ambisonic Panning and Decoding",
    /// JAES 60(10), 2012): the signal is decoded to a dense set of virtual speakers by the sampling
    /// rule, with the weights of a quadrature, and each virtual speaker is panned to the real ones by the
    /// layout's VBAP gains.
    ///
    /// The virtual speakers are 4 Gauss-Legendre latitudes by 16 bearings, offset by half a step from
    /// the front so none sits on a bearing of a regular ring: the quadrature is exact through the
    /// products of two harmonics of order 3, so the virtual decode is exact and every irregularity of
    /// the array is the panner's alone. A virtual speaker that no base of the layout contains (below a
    /// layout with no speaker under the listener, behind a stereo pair) is sent to the nearest
    /// speaker, so its energy is not lost.
    ///
    /// # Errors
    ///
    /// [`AmbisonicFormatError`] for a format other than ACN order with SN3D or N3D scaling.
    pub fn allrad(
        format: AmbisonicFormat,
        layout: &SpeakerLayout,
    ) -> Result<Self, AmbisonicFormatError> {
        let mut rows = alloc::vec![[0.0; MAX_CHANNELS]; layout.len()];
        for (direction, weight) in quadrature() {
            let row = virtual_row(format, direction, weight)?;
            let gains = match layout.gains(direction) {
                Ok(gains) => gains,
                Err(_) => nearest(layout, direction),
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
    pub fn speakers(&self) -> usize {
        self.rows.len()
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

/// All the gain on the speaker nearest `direction`.
fn nearest(layout: &SpeakerLayout, direction: Direction) -> crate::VbapGains {
    let p = unit_vector(direction);
    let best = layout
        .directions()
        .iter()
        .map(|&d| {
            let v = unit_vector(d);
            v[0] * p[0] + v[1] * p[1] + v[2] * p[2]
        })
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |best, (i, dot)| {
            if dot > best.1 { (i, dot) } else { best }
        })
        .0;
    crate::speaker_layout::single(layout.len(), best)
}

/// The virtual speakers of [`AmbisonicDecoder::allrad`] and their weights, which sum to 1: the product
/// rule of [`LATITUDES`] Gauss-Legendre latitudes and [`BEARINGS`] equal bearings, offset by half a
/// step from the front.
fn quadrature() -> Vec<(Direction, f64)> {
    let root = libm::sqrt(6.0 / 5.0);
    let inner = libm::sqrt(3.0 / 7.0 - 2.0 / 7.0 * root);
    let outer = libm::sqrt(3.0 / 7.0 + 2.0 / 7.0 * root);
    let heavy = (18.0 + libm::sqrt(30.0)) / 36.0;
    let light = (18.0 - libm::sqrt(30.0)) / 36.0;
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
    let sn3d = Harmonics::new(AmbisonicFormat::ambix(format.order()), direction)?;
    let mut row = [0.0; MAX_CHANNELS];
    for (acn, (r, y)) in row.iter_mut().zip(sn3d.as_slice()).enumerate() {
        let n = degree_of(acn);
        *r = weight * f64::from(2 * n + 1) * y / scale(format, n)?;
    }
    Ok(row)
}

#[cfg(test)]
mod tests;
