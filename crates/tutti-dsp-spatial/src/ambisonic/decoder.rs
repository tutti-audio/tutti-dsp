use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{AmbisonicFormat, Block, BlockMismatch, ChannelCount, Float, MAX_CHANNELS};
use tutti_units::{Azimuth, Direction, Latency, Real, Tail};

use super::harmonics::sn3d;
use super::{AmbisonicFormatError, degree_of, scale};
use crate::direction_set::elevation_of;
use crate::speaker_layout::SpeakerLayout;

/// Latitudes of the virtual speakers of [`AmbisonicDecoder::allrad`]: the 4-point Gauss-Legendre
/// rule, exact for polynomials of degree 7 in the sine of the elevation.
const LATITUDES: usize = 4;

/// Bearings per latitude of the virtual speakers: 16 equal steps, exact for trigonometric
/// polynomials to degree 15 and a multiple of the 8-fold symmetry of a speaker ring.
const BEARINGS: usize = 16;

/// Turns an ambisonic field into speaker signals.
///
/// Build it from the field's format and your [`SpeakerLayout`]. There are two ways:
///
/// - [`allrad`](Self::allrad) suits any layout, including an uneven one.
/// - [`sampling`](Self::sampling) is simpler, and good when the speakers are evenly spaced.
///
/// The decoder is a fixed table of gains, so it keeps nothing between frames.
///
/// # Examples
///
/// Eight speakers at the corners of a cube. A sound from the direction of the first speaker is
/// loudest there:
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
/// // The gain of speaker 0 on channel `w` is 1/8: the field is shared among eight.
/// assert!((decoder.gain(0, 0) - 0.125).abs() < 1e-12);
///
/// // One frame of a sound from the first speaker's direction.
/// let field: Vec<f64> = Harmonics::new(format, cube[0]).unwrap().as_slice().to_vec();
/// let mut speakers = [0.0f64; 8];
/// let mut block = Block::new(
///     Planes::new(&field, format.channels()).unwrap(),
///     PlanesMut::new(&mut speakers, ChannelCount::clamped(8)).unwrap(),
/// )
/// .unwrap();
/// decoder.process(&mut block).unwrap();
/// let loudest = (0..8).max_by(|&a, &b| speakers[a].total_cmp(&speakers[b])).unwrap();
/// assert_eq!(loudest, 0);
/// ```
///
/// Speaker `s` is the sum over ambisonic channels `c` of `matrix[s][c] a_c`. A NaN or an infinity
/// stays in its own frame.
#[derive(Clone, Debug, PartialEq)]
pub struct AmbisonicDecoder {
    format: AmbisonicFormat,
    /// One row per speaker, `(order + 1)^2` columns used.
    rows: Box<[[f64; MAX_CHANNELS]]>,
}

impl AmbisonicDecoder {
    /// Creates the *sampling* decoder: each speaker listens in its own direction.
    ///
    /// It works well when the speakers are evenly spaced, such as the corners of a cube. An uneven
    /// layout decodes with a level and width that change with direction; use
    /// [`allrad`](Self::allrad) for those. This allocates. See [`AmbisonicDecoder`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`AmbisonicFormatError`] for a format other than ACN with SN3D or N3D.
    ///
    /// # Algorithm
    ///
    /// Speaker `s` takes `(2n + 1) Y(n, m)(direction s) / (speakers · scale)` of channel `(n, m)`,
    /// where `Y` is the SN3D harmonic and `scale` the format's factor over SN3D in degree `n`.
    ///
    /// A plane wave then decodes to `g_s = (1 / speakers) Σ_n (2n + 1) P_n(cos γ_s)`, with `γ_s`
    /// the angle between source and speaker and `P_n` the Legendre polynomial. If the speakers form
    /// a spherical `(2 order + 1)`-design (a cube's corners for order 1, an icosahedron's for order
    /// 2), the gains sum to 1. The *energy vector* `Σ g² u / Σ g²` (`u` the speaker's unit vector)
    /// then points at the source with length `order / (order + 1)` (Gerzon).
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

    /// Creates the *all-round* decoder (AllRAD), which works for any layout.
    ///
    /// It first decodes to many imagined *virtual speakers* all round, then pans each of those to
    /// your speakers as [`SpeakerLayout`] does. This allocates. See [`AmbisonicDecoder`] for a
    /// decoder's use.
    ///
    /// # Errors
    ///
    /// Returns [`AmbisonicFormatError`] for a format other than ACN with SN3D or N3D.
    ///
    /// # Examples
    ///
    /// A first-order field decoded to 5.1. A sound from the front reaches left and right alike, and
    /// the front speakers more than the surrounds:
    ///
    /// ```
    /// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, ChannelCount, SoundSystem};
    /// use tutti_dsp_spatial::{AmbisonicDecoder, Harmonics, SpeakerLayout};
    /// use tutti_units::{Azimuth, Direction, Elevation};
    ///
    /// let format = AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap());
    /// let five = SpeakerLayout::try_from(SoundSystem::Surround51).unwrap();
    /// let decoder = AmbisonicDecoder::allrad(format, &five).unwrap();
    /// assert_eq!(decoder.speakers(), ChannelCount::clamped(5)); // no signal for the LFE
    ///
    /// let ahead = Direction::new(Azimuth::new(0.0), Elevation::default());
    /// let wave = Harmonics::new(format, ahead).unwrap();
    /// let level = |speaker| {
    ///     (0..4).map(|c| decoder.gain(speaker, c) * wave.as_slice()[c]).sum::<f64>()
    /// };
    /// // The speakers are L, R, C, Ls, Rs.
    /// assert!((level(0) - level(1)).abs() < 1e-12);
    /// assert!(level(2) > level(3) && level(0) > level(3));
    /// ```
    ///
    /// # Layouts with gaps
    ///
    /// A layout that does not surround the listener, such as a ring and a top with nothing below,
    /// leaves virtual speakers that no pair or triplet covers. *Imaginary speakers* close it, and
    /// their signals are dropped: energy where no speaker is goes nowhere, and is not moved to the
    /// nearest one. A layout of the most speakers has no room for them, and drops such a virtual
    /// speaker likewise. [`SpeakerLayout::mdap_gains`] closes its layout the same way.
    ///
    /// An imaginary speaker is added at the candidate farthest from the speakers so far: straight
    /// up or down, a horizon axis or a cube's diagonal (for a flat layout, a direction in its
    /// plane).
    ///
    /// # Background
    ///
    /// Zotter and Frank, "All-Round Ambisonic Panning and Decoding", JAES 60(10), 2012. The virtual
    /// speakers are 4 Gauss-Legendre latitudes by 16 bearings, offset half a step from the front,
    /// with weights exact through products of two order-3 harmonics. Zotter, Riedel and Frank,
    /// "All-Round Ambisonic Decoding: Spread and Correlation", DAGA 2022, describe imaginary
    /// speakers at the top and bottom of a flat layout and discard their signals.
    pub fn allrad(
        format: AmbisonicFormat,
        layout: &SpeakerLayout,
    ) -> Result<Self, AmbisonicFormatError> {
        let virtual_speakers = quadrature();
        let probes: Vec<Direction> = virtual_speakers.iter().map(|&(d, _)| d).collect();
        let closed = layout.closed_over(&probes);
        let mut rows = alloc::vec![[0.0; MAX_CHANNELS]; layout.len()];
        for (direction, weight) in virtual_speakers {
            let row = virtual_row(format, direction, weight)?;
            // The imaginary speakers come after the real ones: their gains are the ones `zip` leaves.
            let Some(gains) = closed.covered_gains(direction) else {
                continue;
            };
            for (out, &g) in rows.iter_mut().zip(&gains) {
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

    /// Returns the format it decodes.
    #[must_use]
    pub fn format(&self) -> AmbisonicFormat {
        self.format
    }

    /// Returns the number of speakers.
    #[must_use]
    pub fn speakers(&self) -> ChannelCount {
        ChannelCount::clamped(self.rows.len())
    }

    /// Returns the gain of ambisonic channel `channel` in `speaker`'s signal, or 0 outside the
    /// table.
    ///
    /// See [`AmbisonicDecoder`] for an example.
    #[must_use]
    pub fn gain(&self, speaker: usize, channel: usize) -> f64 {
        if channel >= self.format.channels().count() {
            return 0.0;
        }
        self.rows.get(speaker).map_or(0.0, |row| row[channel])
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: not at all.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::None
    }

    /// Decodes the input of `block` (the format's channels) into its output (one channel per
    /// speaker).
    ///
    /// This does not allocate. See [`AmbisonicDecoder`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input is not the format's channels or the output not the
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

/// The virtual speakers of [`AmbisonicDecoder::allrad`] and their weights, which sum to 1: the
/// product rule of [`LATITUDES`] Gauss-Legendre latitudes and [`BEARINGS`] equal bearings, offset
/// by half a step from the front.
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
        let elevation = elevation_of(z);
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
