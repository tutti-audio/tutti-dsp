use tutti_buffers::{AmbisonicNormalization, AmbisonicOrder, AmbisonicOrdering, SoundSystem};
use tutti_dsp_fixtures::noise;

use super::*;
use crate::ambisonic::{AmbisonicEncoder, Harmonics};
use crate::direction_set::{direction_of, unit_vector};
use crate::speaker_layout::imaginary;
use tutti_dsp_fixtures::render;
use tutti_units::Elevation;
use tutti_units::Samples;

fn format(order: u8) -> AmbisonicFormat {
    AmbisonicFormat::ambix(AmbisonicOrder::new(order).unwrap())
}

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

/// The vertices of a cube, a spherical 3-design.
fn cube() -> SpeakerLayout {
    let elevation = (1.0f64 / 3.0f64.sqrt()).asin().to_degrees();
    let directions: Vec<Direction> = [45.0, 135.0, -135.0, -45.0]
        .iter()
        .flat_map(|&a| [direction(a, elevation), direction(a, -elevation)])
        .collect();
    SpeakerLayout::new(&directions).unwrap()
}

/// The vertices of an octahedron: the six directions along the axes. Its eight facets are triangles,
/// so its pairing of speakers is as symmetric as the layout (a cube's quadrilateral faces are not).
fn octahedron() -> SpeakerLayout {
    SpeakerLayout::new(&[
        direction(0.0, 0.0),
        direction(90.0, 0.0),
        direction(180.0, 0.0),
        direction(-90.0, 0.0),
        direction(0.0, 90.0),
        direction(0.0, -90.0),
    ])
    .unwrap()
}

/// The vertices of an icosahedron, a spherical 5-design: `(0, ±1, ±phi)` and its cyclic shifts.
fn icosahedron() -> SpeakerLayout {
    let phi = (1.0 + 5.0f64.sqrt()) / 2.0;
    let mut vectors = Vec::new();
    for a in [1.0, -1.0] {
        for b in [phi, -phi] {
            vectors.push([0.0, a, b]);
            vectors.push([a, b, 0.0]);
            vectors.push([b, 0.0, a]);
        }
    }
    let directions: Vec<Direction> = vectors
        .iter()
        .map(|v| {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            direction_of([v[0] / len, v[1] / len, v[2] / len])
        })
        .collect();
    SpeakerLayout::new(&directions).unwrap()
}

fn sources() -> Vec<Direction> {
    let n = noise(40, 5);
    (0..20)
        .map(|i| direction(n[2 * i] * 180.0, n[2 * i + 1] * 88.0))
        .collect()
}

/// Legendre polynomials `P_0` to `P_2` of `x`.
fn legendre(n: usize, x: f64) -> f64 {
    match n {
        0 => 1.0,
        1 => x,
        _ => (3.0 * x * x - 1.0) / 2.0,
    }
}

/// The feeds of a plane wave at `source`: a constant signal encoded and decoded, one value a speaker.
fn feeds(decoder: &AmbisonicDecoder, source: Direction) -> Vec<f64> {
    let f = decoder.format();
    let mut encoder = AmbisonicEncoder::new(f, source, Samples::new(1)).unwrap();
    let encoded = render(ChannelCount::MONO, f.channels(), &[1.0; 4], 4, |_, b| {
        encoder.process(b).unwrap()
    });
    let decoded = render(f.channels(), decoder.speakers(), &encoded, 4, |_, b| {
        decoder.process(b).unwrap()
    });
    (0..decoder.speakers().count())
        .map(|s| decoded[s * 4])
        .collect()
}

/// A plane wave decodes to `g_s = (1 / L) Σ (2n + 1) P_n(cos γ_s)`, the Legendre sum of the angle
/// between source and speaker, in SN3D and in N3D.
#[test]
fn the_sampling_decoder_gives_the_legendre_sum_of_the_angle() {
    let layout = cube();
    for (order, normalization) in [
        (1, AmbisonicNormalization::Sn3d),
        (1, AmbisonicNormalization::N3d),
    ] {
        let f = AmbisonicFormat::new(
            AmbisonicOrder::new(order).unwrap(),
            AmbisonicOrdering::Acn,
            normalization,
        )
        .unwrap();
        let decoder = AmbisonicDecoder::sampling(f, &layout).unwrap();
        for source in sources() {
            let p = unit_vector(source);
            let g = feeds(&decoder, source);
            for (s, &direction) in layout.directions().iter().enumerate() {
                let cos = dot(p, unit_vector(direction));
                let want: f64 = (0..=usize::from(order))
                    .map(|n| (2 * n + 1) as f64 * legendre(n, cos))
                    .sum::<f64>()
                    / layout.len() as f64;
                assert!((g[s] - want).abs() < 1e-12, "{normalization:?} speaker {s}");
            }
        }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// On a regular layout the gains sum to 1 and the energy vector `Σ g² u / Σ g²` points at the source
/// with length `order / (order + 1)` (Gerzon): first order on a cube (a 3-design) and second order
/// on an icosahedron (a 5-design), in both scalings.
#[test]
fn on_a_regular_layout_the_energy_vector_points_at_the_source() {
    for (order, layout) in [(1u8, cube()), (2, icosahedron())] {
        for normalization in [AmbisonicNormalization::Sn3d, AmbisonicNormalization::N3d] {
            let f = AmbisonicFormat::new(
                AmbisonicOrder::new(order).unwrap(),
                AmbisonicOrdering::Acn,
                normalization,
            )
            .unwrap();
            let decoder = AmbisonicDecoder::sampling(f, &layout).unwrap();
            for source in sources() {
                let g = feeds(&decoder, source);
                assert!(
                    (g.iter().sum::<f64>() - 1.0).abs() < 1e-12,
                    "the gains sum to one"
                );
                let power: f64 = g.iter().map(|g| g * g).sum();
                let mut energy = [0.0; 3];
                for (&g, &d) in g.iter().zip(layout.directions()) {
                    let u = unit_vector(d);
                    for (e, u) in energy.iter_mut().zip(u) {
                        *e += g * g * u / power;
                    }
                }
                let p = unit_vector(source);
                let length = dot(energy, energy).sqrt();
                let want = f64::from(order) / (f64::from(order) + 1.0);
                assert!(
                    (length - want).abs() < 1e-9,
                    "order {order}: |E| = {length}"
                );
                for (e, p) in energy.iter().zip(p) {
                    assert!(
                        (e / length - p).abs() < 1e-9,
                        "order {order} {source:?}: E points off the source"
                    );
                }
            }
        }
    }
}

/// The squares of the gains sum to `(order + 1)² / speakers` on a regular layout: the level does not
/// depend on the direction.
#[test]
fn on_a_regular_layout_the_level_does_not_depend_on_the_direction() {
    let layout = icosahedron();
    let decoder = AmbisonicDecoder::sampling(format(2), &layout).unwrap();
    for source in sources() {
        let power: f64 = feeds(&decoder, source).iter().map(|g| g * g).sum();
        assert!((power - 9.0 / 12.0).abs() < 1e-12, "{power}");
    }
}

/// The all-round decoder of a symmetric layout treats the speakers its symmetry relates alike, and a source at a speaker
/// is loudest there.
#[test]
fn allrad_on_a_symmetric_layout_treats_every_speaker_alike_and_peaks_at_a_source() {
    let layout = octahedron();
    let zeroth = AmbisonicDecoder::allrad(format(0), &layout).unwrap();
    // The quadrature has the symmetry of the vertical axis and the equator, not of the octahedron:
    // the four on the horizon are alike, and so are the two on the axis.
    for s in 1..4 {
        assert!(
            (zeroth.gain(s, 0) - zeroth.gain(0, 0)).abs() < 1e-12,
            "speaker {s}"
        );
    }
    assert!((zeroth.gain(5, 0) - zeroth.gain(4, 0)).abs() < 1e-12);
    // The virtual sources' weights sum to one and each is power-normalised over the speakers.
    assert!(zeroth.gain(0, 0) > 0.0);
    let decoder = AmbisonicDecoder::allrad(format(3), &layout).unwrap();
    for (s, &direction) in layout.directions().iter().enumerate() {
        let g = feeds(&decoder, direction);
        let loudest = g
            .iter()
            .enumerate()
            .fold(0, |m, (i, &v)| if v > g[m] { i } else { m });
        assert_eq!(loudest, s, "a source at speaker {s}");
    }
}

/// A ring of eight at the horizon and one above, with nothing below the listener, or the dome of a
/// ring of eight at the horizon, four at 40 degrees and one above.
fn ring_and_top() -> SpeakerLayout {
    let ring = (0..8).map(|k| direction(45.0 * f64::from(k), 0.0));
    SpeakerLayout::new(&ring.chain([direction(0.0, 90.0)]).collect::<Vec<_>>()).unwrap()
}

fn dome() -> SpeakerLayout {
    let ring = (0..8).map(|k| direction(45.0 * f64::from(k), 0.0));
    let raised = (0..4).map(|k| direction(45.0 + 90.0 * f64::from(k), 40.0));
    let all: Vec<Direction> = ring.chain(raised).chain([direction(0.0, 90.0)]).collect();
    SpeakerLayout::new(&all).unwrap()
}

/// The energy vector `Σ g² u / Σ g²` of the feeds `g` of speakers in `layout`, with the power `Σ g²`.
fn energy_vector(layout: &SpeakerLayout, g: &[f64]) -> ([f64; 3], f64) {
    let power: f64 = g.iter().map(|g| g * g).sum();
    let mut energy = [0.0; 3];
    for (&g, &d) in g.iter().zip(layout.directions()) {
        for (e, u) in energy.iter_mut().zip(unit_vector(d)) {
            *e += g * g * u / power;
        }
    }
    (energy, power)
}

/// A layout that already surrounds the listener needs no imaginary speaker; a ring and a top, open
/// below, is closed by one at the nadir (the paper's example of an imaginary speaker), and a pair is
/// closed by speakers of its own plane.
#[test]
fn the_triangulation_is_closed_by_imaginary_speakers_only_where_it_is_open() {
    let probes: Vec<Direction> = reference_quadrature().iter().map(|&(d, _)| d).collect();
    for closed in [cube(), octahedron(), icosahedron()] {
        assert!(imaginary(&closed, &probes).is_empty());
    }
    // A ring on one plane covers every direction by its projection on the plane.
    let ring: Vec<Direction> = (0..8)
        .map(|k| direction(45.0 * f64::from(k), 0.0))
        .collect();
    assert!(imaginary(&SpeakerLayout::new(&ring).unwrap(), &probes).is_empty());

    for open in [ring_and_top(), dome()] {
        let added = imaginary(&open, &probes);
        assert_eq!(added.len(), 1);
        let v = unit_vector(added[0]);
        assert!(dot(v, [0.0, 0.0, -1.0]) > 1.0 - 1e-12, "the nadir: {v:?}");
    }

    // A standard layout with height and nothing below: closed by one speaker, under the listener.
    let surround = SpeakerLayout::try_from(SoundSystem::Surround514).unwrap();
    let added = imaginary(&surround, &probes);
    assert_eq!(added.len(), 1);
    assert!(unit_vector(added[0])[2] < -0.99, "{added:?}");

    let stereo = SpeakerLayout::new(&[direction(30.0, 0.0), direction(-30.0, 0.0)]).unwrap();
    let added = imaginary(&stereo, &probes);
    assert!(!added.is_empty());
    assert!(added.iter().all(|d| unit_vector(*d)[2].abs() < 1e-12));
    let all: Vec<Direction> = stereo.directions().iter().chain(&added).copied().collect();
    let closed = SpeakerLayout::new(&all).unwrap();
    assert!(probes.iter().all(|&d| closed.can_cover(d)));
}

/// The 4 x 16 product rule of the decoder, derived here and not read from it: the Gauss-Legendre
/// nodes are the roots of `P4(x) = (35 x^4 - 30 x^2 + 3) / 8` by Newton's method and the weights are
/// `2 / ((1 - x^2) P4'(x)^2)`, which sum to 2; the bearings are 16 equal steps offset by half a step.
/// Each point's weight is its share of the sphere, so they sum to 1.
fn reference_quadrature() -> Vec<(Direction, f64)> {
    let p = |x: f64| (35.0 * x.powi(4) - 30.0 * x * x + 3.0) / 8.0;
    let dp = |x: f64| (140.0 * x.powi(3) - 60.0 * x) / 8.0;
    let mut points = Vec::new();
    for i in (1..=4).rev() {
        let mut x = (core::f64::consts::PI * (f64::from(i) - 0.25) / 4.5).cos();
        for _ in 0..50 {
            x -= p(x) / dp(x);
        }
        let weight = 2.0 / ((1.0 - x * x) * dp(x) * dp(x));
        for k in 0..16 {
            let azimuth = (f64::from(k) + 0.5) * 360.0 / 16.0;
            points.push((
                Direction::new(
                    Azimuth::new(azimuth).wrap(),
                    Elevation::new(x.asin().to_degrees()).unwrap(),
                ),
                weight / 2.0 / 16.0,
            ));
        }
    }
    points
}

/// The rule's own figures: its weights sum to 1 over the sphere, and it integrates the products of two
/// harmonics of order 3 exactly, `sum w Y_i Y_j = delta_ij / (2 n + 1)` in SN3D (the mean of `Y_i Y_j`
/// over the sphere, from the AmbiX normalisation), and the decoder's virtual speakers are its points.
#[test]
fn the_quadrature_integrates_the_products_of_harmonics_of_order_three_exactly() {
    for rule in [quadrature(), reference_quadrature()] {
        let total: f64 = rule.iter().map(|&(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-14, "weights sum to {total}");
        let harmonics: Vec<_> = rule
            .iter()
            .map(|&(d, _)| Harmonics::new(format(3), d).unwrap())
            .collect();
        for i in 0..16 {
            for j in 0..16 {
                let product: f64 = rule
                    .iter()
                    .zip(&harmonics)
                    .map(|(&(_, w), y)| w * y.as_slice()[i] * y.as_slice()[j])
                    .sum();
                let want = if i == j {
                    1.0 / f64::from(2 * degree_of(i) + 1)
                } else {
                    0.0
                };
                assert!((product - want).abs() < 1e-13, "({i}, {j}): {product}");
            }
        }
    }
    // The decoder's virtual speakers are the reference's: the same directions and weights.
    let (mine, reference) = (quadrature(), reference_quadrature());
    assert_eq!(mine.len(), reference.len());
    for ((a, wa), (b, wb)) in mine.iter().zip(&reference) {
        assert!((wa - wb).abs() < 1e-14);
        let (u, v) = (unit_vector(*a), unit_vector(*b));
        assert!(dot(u, v) > 1.0 - 1e-12, "{a:?} against {b:?}");
    }
}

/// The decoder of an open layout is the sampling rule over the quadrature's virtual speakers, panned by
/// the VBAP gains over the real speakers and an imaginary one at the nadir, whose gains are dropped:
/// each row is `Σ_q w_q g_q,s (2n + 1) Y(q) / scale` by the definition.
#[test]
fn the_rows_of_an_open_layout_are_the_virtual_decode_panned_with_the_imaginary_gains_dropped() {
    let real = ring_and_top();
    let nadir = direction(0.0, -90.0);
    let all: Vec<Direction> = real.directions().iter().copied().chain([nadir]).collect();
    let augmented = SpeakerLayout::new(&all).unwrap();
    let decoder = AmbisonicDecoder::allrad(format(3), &real).unwrap();
    assert_eq!(decoder.speakers(), ChannelCount::clamped(real.len()));
    for (s, _) in real.directions().iter().enumerate() {
        for c in 0..16 {
            let n = f64::from(degree_of(c));
            let want: f64 = reference_quadrature()
                .into_iter()
                .map(|(q, w)| {
                    let y = Harmonics::new(format(3), q).unwrap();
                    augmented.gains(q).as_slice()[s] * w * (2.0 * n + 1.0) * y.as_slice()[c]
                })
                .sum();
            assert!(
                (decoder.gain(s, c) - want).abs() < 1e-12,
                "speaker {s} channel {c}"
            );
        }
    }
}

/// A field where there are speakers is decoded with a level that holds and an energy vector that points
/// at it; a field where there is none is not moved to the nearest speaker, its energy is the imaginary
/// speaker's and is dropped, so the level falls as the source goes under the horizon and is nearly
/// nothing at the nadir.
#[test]
fn an_open_layout_decodes_a_covered_source_in_place_and_drops_what_has_no_speaker() {
    let layout = dome();
    let decoder = AmbisonicDecoder::allrad(format(3), &layout).unwrap();
    let measure = |elevation: f64, azimuth: f64| {
        let source = direction(azimuth, elevation);
        let (energy, power) = energy_vector(&layout, &feeds(&decoder, source));
        let length = dot(energy, energy).sqrt();
        let angle = (dot(energy, unit_vector(source)) / length)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        (power, angle)
    };
    // The power of the feeds of a regular layout at order 3 is `(order + 1)^2 / speakers`, 16 / 13 here
    // (see `on_a_regular_layout_the_level_does_not_depend_on_the_direction`); the imaginary speaker
    // only takes energy away, so over the covered half the level is below that and, with the dome's
    // gaps, within 3 dB of it.
    let mean = 16.0 / 13.0;
    for elevation in [0.0, 10.0, 30.0, 60.0, 90.0] {
        for azimuth in [0.0, 22.5, 50.0, 100.0] {
            let (power, angle) = measure(elevation, azimuth);
            assert!(
                power > 0.5 * mean && power < 1.0 * mean,
                "{elevation} {azimuth}: {power}"
            );
            assert!(
                angle < 12.0,
                "{elevation} {azimuth}: the energy vector is {angle} degrees off"
            );
        }
    }
    // Below the horizon the field has no speaker: the level falls with the depth, to almost nothing.
    let levels: Vec<f64> = [0.0, -20.0, -45.0, -90.0]
        .iter()
        .map(|&el| measure(el, 0.0).0)
        .collect();
    assert!(levels.windows(2).all(|w| w[1] < w[0]), "{levels:?}");
    assert!(levels[3] < 0.05 * levels[0], "{levels:?}");
}

/// The mirror of a layout is the mirror of its decoder: a stereo pair, whose behind is closed by
/// imaginary speakers, decodes left and right alike but for the sign of the side channel.
#[test]
fn a_stereo_pair_decodes_symmetrically_with_the_imaginary_speakers_dropped() {
    let stereo = SpeakerLayout::new(&[direction(30.0, 0.0), direction(-30.0, 0.0)]).unwrap();
    let decoder = AmbisonicDecoder::allrad(format(1), &stereo).unwrap();
    assert_eq!(decoder.speakers(), ChannelCount::STEREO);
    // ACN order 1: W, Y, Z, X. Mirroring across the front axis flips Y.
    for (c, sign) in [(0, 1.0), (1, -1.0), (2, 1.0), (3, 1.0)] {
        assert!(
            (decoder.gain(0, c) - sign * decoder.gain(1, c)).abs() < 1e-12,
            "channel {c}"
        );
    }
    // The front is where the pair is: a source ahead is louder than one behind, which is dropped.
    let ahead: f64 = feeds(&decoder, direction(0.0, 0.0))
        .iter()
        .map(|g| g * g)
        .sum();
    let behind: f64 = feeds(&decoder, direction(180.0, 0.0))
        .iter()
        .map(|g| g * g)
        .sum();
    assert!(behind < 0.5 * ahead, "{behind} against {ahead}");
}

/// The formats the coders do not take are refused, and a block of another shape is.
#[test]
fn another_format_or_block_is_refused() {
    let order = AmbisonicOrder::new(1).unwrap();
    assert!(AmbisonicDecoder::sampling(AmbisonicFormat::fuma(order).unwrap(), &cube()).is_err());
    assert!(AmbisonicDecoder::allrad(AmbisonicFormat::fuma(order).unwrap(), &cube()).is_err());
    let decoder = AmbisonicDecoder::sampling(format(1), &cube()).unwrap();
    let input = [0.0f64; 4];
    let mut output = [0.0f64; 4];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&input, order.channels()).unwrap(),
        tutti_buffers::PlanesMut::new(&mut output, order.channels()).unwrap(),
    )
    .unwrap();
    assert!(decoder.process(&mut block).is_err());
}
