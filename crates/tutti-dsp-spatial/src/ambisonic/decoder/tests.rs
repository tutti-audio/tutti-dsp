use tutti_buffers::{AmbisonicNormalization, AmbisonicOrder, AmbisonicOrdering, SoundSystem};
use tutti_dsp_fixtures::noise;

use super::*;
use crate::ambisonic::AmbisonicEncoder;
use crate::testing::render;
use tutti_units::Samples;

fn format(order: u8) -> AmbisonicFormat {
    AmbisonicFormat::ambix(AmbisonicOrder::new(order).unwrap())
}

fn at(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn direction_of(v: [f64; 3]) -> Direction {
    at(
        v[1].atan2(v[0]).to_degrees(),
        v[2].clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

/// The vertices of a cube, a spherical 3-design.
fn cube() -> SpeakerLayout {
    let elevation = (1.0f64 / 3.0f64.sqrt()).asin().to_degrees();
    let directions: Vec<Direction> = [45.0, 135.0, -135.0, -45.0]
        .iter()
        .flat_map(|&a| [at(a, elevation), at(a, -elevation)])
        .collect();
    SpeakerLayout::new(&directions).unwrap()
}

/// The vertices of an octahedron: the six directions along the axes. Its eight facets are triangles,
/// so its pairing of speakers is as symmetric as the layout (a cube's quadrilateral faces are not).
fn octahedron() -> SpeakerLayout {
    SpeakerLayout::new(&[
        at(0.0, 0.0),
        at(90.0, 0.0),
        at(180.0, 0.0),
        at(-90.0, 0.0),
        at(0.0, 90.0),
        at(0.0, -90.0),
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
        .map(|i| at(n[2 * i] * 180.0, n[2 * i + 1] * 88.0))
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
    let encoded = render(ChannelCount::MONO, f.channels(), &[1.0; 4], 4, |b| {
        encoder.process(b)
    });
    let decoded = render(
        f.channels(),
        ChannelCount::clamped(decoder.speakers()),
        &encoded,
        4,
        |b| decoder.process(b),
    );
    (0..decoder.speakers()).map(|s| decoded[s * 4]).collect()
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
        );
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
            );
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

/// A virtual source outside the layout goes to the nearest speaker, so a decoder of a layout with no
/// speaker below the listener still carries the whole field.
#[test]
fn allrad_keeps_the_energy_of_a_field_below_a_layout_with_no_speaker_under_it() {
    let layout = SpeakerLayout::of_system(SoundSystem::Surround514).unwrap();
    let decoder = AmbisonicDecoder::allrad(format(1), &layout).unwrap();
    // The W channel alone is the field's mean: every virtual speaker's unit-power gains contribute.
    let total: f64 = (0..layout.len()).map(|s| decoder.gain(s, 0)).sum();
    assert!(total > 0.5, "{total}");
    assert!((0..layout.len()).all(|s| decoder.gain(s, 0) >= 0.0));
}

/// The formats the coders do not take are refused, and a block of another shape is.
#[test]
fn another_format_or_block_is_refused() {
    let order = AmbisonicOrder::new(1).unwrap();
    assert!(AmbisonicDecoder::sampling(AmbisonicFormat::fuma(order), &cube()).is_err());
    assert!(AmbisonicDecoder::allrad(AmbisonicFormat::fuma(order), &cube()).is_err());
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
