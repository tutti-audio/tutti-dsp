use tutti_units::{Azimuth, Elevation};

use super::*;
use crate::direction_set::{dot, norm, unit_vector};

fn at(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn ring(azimuths: &[f64]) -> SpeakerLayout {
    let directions: Vec<Direction> = azimuths.iter().map(|&a| at(a, 0.0)).collect();
    SpeakerLayout::new(&directions).unwrap()
}

/// The vertices of a cube around the listener: `(±1, ±1, ±1) / sqrt 3`.
fn cube() -> SpeakerLayout {
    let elevation = (1.0f64 / 3.0f64.sqrt()).asin().to_degrees();
    let directions: Vec<Direction> = [45.0, 135.0, -135.0, -45.0]
        .iter()
        .flat_map(|&a| [at(a, elevation), at(a, -elevation)])
        .collect();
    SpeakerLayout::new(&directions).unwrap()
}

/// The sum of the speakers' unit vectors weighted by the gains.
fn weighted_sum(layout: &SpeakerLayout, gains: &VbapGains) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for (&direction, &g) in layout.directions().iter().zip(gains.as_slice()) {
        let v = unit_vector(direction);
        for (s, v) in sum.iter_mut().zip(v) {
            *s += g * v;
        }
    }
    sum
}

/// A grid of directions over the sphere, away from the poles.
fn grid() -> Vec<Direction> {
    let mut grid = Vec::new();
    for azimuth in (-180..180).step_by(15) {
        for elevation in (-75..=75).step_by(15) {
            grid.push(at(f64::from(azimuth), f64::from(elevation)));
        }
    }
    grid
}

/// The stereo pair's gains obey the tangent law of Bauer and Pulkki: `(gL - gR) / (gL + gR) =
/// tan(azimuth) / tan(30 degrees)` for speakers at plus and minus 30 degrees.
#[test]
fn a_stereo_pair_obeys_the_tangent_law() {
    let stereo = ring(&[30.0, -30.0]);
    for azimuth in (-30..=30).step_by(5) {
        let a = f64::from(azimuth);
        let gains = stereo.gains(at(a, 0.0)).unwrap();
        let [left, right] = [gains.as_slice()[0], gains.as_slice()[1]];
        let law = a.to_radians().tan() / 30.0f64.to_radians().tan();
        assert!(
            ((left - right) / (left + right) - law).abs() < 1e-12,
            "azimuth {a}"
        );
    }
}

/// The gain-weighted sum of the speakers' vectors points at the source, the gains are not negative,
/// and they have unit power, on a ring, with height and on a cube.
#[test]
fn the_weighted_vectors_point_at_the_source_with_unit_power() {
    let layouts = [
        (
            "ring of five",
            SpeakerLayout::of_system(SoundSystem::Surround50).unwrap(),
        ),
        (
            "eight on a ring",
            ring(&[0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0]),
        ),
        ("cube", cube()),
        (
            "7.1.4",
            SpeakerLayout::of_system(SoundSystem::Surround714).unwrap(),
        ),
    ];
    for (name, layout) in layouts {
        let mut covered = 0;
        for direction in grid() {
            let Ok(gains) = layout.gains(direction) else {
                continue;
            };
            covered += 1;
            let power: f64 = gains.as_slice().iter().map(|g| g * g).sum();
            assert!((power - 1.0).abs() < 1e-12, "{name}: power {power}");
            assert!(
                gains.as_slice().iter().all(|&g| g >= 0.0),
                "{name}: {gains:?}"
            );
            let sum = weighted_sum(&layout, &gains);
            let mut p = unit_vector(direction);
            if layout.is_planar() {
                // A ring pans by the direction in its plane: the source's horizontal part.
                p[2] = 0.0;
            }
            let (len_s, len_p) = (norm(sum), norm(p));
            let cos = dot(sum, p) / (len_s * len_p);
            assert!(
                (cos - 1.0).abs() < 1e-9,
                "{name} at {direction:?}: cos {cos}"
            );
        }
        assert!(covered > 100, "{name}: {covered} directions covered");
    }
}

/// A source at a speaker is that speaker alone.
#[test]
fn a_source_at_a_speaker_is_that_speaker() {
    for layout in [
        cube(),
        SpeakerLayout::of_system(SoundSystem::Surround714).unwrap(),
    ] {
        for (i, &direction) in layout.directions().iter().enumerate() {
            let gains = layout.gains(direction).unwrap();
            for (j, &g) in gains.as_slice().iter().enumerate() {
                assert!(
                    (g - f64::from(u8::from(i == j))).abs() < 1e-9,
                    "speaker {i} gain {j}: {g}"
                );
            }
        }
    }
}

/// A direction no base contains is refused by name: behind a stereo pair, below a layout whose lowest
/// speakers are on the horizon, on the axis of a ring.
#[test]
fn a_direction_outside_the_speakers_is_refused() {
    let stereo = ring(&[30.0, -30.0]);
    assert_eq!(
        stereo.gains(at(180.0, 0.0)).unwrap_err(),
        UncoveredDirection {
            direction: at(180.0, 0.0)
        }
    );
    assert!(stereo.gains(at(90.0, 0.0)).is_err());
    let surround = SpeakerLayout::of_system(SoundSystem::Surround714).unwrap();
    assert!(
        surround.gains(at(0.0, 90.0)).is_ok(),
        "above is inside the tops"
    );
    assert!(
        surround.gains(at(0.0, -90.0)).is_err(),
        "below has no speaker"
    );
    assert!(
        ring(&[0.0, 90.0, 180.0, -90.0])
            .gains(at(0.0, 90.0))
            .is_err()
    );
}

/// A ring pans by bearing alone: raising the source does not change the gains.
#[test]
fn a_ring_ignores_the_elevation_of_the_source() {
    let layout = SpeakerLayout::of_system(SoundSystem::Surround50).unwrap();
    let flat = layout.gains(at(70.0, 0.0)).unwrap();
    let raised = layout.gains(at(70.0, 40.0)).unwrap();
    for (a, b) in flat.as_slice().iter().zip(raised.as_slice()) {
        assert!((a - b).abs() < 1e-12);
    }
}

/// A layout that cannot be panned to is refused by name.
#[test]
fn a_bad_layout_is_refused_by_name() {
    assert_eq!(SpeakerLayout::new(&[]).unwrap_err(), LayoutError::Empty);
    let many: Vec<Direction> = (0..17).map(|i| at(f64::from(i) * 20.0, 0.0)).collect();
    assert_eq!(
        SpeakerLayout::new(&many).unwrap_err(),
        LayoutError::TooMany { count: 17 }
    );
    assert_eq!(
        SpeakerLayout::new(&[at(10.0, 0.0), at(50.0, 0.0), at(10.0, 0.0)]).unwrap_err(),
        LayoutError::Coincident {
            first: 0,
            second: 2
        }
    );
    assert_eq!(
        SpeakerLayout::new(&[at(0.0, 0.0), at(180.0, 0.0)]).unwrap_err(),
        LayoutError::Degenerate
    );
}

/// One speaker gets everything, whatever the direction.
#[test]
fn a_single_speaker_takes_the_whole_source() {
    let mono = SpeakerLayout::new(&[at(0.0, 0.0)]).unwrap();
    assert_eq!(mono.gains(at(120.0, -30.0)).unwrap().as_slice(), &[1.0]);
}

/// A standard system's layout leaves the LFE out and has one speaker for every other channel.
#[test]
fn a_system_layout_has_its_loudspeakers_without_the_lfe() {
    assert_eq!(
        SpeakerLayout::of_system(SoundSystem::Surround51)
            .unwrap()
            .len(),
        5
    );
    assert_eq!(
        SpeakerLayout::of_system(SoundSystem::Surround714)
            .unwrap()
            .len(),
        11
    );
    assert_eq!(
        SpeakerLayout::of_system(SoundSystem::Stereo).unwrap().len(),
        2
    );
}

/// The gains interpolate from one direction's to another's and land exactly on both.
#[test]
fn the_gains_blend_and_land_on_both_ends() {
    let layout = ring(&[30.0, -30.0]);
    let (a, b) = (
        layout.gains(at(30.0, 0.0)).unwrap(),
        layout.gains(at(-30.0, 0.0)).unwrap(),
    );
    assert_eq!(a.lerp(&b, 0, 8), a);
    assert_eq!(a.lerp(&b, 8, 8), b);
    let half = a.lerp(&b, 4, 8);
    assert!((half.as_slice()[0] - 0.5).abs() < 1e-15 && (half.as_slice()[1] - 0.5).abs() < 1e-15);
}

/// A direction whose azimuth is NaN or infinite is no direction: the gains are refused where they
/// were once `Ok` with a NaN in them.
#[test]
fn a_direction_that_is_not_finite_has_no_gains() {
    let layouts = [
        ring(&[30.0, -30.0]),
        ring(&[0.0, 90.0, 180.0, -90.0]),
        cube(),
    ];
    for layout in &layouts {
        for azimuth in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = layout.gains(at(azimuth, 0.0)).unwrap_err();
            assert!(!err.direction.azimuth.get().is_finite());
        }
    }
    let one = SpeakerLayout::new(&[at(0.0, 0.0)]).unwrap();
    assert!(one.gains(at(f64::NAN, 0.0)).is_err());
}
