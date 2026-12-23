use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Azimuth, Elevation};

use tutti_buffers::MAX_CHANNELS;

use super::*;
use crate::direction_set::{dot, norm, unit_vector};

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn ring(azimuths: &[f64]) -> SpeakerLayout {
    let directions: Vec<Direction> = azimuths.iter().map(|&a| direction(a, 0.0)).collect();
    SpeakerLayout::new(&directions).unwrap()
}

/// The vertices of a cube around the listener: `(±1, ±1, ±1) / sqrt 3`.
fn cube() -> SpeakerLayout {
    let elevation = (1.0f64 / 3.0f64.sqrt()).asin().to_degrees();
    let directions: Vec<Direction> = [45.0, 135.0, -135.0, -45.0]
        .iter()
        .flat_map(|&a| [direction(a, elevation), direction(a, -elevation)])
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
            grid.push(direction(f64::from(azimuth), f64::from(elevation)));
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
        let gains = stereo.gains(direction(a, 0.0));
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
            SpeakerLayout::try_from(SoundSystem::Surround50).unwrap(),
        ),
        (
            "eight on a ring",
            ring(&[0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0]),
        ),
        ("cube", cube()),
        (
            "7.1.4",
            SpeakerLayout::try_from(SoundSystem::Surround714).unwrap(),
        ),
    ];
    for (name, layout) in layouts {
        let mut covered = 0;
        for direction in grid() {
            if !layout.can_cover(direction) {
                continue;
            }
            let gains = layout.gains(direction);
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
        SpeakerLayout::try_from(SoundSystem::Surround714).unwrap(),
    ] {
        for (i, &direction) in layout.directions().iter().enumerate() {
            let gains = layout.gains(direction);
            for (j, &g) in gains.as_slice().iter().enumerate() {
                assert!(
                    (g - f64::from(u8::from(i == j))).abs() < 1e-9,
                    "speaker {i} gain {j}: {g}"
                );
            }
        }
    }
}

/// The speaker nearest `direction` by angle: the greatest cosine, the lowest index of two as near.
fn nearest_speaker(layout: &SpeakerLayout, direction: Direction) -> usize {
    let p = unit_vector(direction);
    let mut nearest = (f64::NEG_INFINITY, 0);
    for (k, &d) in layout.directions().iter().enumerate() {
        let cosine = dot(p, unit_vector(d));
        if cosine > nearest.0 {
            nearest = (cosine, k);
        }
    }
    nearest.1
}

/// A direction no base contains is panned to the speaker nearest it, at gain 1: behind a stereo pair,
/// below a layout whose lowest speakers are on the horizon, on the axis of a ring.
#[test]
fn a_direction_outside_the_speakers_is_the_nearest_speaker() {
    let stereo = ring(&[30.0, -30.0]);
    // Behind the pair, 150 degrees from both: the lower index.
    assert_eq!(stereo.gains(direction(180.0, 0.0)).as_slice(), &[1.0, 0.0]);
    assert_eq!(stereo.gains(direction(90.0, 0.0)).as_slice(), &[1.0, 0.0]);
    assert_eq!(stereo.gains(direction(-90.0, 0.0)).as_slice(), &[0.0, 1.0]);
    let surround = SpeakerLayout::try_from(SoundSystem::Surround714).unwrap();
    assert!(
        surround.can_cover(direction(0.0, 90.0)),
        "above is inside the tops"
    );
    let below = direction(0.0, -90.0);
    assert!(!surround.can_cover(below), "below has no speaker");
    let gains = surround.gains(below);
    let heard: Vec<usize> = (0..surround.len())
        .filter(|&k| gains.as_slice()[k] != 0.0)
        .collect();
    assert_eq!(heard, [nearest_speaker(&surround, below)]);
    assert_eq!(gains.as_slice()[heard[0]], 1.0);
    let axis = ring(&[0.0, 90.0, 180.0, -90.0]).gains(direction(0.0, 90.0));
    assert_eq!(axis.as_slice().iter().sum::<f64>(), 1.0);
    assert_eq!(power(&axis), 1.0);
}

/// **Every direction has an answer.** Over a 5 degree grid including the poles, every layout gives
/// non-negative gains of unit power; a direction a base contains is panned inside that base (the
/// weighted sum of its speakers is the direction); one none contains is the one nearest speaker; and
/// the same direction always gives the same gains.
#[test]
fn every_direction_gets_gains_and_a_covered_one_keeps_its_base() {
    let layouts = [
        ring(&[30.0, -30.0]),
        ring(&[0.0, 90.0, 180.0, -90.0]),
        ring(&[30.0, -30.0, 0.0, 110.0, -110.0]),
        cube(),
        SpeakerLayout::try_from(SoundSystem::Surround714).unwrap(),
        SpeakerLayout::new(&[direction(0.0, 0.0)]).unwrap(),
    ];
    for (l, layout) in layouts.iter().enumerate() {
        let (mut covered, mut outside) = (0, 0);
        for azimuth in (-180..180).step_by(5) {
            for elevation in (-90..=90).step_by(5) {
                let direction = direction(f64::from(azimuth), f64::from(elevation));
                let gains = layout.gains(direction);
                assert_eq!(gains.as_slice().len(), layout.len());
                assert!(gains.as_slice().iter().all(|&g| g >= 0.0 && g.is_finite()));
                assert!((power(&gains) - 1.0).abs() < 1e-12, "{l} {direction:?}");
                assert_eq!(gains.as_slice(), layout.gains(direction).as_slice());
                if layout.can_cover(direction) {
                    covered += 1;
                    if layout.len() > 1 && !layout.is_planar() {
                        let sum = weighted_sum(layout, &gains);
                        let p = unit_vector(direction);
                        // The gains are unit power: the sum is the direction up to its length.
                        let length = norm(sum);
                        assert!(
                            (0..3).all(|k| (sum[k] / length - p[k]).abs() < 1e-9),
                            "{l} {direction:?}"
                        );
                    }
                } else {
                    outside += 1;
                    let heard: Vec<usize> = (0..layout.len())
                        .filter(|&k| gains.as_slice()[k] != 0.0)
                        .collect();
                    assert_eq!(
                        heard,
                        [nearest_speaker(layout, direction)],
                        "{l} {direction:?}"
                    );
                    assert_eq!(gains.as_slice()[heard[0]], 1.0);
                }
            }
        }
        assert!(covered > 0, "layout {l}");
        // The stereo pair, the quad ring's axis, the 7.1.4's underside and the five-ring's axis.
        assert_eq!(outside > 0, l != 3 && l != 5, "layout {l}");
    }
}

/// A ring pans by bearing alone: raising the source does not change the gains.
#[test]
fn a_ring_ignores_the_elevation_of_the_source() {
    let layout = SpeakerLayout::try_from(SoundSystem::Surround50).unwrap();
    let flat = layout.gains(direction(70.0, 0.0));
    let raised = layout.gains(direction(70.0, 40.0));
    for (a, b) in flat.as_slice().iter().zip(raised.as_slice()) {
        assert!((a - b).abs() < 1e-12);
    }
}

/// A layout that cannot be panned to is refused by name.
#[test]
fn a_bad_layout_is_refused_by_name() {
    assert_eq!(SpeakerLayout::new(&[]).unwrap_err(), LayoutError::Empty);
    let many: Vec<Direction> = (0..=MAX_CHANNELS)
        .map(|i| direction(i as f64 * 20.0, 0.0))
        .collect();
    assert_eq!(
        SpeakerLayout::new(&many).unwrap_err(),
        LayoutError::TooMany {
            count: MAX_CHANNELS + 1
        }
    );
    assert_eq!(
        SpeakerLayout::new(&[
            direction(10.0, 0.0),
            direction(50.0, 0.0),
            direction(10.0, 0.0)
        ])
        .unwrap_err(),
        LayoutError::Coincident {
            first: 0,
            second: 2
        }
    );
    assert_eq!(
        SpeakerLayout::new(&[direction(0.0, 0.0), direction(180.0, 0.0)]).unwrap_err(),
        LayoutError::Degenerate
    );
}

/// One speaker gets everything, whatever the direction.
#[test]
fn a_single_speaker_takes_the_whole_source() {
    let mono = SpeakerLayout::new(&[direction(0.0, 0.0)]).unwrap();
    assert_eq!(mono.gains(direction(120.0, -30.0)).as_slice(), &[1.0]);
}

/// A standard system's layout leaves the LFE out and has one speaker for every other channel.
#[test]
fn a_system_layout_has_its_loudspeakers_without_the_lfe() {
    assert_eq!(
        SpeakerLayout::try_from(SoundSystem::Surround51)
            .unwrap()
            .len(),
        5
    );
    assert_eq!(
        SpeakerLayout::try_from(SoundSystem::Surround714)
            .unwrap()
            .len(),
        11
    );
    assert_eq!(
        SpeakerLayout::try_from(SoundSystem::Stereo).unwrap().len(),
        2
    );
}

/// The gains interpolate from one direction's to another's and land exactly on both.
#[test]
fn the_gains_blend_and_land_on_both_ends() {
    let layout = ring(&[30.0, -30.0]);
    let (a, b) = (
        layout.gains(direction(30.0, 0.0)),
        layout.gains(direction(-30.0, 0.0)),
    );
    assert_eq!(a.lerp(&b, 0, 8), a);
    assert_eq!(a.lerp(&b, 8, 8), b);
    let half = a.lerp(&b, 4, 8);
    assert!((half.as_slice()[0] - 0.5).abs() < 1e-15 && (half.as_slice()[1] - 0.5).abs() < 1e-15);
}

/// A direction whose azimuth is NaN or infinite is the front: the gains are the front's, not a NaN.
#[test]
fn a_direction_that_is_not_finite_is_the_front() {
    let layouts = [
        ring(&[30.0, -30.0]),
        ring(&[0.0, 90.0, 180.0, -90.0]),
        cube(),
        SpeakerLayout::new(&[direction(0.0, 0.0)]).unwrap(),
    ];
    for layout in &layouts {
        for azimuth in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                layout.gains(direction(azimuth, 20.0)),
                layout.gains(direction(0.0, 20.0))
            );
        }
    }
}

fn spread(degrees: f64) -> SpreadAngle {
    SpreadAngle::new(degrees).unwrap()
}

fn power(gains: &VbapGains) -> f64 {
    gains.as_slice().iter().map(|g| g * g).sum()
}

/// **Zero spread is VBAP.** The virtual sources all sit at the source, so the gains are those of
/// `gains`, over the grid, on a planar ring and on a layout with height.
#[test]
fn zero_spread_is_vbap() {
    for (name, layout) in [
        ("five", ring(&[30.0, -30.0, 0.0, 110.0, -110.0])),
        ("cube", cube()),
    ] {
        for direction in grid() {
            if !layout.can_cover(direction) {
                continue;
            }
            let want = layout.gains(direction);
            let got = layout.mdap_gains(direction, SpreadAngle::POINT);
            for (g, w) in got.as_slice().iter().zip(want.as_slice()) {
                assert!((g - w).abs() < 1e-12, "{name} {direction:?}: {g} {w}");
            }
        }
    }
}

/// **The spread gains keep unit power**, at any spread, wherever the source is: the squares of the
/// gains sum to 1, on a ring of eight (planar) and on a cube (a sphere).
#[test]
fn spread_gains_have_unit_power() {
    let eight = ring(&[0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0]);
    for layout in [&eight, &cube()] {
        for direction in grid() {
            for degrees in [5.0, 20.0, 45.0, 90.0] {
                let gains = layout.mdap_gains(direction, spread(degrees));
                let p = power(&gains);
                assert!((p - 1.0).abs() < 1e-12, "{direction:?} {degrees}: {p}");
            }
        }
    }
}

/// **A symmetric spread on a symmetric layout gives symmetric gains.** A source on the median plane
/// of the five-speaker ring (left and right pairs at 30 and 110 degrees) has equal gains on each
/// pair; a source off it, mirrored, has the gains mirrored. The same on an octahedron, at a source
/// level, above and off to the side.
#[test]
fn a_symmetric_spread_on_a_symmetric_layout_is_symmetric() {
    // Left then right: front pair, centre, rear pair.
    let five = ring(&[30.0, -30.0, 0.0, 110.0, -110.0]);
    let mirror_five = |g: &VbapGains| {
        let g = g.as_slice();
        [g[1], g[0], g[2], g[4], g[3]]
    };
    let ahead = five.mdap_gains(direction(0.0, 0.0), spread(12.0));
    assert!((ahead.as_slice()[0] - ahead.as_slice()[1]).abs() < 1e-12);
    assert!((ahead.as_slice()[3] - ahead.as_slice()[4]).abs() < 1e-12);
    for azimuth in [10.0, 25.0, 60.0, 90.0, 150.0] {
        let left = five.mdap_gains(direction(azimuth, 0.0), spread(12.0));
        let right = five.mdap_gains(direction(-azimuth, 0.0), spread(12.0));
        for (l, r) in mirror_five(&left).iter().zip(right.as_slice()) {
            assert!((l - r).abs() < 1e-12, "azimuth {azimuth}");
        }
    }

    // The octahedron: its faces are triangles, so its bases mirror too. Speakers: front, back, left,
    // right, up, down; mirroring across the front swaps left and right.
    let octahedron = SpeakerLayout::new(&[
        direction(0.0, 0.0),
        direction(180.0, 0.0),
        direction(90.0, 0.0),
        direction(-90.0, 0.0),
        direction(0.0, 90.0),
        direction(0.0, -90.0),
    ])
    .unwrap();
    let mirror_octahedron = |g: &VbapGains| {
        let g = g.as_slice();
        [g[0], g[1], g[3], g[2], g[4], g[5]]
    };
    for (azimuth, elevation) in [(0.0, 0.0), (0.0, 40.0), (20.0, 10.0), (100.0, -30.0)] {
        let left = octahedron.mdap_gains(direction(azimuth, elevation), spread(25.0));
        let right = octahedron.mdap_gains(direction(-azimuth, elevation), spread(25.0));
        for (l, r) in mirror_octahedron(&left).iter().zip(right.as_slice()) {
            assert!((l - r).abs() < 1e-12, "{azimuth} {elevation}");
        }
    }
}

/// The figure for a stereo pair at plus and minus 30 degrees (the tangent law of Bauer and Pulkki):
/// a source at 10 degrees spread by 5 is two virtual sources at 5 and 15, whose gains are
/// `(1 + t, 1 - t) / sqrt((1 + t)^2 + (1 - t)^2)` with `t = tan(angle) / tan(30 degrees)`, summed in
/// power and halved.
#[test]
fn a_stereo_pair_spreads_by_the_tangent_law_of_each_virtual_source() {
    let stereo = ring(&[30.0, -30.0]);
    let gains = |degrees: f64| {
        let t = degrees.to_radians().tan() / 30.0f64.to_radians().tan();
        let norm = ((1.0 + t).powi(2) + (1.0 - t).powi(2)).sqrt();
        ((1.0 + t) / norm, (1.0 - t) / norm)
    };
    let ((l5, r5), (l15, r15)) = (gains(5.0), gains(15.0));
    let want = [
        ((l5 * l5 + l15 * l15) / 2.0).sqrt(),
        ((r5 * r5 + r15 * r15) / 2.0).sqrt(),
    ];
    let got = stereo.mdap_gains(direction(10.0, 0.0), spread(5.0));
    for (g, w) in got.as_slice().iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{g} {w}");
    }
    // The point source at 10 degrees is not the same: the spread moves energy to the far speaker.
    let point = stereo.gains(direction(10.0, 0.0));
    assert!(got.as_slice()[1] > point.as_slice()[1] + 1e-3);
}

/// A wider spread brings more of the energy to the speakers further from the source: the rear
/// speakers of a quad, for a source straight ahead, gain monotonically with the spread.
#[test]
fn a_wider_spread_reaches_further() {
    let quad = ring(&[45.0, 135.0, -135.0, -45.0]);
    let mut last = -1.0;
    for degrees in [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0] {
        let g = quad.mdap_gains(direction(0.0, 0.0), spread(degrees));
        let rear = g.as_slice()[1] + g.as_slice()[2];
        assert!(rear >= last, "{degrees}: {rear} after {last}");
        last = rear;
    }
    assert!(last > 0.1);
}

/// The virtual sources are on the circle of the spread's radius round the source: each at that angle
/// from it, and together centred on it (the sum of their vectors is `n cos(spread)` along the
/// source). A planar layout has two, at the same height to either side, at the bearing plus and
/// minus the spread.
#[test]
fn the_virtual_sources_ring_the_source_at_the_spread() {
    for direction in [
        direction(0.0, 0.0),
        direction(30.0, 40.0),
        direction(-120.0, -20.0),
        direction(10.0, 85.0),
    ] {
        for degrees in [5.0, 30.0, 90.0] {
            let p = unit_vector(direction);
            let mut sum = [0.0; 3];
            for k in 0..RING {
                let v = unit_vector(virtual_source(direction, spread(degrees), k, RING));
                let cos = dot(v, p);
                assert!(
                    (cos - degrees.to_radians().cos()).abs() < 1e-9,
                    "{direction:?} {degrees} {k}: {cos}"
                );
                for (s, v) in sum.iter_mut().zip(v) {
                    *s += v;
                }
            }
            let along = dot(sum, p);
            assert!((along - RING as f64 * degrees.to_radians().cos()).abs() < 1e-9);
            let across = norm([
                sum[0] - along * p[0],
                sum[1] - along * p[1],
                sum[2] - along * p[2],
            ]);
            assert!(across < 1e-9, "{direction:?} {degrees}: {across}");
        }
    }
    let left = virtual_source(direction(20.0, 0.0), spread(7.0), 0, 2);
    let right = virtual_source(direction(20.0, 0.0), spread(7.0), 1, 2);
    assert!((left.azimuth.get() - 27.0).abs() < 1e-9 && left.elevation.get().abs() < 1e-9);
    assert!((right.azimuth.get() - 13.0).abs() < 1e-9 && right.elevation.get().abs() < 1e-9);
}

/// A source outside the layout is panned at any spread: at 0 as `gains` pans it, at another by its
/// virtual sources, and one with no direction is the front.
#[test]
fn a_source_outside_the_layout_is_panned_at_any_spread() {
    let stereo = ring(&[30.0, -30.0]);
    let outside = direction(40.0, 0.0);
    assert!(!stereo.can_cover(outside));
    assert_eq!(
        stereo.mdap_gains(outside, SpreadAngle::POINT),
        stereo.gains(outside)
    );
    for degrees in [5.0, 60.0] {
        let got = stereo.mdap_gains(outside, spread(degrees));
        assert!(got.as_slice().iter().all(|g| g.is_finite()));
        let p = power(&got);
        assert!(p > 0.0 && p <= 1.0 + 1e-12, "spread {degrees}: {p}");
    }
    assert_eq!(
        stereo.mdap_gains(direction(f64::NAN, 0.0), spread(5.0)),
        stereo.mdap_gains(direction(0.0, 0.0), spread(5.0))
    );
}

/// **Where the spread leaves the speakers, the energy is dropped.** A source at 28 degrees on a pair at
/// plus and minus 30, spread by 5, has one virtual source at 23, inside, and one at 33, outside. The
/// layout is closed by an imaginary speaker behind (the farthest from the pair, 180 degrees), the
/// outside source is panned over the three speakers and the imaginary gain is dropped, so the squares
/// of the gains sum to less than one: the outside source's energy on the imaginary speaker is gone.
#[test]
fn a_spread_past_the_edge_drops_the_energy_on_the_imaginary_speaker() {
    let stereo = ring(&[30.0, -30.0]);
    let closed = ring(&[30.0, -30.0, 180.0]);
    let inside = stereo.gains(direction(23.0, 0.0));
    let outside = closed.gains(direction(33.0, 0.0));
    assert!(
        outside.as_slice()[2] > 0.0,
        "the imaginary speaker takes part"
    );
    let want: Vec<f64> = (0..2)
        .map(|i| {
            let (a, b) = (inside.as_slice()[i], outside.as_slice()[i]);
            ((a * a + b * b) / 2.0).sqrt()
        })
        .collect();
    let got = stereo.mdap_gains(direction(28.0, 0.0), spread(5.0));
    assert_eq!(got.as_slice().len(), 2);
    for (g, w) in got.as_slice().iter().zip(&want) {
        assert!((g - w).abs() < 1e-12, "{g} {w}");
    }
    let p = power(&got);
    assert!(p < 1.0 - 1e-3 && p > 0.5, "{p}");
}

/// A 7.1.4 bed has nothing below the horizon, so a horizon source spread over the circle round it was
/// refused. It is panned now: the gains are the real speakers' alone (their count, none for a nadir
/// speaker the layout does not have), mirror each other for a frontal source, are the panning over
/// the bed with a nadir speaker whose gain is dropped, and carry less than unit power, because the
/// virtual sources below the horizon send some of their energy to that speaker.
#[test]
fn a_horizon_source_spread_over_a_bed_with_height_drops_what_goes_below() {
    let system = tutti_buffers::SoundSystem::Surround714;
    let bed = SpeakerLayout::try_from(system).unwrap();
    let spread30 = spread(30.0);
    let gains = bed.mdap_gains(direction(0.0, 0.0), spread30);
    assert_eq!(gains.as_slice().len(), bed.len());

    // Left/right symmetry: a speaker at azimuth `a` and the one at `-a` share a gain.
    for (i, a) in bed.directions().iter().enumerate() {
        let mirror = bed
            .directions()
            .iter()
            .position(|b| {
                (b.azimuth.get() + a.azimuth.get()).abs() < 1e-9
                    && (b.elevation.get() - a.elevation.get()).abs() < 1e-9
            })
            .unwrap();
        assert!(
            (gains.as_slice()[i] - gains.as_slice()[mirror]).abs() < 1e-12,
            "speaker {i} and {mirror}"
        );
    }

    // The bed with an imaginary speaker at the nadir, each virtual source panned over it, its gain
    // dropped.
    let mut all: Vec<Direction> = bed.directions().to_vec();
    all.push(direction(0.0, -90.0));
    let closed = SpeakerLayout::new(&all).unwrap();
    let mut sums = vec![0.0; bed.len()];
    for k in 0..RING {
        let v = virtual_source(direction(0.0, 0.0), spread30, k, RING);
        let g = closed.gains(v);
        for (sum, g) in sums.iter_mut().zip(g.as_slice()) {
            *sum += g * g;
        }
    }
    for (g, sum) in gains.as_slice().iter().zip(&sums) {
        assert!((g - (sum / RING as f64).sqrt()).abs() < 1e-12, "{g} {sum}");
    }
    let p = power(&gains);
    assert!(p < 1.0 - 1e-3 && p > 0.5, "{p}");
}

/// **The power is at most one, and one where the whole circle is covered.** On a 7.1.4 bed, over a
/// grid of covered sources and several spreads: never above one; and a source high enough that its
/// circle of virtual sources stays above the horizon has exactly one.
#[test]
fn a_spread_over_a_bed_has_at_most_unit_power_and_unit_power_where_covered() {
    let bed = SpeakerLayout::try_from(tutti_buffers::SoundSystem::Surround714).unwrap();
    for direction in grid() {
        for degrees in [10.0, 30.0, 60.0] {
            let gains = bed.mdap_gains(direction, spread(degrees));
            assert!(power(&gains) <= 1.0 + 1e-12, "{direction:?} {degrees}");
        }
    }
    for azimuth in [-170.0, -90.0, -30.0, 0.0, 45.0, 120.0] {
        let gains = bed.mdap_gains(direction(azimuth, 70.0), spread(20.0));
        assert!((power(&gains) - 1.0).abs() < 1e-12, "{azimuth}");
    }
}

#[test]
fn the_spread_angle_is_range_checked() {
    check_range_contract(&RangeContract {
        new: SpreadAngle::new,
        get: SpreadAngle::get,
        valid: &[0.0, 1.0, 90.0, 180.0],
        invalid: &[-0.001, 180.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// A `Param<SpreadAngle>` carries degrees: a clone reads what was stored, and a write the range
/// refuses is refused by the param's own check.
#[cfg(feature = "param")]
#[test]
fn a_spread_angle_is_a_param_value_with_its_own_range() {
    use tutti_param::{Param, ParamValue};

    let control = Param::new(SpreadAngle::POINT);
    let reader = control.clone();
    control.store(spread(45.0));
    assert_eq!(reader.load(), spread(45.0));
    assert_eq!(spread(45.0).to_cell(), 45.0);
    assert_eq!(
        SpreadAngle::checked_from_cell(180.0),
        Some(SpreadAngle::MAX)
    );
    assert_eq!(SpreadAngle::checked_from_cell(181.0), None);
    assert_eq!(SpreadAngle::checked_from_cell(f64::NAN), None);
    assert_eq!(SpreadAngle::from_cell(181.0), SpreadAngle::MAX);
}
