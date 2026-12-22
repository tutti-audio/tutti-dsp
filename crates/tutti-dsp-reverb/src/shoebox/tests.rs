use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::impulse;

use super::*;
use crate::EarlyReflections;

const RATE: SampleRate = SampleRate::HZ_48000;
const C: f64 = Speed::SOUND_IN_AIR_20C.get();

fn metres(x: f64) -> Metres {
    Metres::new(x).unwrap()
}

fn position(x: f64, y: f64, z: f64) -> Position {
    Position::new(metres(x), metres(y), metres(z))
}

fn alpha(x: f64) -> Normalized {
    Normalized::new(x).unwrap()
}

/// A 10 x 8 x 6 m room, the source and the listener at the same point (3, 4, 2): the walls are 3 and
/// 7 m, 4 and 4 m, 2 and 4 m away, and every wall absorbs differently.
fn room() -> ShoeboxRoom {
    ShoeboxRoom::new(
        [metres(10.0), metres(8.0), metres(6.0)],
        position(3.0, 4.0, 2.0),
        position(3.0, 4.0, 2.0),
        alpha(0.0),
    )
    .unwrap()
    .with_wall(Wall::LowX, alpha(0.1))
    .with_wall(Wall::HighX, alpha(0.2))
    .with_wall(Wall::LowY, alpha(0.3))
    .with_wall(Wall::HighY, alpha(0.4))
    .with_wall(Wall::LowZ, alpha(0.5))
    .with_wall(Wall::HighZ, alpha(0.6))
}

/// `(delay, gain)` of every tap, sorted.
fn pairs(room: &ShoeboxRoom) -> Vec<(f64, f64)> {
    let mut v: Vec<(f64, f64)> = room
        .taps(RATE)
        .iter()
        .map(|t| (t.delay.get(), t.gain.get()))
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    v
}

/// The frames a path of `metres` takes: `r / c` seconds.
fn frames(metres: f64) -> f64 {
    metres / C * RATE.get()
}

/// With the source at the listener the six first images are the wall distances doubled: each tap is at
/// `2 d / c` of delay and `(1 - alpha) / (2 d)` of gain (the inverse-distance law and the wall's
/// reflectivity), `d` the distance to that wall, and the direct path is not a tap.
#[test]
fn the_first_images_are_at_twice_the_wall_distances_with_gain_one_minus_alpha_over_2d() {
    // (the wall's distance, its alpha), in the order of `Wall`.
    let walls = [
        (3.0, 0.1),
        (7.0, 0.2),
        (4.0, 0.3),
        (4.0, 0.4),
        (2.0, 0.5),
        (4.0, 0.6),
    ];
    let mut want: Vec<(f64, f64)> = walls
        .iter()
        .map(|&(d, a)| (frames(2.0 * d), (1.0 - a) / (2.0 * d)))
        .collect();
    want.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let got = pairs(&room());
    assert_eq!(got.len(), 6);
    for ((gd, gg), (wd, wg)) in got.iter().zip(&want) {
        assert!((gd - wd).abs() <= 1e-9 * wd, "delay {gd} for {wd}");
        assert!((gg - wg).abs() <= 1e-12, "gain {gg} for {wg}");
    }
}

/// The images with `k` reflections, from the closed form: an image has `r_x + r_y + r_z = k`
/// reflections, and an axis has one image with none and two with `r >= 1`.
fn images_of_order(k: usize) -> usize {
    let per_axis = |r: usize| if r == 0 { 1 } else { 2 };
    let mut count = 0;
    for rx in 0..=k {
        for ry in 0..=k - rx {
            count += per_axis(rx) * per_axis(ry) * per_axis(k - rx - ry);
        }
    }
    count
}

/// The image count follows the closed form: 6 at first order, 6 + 18 at second, and one more with the
/// direct path.
#[test]
fn the_image_count_is_the_closed_form() {
    assert_eq!((images_of_order(1), images_of_order(2)), (6, 18));
    let count = |r: ShoeboxRoom| r.taps(RATE).len();
    assert_eq!(count(room()), images_of_order(1));
    let second = room().with_order(ReflectionOrder::Second);
    assert_eq!(count(second), images_of_order(1) + images_of_order(2));
    assert_eq!(
        count(second.with_direct(true)),
        1 + images_of_order(1) + images_of_order(2)
    );
}

/// The taps are sorted by delay, at both orders.
#[test]
fn the_delays_are_sorted() {
    for order in [ReflectionOrder::First, ReflectionOrder::Second] {
        let delays: Vec<f64> = room()
            .with_order(order)
            .with_direct(true)
            .taps(RATE)
            .iter()
            .map(|t| t.delay.get())
            .collect();
        assert!(delays.windows(2).all(|w| w[0] <= w[1]), "{delays:?}");
    }
}

/// Two reflections multiply the walls' reflectivities and add their path: the image two walls of one
/// axis away is `2 L` off and gains `(1 - alpha_low)(1 - alpha_high) / (2 L)`; the image in an x wall and
/// a y wall is `2 sqrt(d_x^2 + d_y^2)` off with those two walls' reflectivities.
#[test]
fn second_order_images_multiply_the_reflectivities_of_their_walls() {
    let got = pairs(&room().with_order(ReflectionOrder::Second));
    let has = |metres: f64, gain: f64| {
        got.iter()
            .any(|&(d, g)| (d - frames(metres)).abs() <= 1e-9 * d && (g - gain).abs() <= 1e-12)
    };
    assert!(has(20.0, 0.9 * 0.8 / 20.0));
    let across = 2.0 * (3.0f64 * 3.0 + 4.0 * 4.0).sqrt();
    assert!(has(across, 0.9 * 0.7 / across));
    let across = 2.0 * (7.0f64 * 7.0 + 4.0 * 4.0).sqrt();
    assert!(has(across, 0.8 * 0.4 / across));
}

/// The direct path is a tap of gain `1 / r` at `r / c` once asked for, at 3 m (a listener 3 m from
/// the source), and a path under the 1 m reference has gain 1 and not more.
#[test]
fn the_direct_path_is_a_tap_when_asked_and_a_near_one_is_not_louder() {
    let room = |listener: f64| {
        ShoeboxRoom::new(
            [metres(10.0), metres(8.0), metres(6.0)],
            position(2.0, 4.0, 3.0),
            position(listener, 4.0, 3.0),
            alpha(0.5),
        )
        .unwrap()
    };
    let direct = |r: ShoeboxRoom| {
        let all = pairs(&r.with_direct(true));
        let without = pairs(&r);
        assert_eq!(all.len(), without.len() + 1);
        *all.iter().find(|t| !without.contains(t)).unwrap()
    };
    let (d, g) = direct(room(5.0));
    assert!((d - frames(3.0)).abs() <= 1e-9 * d && (g - 1.0 / 3.0).abs() <= 1e-12);
    assert_eq!(direct(room(2.5)).1, 1.0);
}

/// A source or a listener outside the room is refused, and a room with no extent; a position on a
/// wall is inside.
#[test]
fn a_source_or_listener_outside_the_room_is_refused() {
    let size = [metres(10.0), metres(8.0), metres(6.0)];
    let inside = position(1.0, 1.0, 1.0);
    let new = |source, listener| ShoeboxRoom::new(size, source, listener, alpha(0.5));
    assert_eq!(
        new(position(10.5, 1.0, 1.0), inside).err(),
        Some(ShoeboxError::Source { axis: Axis::X })
    );
    assert_eq!(
        new(inside, position(1.0, 8.5, 1.0)).err(),
        Some(ShoeboxError::Listener { axis: Axis::Y })
    );
    assert_eq!(
        new(position(1.0, 1.0, 6.5), inside).err(),
        Some(ShoeboxError::Source { axis: Axis::Z })
    );
    assert!(new(position(10.0, 8.0, 6.0), position(0.0, 0.0, 0.0)).is_ok());
    assert_eq!(
        ShoeboxRoom::new(
            [metres(10.0), metres(0.0), metres(6.0)],
            inside,
            inside,
            alpha(0.5)
        )
        .err(),
        Some(ShoeboxError::Empty { axis: Axis::Y })
    );
}

/// The reflections land at the image-source delays `r / c`, `1 / r` loud: the taps run through the
/// stage, and the rendered impulse response has its energy at the frames the delays name, each
/// image's gain split by a linear read between the two frames its delay falls between, so the response
/// sums to the sum of the gains and its centre of each pair is the delay.
#[test]
fn the_room_taps_realize_as_a_stage_whose_response_lands_at_the_delays() {
    let taps = room().with_order(ReflectionOrder::Second).taps(RATE);
    let total: f64 = taps.iter().map(|t| t.gain.get()).sum();
    let last = taps.iter().map(|t| t.delay.get()).fold(0.0, f64::max);
    let mut stage = EarlyReflections::<f64>::new(&taps).unwrap();
    let n = last.ceil() as usize + 2;
    let x = impulse::<f64>(n);
    let mut y = vec![0.0; n];
    stage
        .process(
            &mut Block::new(
                Planes::mono(&x),
                PlanesMut::new(&mut y, ChannelCount::MONO).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    assert!((y.iter().sum::<f64>() - total).abs() <= 1e-12);
    // The gain-weighted mean frame of the response is the gain-weighted mean delay of the taps.
    let mean = |w: &[f64]| w.iter().enumerate().map(|(i, g)| i as f64 * g).sum::<f64>();
    let want: f64 = taps.iter().map(|t| t.delay.get() * t.gain.get()).sum();
    assert!(
        (mean(&y) - want).abs() <= 1e-9 * want,
        "{} against {want}",
        mean(&y)
    );
    // The first reflection is the floor's: 4 m away, 0.5 / 4 loud, at 4 / c.
    let first = &taps[0];
    assert!((first.delay.get() - frames(4.0)).abs() <= 1e-9 * first.delay.get());
}

/// The speed moves the delays and leaves the gains: at half the speed every delay doubles.
#[test]
fn half_the_speed_doubles_the_delays_and_keeps_the_gains() {
    let slow = room().with_speed(Speed::new(C / 2.0).unwrap());
    for ((da, ga), (db, gb)) in pairs(&room()).iter().zip(&pairs(&slow)) {
        assert!((db - 2.0 * da).abs() <= 1e-9 * db);
        assert_eq!(ga, gb);
    }
}
