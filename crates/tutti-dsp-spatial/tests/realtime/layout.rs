//! A layout pans a direction to gains without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::SoundSystem;
use tutti_dsp_spatial::{SpeakerLayout, SpreadAngle};
use tutti_units::{Azimuth, Direction, Elevation};

#[test]
fn the_gains_of_a_direction_are_found_without_allocating() {
    let layouts = [
        SpeakerLayout::try_from(SoundSystem::Surround51).unwrap(),
        SpeakerLayout::try_from(SoundSystem::Surround714).unwrap(),
    ];
    assert_no_alloc(|| {
        for layout in &layouts {
            for k in 0..360 {
                let direction = Direction::new(
                    Azimuth::new(f64::from(k) - 180.0),
                    Elevation::new(f64::from(k % 90)).unwrap(),
                );
                let _ = layout.gains(direction);
            }
            for azimuth in [f64::NAN, f64::INFINITY] {
                let direction = Direction::new(Azimuth::new(azimuth), Elevation::default());
                let _ = layout.gains(direction);
            }
        }
    });
}

#[test]
fn a_spread_is_panned_without_allocating() {
    let layouts = [
        SpeakerLayout::try_from(SoundSystem::Surround51).unwrap(),
        SpeakerLayout::try_from(SoundSystem::Surround714).unwrap(),
    ];
    let spread = SpreadAngle::new(20.0).unwrap();
    assert_no_alloc(|| {
        for layout in &layouts {
            for k in 0..360 {
                let direction = Direction::new(
                    Azimuth::new(f64::from(k) - 180.0),
                    Elevation::new(f64::from(k % 90)).unwrap(),
                );
                let _ = layout.mdap_gains(direction, spread);
            }
            let nan = Direction::new(Azimuth::new(f64::NAN), Elevation::default());
            let _ = layout.mdap_gains(nan, spread);
        }
    });
}

#[test]
fn dbap_gains_are_found_without_allocating() {
    use tutti_dsp_spatial::{DbapLayout, Position, Rolloff};
    use tutti_units::Metres;

    let position = |x: f64, y: f64| Position::new(x, y, 0.0).unwrap();
    let layout = DbapLayout::new(&[
        position(-2.0, 2.0),
        position(2.0, 2.0),
        position(2.0, -2.0),
        position(-2.0, -2.0),
    ])
    .unwrap();
    assert_no_alloc(|| {
        for k in 0..360 {
            let t = f64::from(k).to_radians();
            let _ = layout.gains(
                position(3.0 * t.cos(), 3.0 * t.sin()),
                Rolloff::new(f64::from(k % 25)).unwrap(),
                Metres::new(f64::from(k % 3)).unwrap(),
            );
        }
    });
}
