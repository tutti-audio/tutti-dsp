//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_units::Samples;

use crate::{GrainLength, WsolaLayout};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_grain_length_round_trips_at_the_ends_of_its_range() {
    for frames in [16, 1_024, 16_384] {
        let grain = GrainLength::new(frames).unwrap();
        assert_eq!(round_trip(&grain), grain);
    }
}

#[test]
fn the_grain_length_refuses_a_value_outside_its_range() {
    // Too short, too long, and odd.
    for json in ["0", "14", "16386", "1025", "-2", "1.5", "\"1024\""] {
        assert!(serde_json::from_str::<GrainLength>(json).is_err(), "{json}");
    }
}

#[test]
fn a_layout_round_trips() {
    for (frames, tolerance) in [(16, 0), (1_024, 256), (2_048, 2_048)] {
        let layout =
            WsolaLayout::new(GrainLength::new(frames).unwrap(), Samples::new(tolerance)).unwrap();
        let back = round_trip(&layout);
        assert_eq!(back, layout);
        assert_eq!(back.grain().get(), frames);
        assert_eq!(back.tolerance().get(), tolerance);
    }
}

#[test]
fn a_layout_refuses_a_tolerance_longer_than_the_grain() {
    let read = |json: &str| serde_json::from_str::<WsolaLayout>(json);
    assert!(read(r#"{"grain":1024,"tolerance":1024}"#).is_ok());
    assert!(read(r#"{"grain":1024,"tolerance":1025}"#).is_err());
    assert!(read(r#"{"grain":16,"tolerance":2000}"#).is_err());
    // An invalid grain, a negative tolerance and a missing field.
    assert!(read(r#"{"grain":1025,"tolerance":0}"#).is_err());
    assert!(read(r#"{"grain":1024,"tolerance":-1}"#).is_err());
    assert!(read(r#"{"grain":1024}"#).is_err());
}
