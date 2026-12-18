//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_units::{Bipolar, Hz};

use crate::{AutoPanControls, FrequencyShifterControls, RingModulatorControls, TremoloControls};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

fn refused<T: for<'de> Deserialize<'de>>(json: &str) -> bool {
    serde_json::from_str::<T>(json).is_err()
}

#[test]
fn the_tremolo_and_auto_pan_controls_round_trip_and_refuse_a_depth_outside_their_range() {
    let tremolo = TremoloControls {
        rate: Hz::new(5.5),
        depth: Bipolar::new(-0.75).unwrap(),
    };
    assert_eq!(round_trip(&tremolo), tremolo);
    assert_eq!(
        round_trip(&TremoloControls::DEFAULT),
        TremoloControls::DEFAULT
    );
    assert!(refused::<TremoloControls>(r#"{"rate":5.0,"depth":1.5}"#));
    assert!(refused::<TremoloControls>(r#"{"rate":5.0}"#));
    let pan = AutoPanControls {
        rate: Hz::new(0.25),
        depth: Bipolar::new(0.5).unwrap(),
    };
    assert_eq!(round_trip(&pan), pan);
    assert_eq!(
        round_trip(&AutoPanControls::DEFAULT),
        AutoPanControls::DEFAULT
    );
    assert!(refused::<AutoPanControls>(r#"{"rate":1.0,"depth":-2.0}"#));
}

#[test]
fn the_ring_modulator_and_frequency_shifter_controls_round_trip() {
    let ring = RingModulatorControls {
        frequency: Hz::new(440.0),
    };
    assert_eq!(round_trip(&ring), ring);
    assert_eq!(
        round_trip(&RingModulatorControls::DEFAULT),
        RingModulatorControls::DEFAULT
    );
    assert!(refused::<RingModulatorControls>(r#"{"frequency":"loud"}"#));
    // A shift runs either way.
    for shift in [-120.5, 0.0, 37.25] {
        let controls = FrequencyShifterControls {
            shift: Hz::new(shift),
        };
        assert_eq!(round_trip(&controls), controls);
    }
    assert_eq!(
        round_trip(&FrequencyShifterControls::DEFAULT),
        FrequencyShifterControls::DEFAULT
    );
    assert!(refused::<FrequencyShifterControls>(r#"{}"#));
}
