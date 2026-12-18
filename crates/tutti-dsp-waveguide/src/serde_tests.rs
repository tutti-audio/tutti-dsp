//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_units::{Hz, Normalized, Seconds};

use crate::{
    BowTable, BowedControls, CaptureVelocity, ClarinetControls, DecayStretch, DynamicsBandwidth,
    Inharmonicity, KarplusStrongControls, LowestPitch, ReedClosure, ReedSlope, ReedTable,
    ReflectionPole, WaveguideControls,
};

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
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    let stretch = DecayStretch::new(0.25).unwrap();
    assert_eq!(round_trip(&stretch), stretch);
    for json in ["-0.1", "1.5", "\"0.5\"", "null"] {
        assert!(refused::<DecayStretch>(json), "{json}");
    }
    let stiffness = Inharmonicity::new(0.01).unwrap();
    assert_eq!(round_trip(&stiffness), stiffness);
    assert_eq!(round_trip(&Inharmonicity::NONE), Inharmonicity::NONE);
    for json in ["-0.001", "0.06", "\"0.01\""] {
        assert!(refused::<Inharmonicity>(json), "{json}");
    }
    let capture = CaptureVelocity::new(0.2).unwrap();
    assert_eq!(round_trip(&capture), capture);
    for json in ["-0.1", "1000.5"] {
        assert!(refused::<CaptureVelocity>(json), "{json}");
    }
    let closure = ReedClosure::new(-0.5).unwrap();
    assert_eq!(round_trip(&closure), closure);
    for json in ["-1.0", "1.5"] {
        assert!(refused::<ReedClosure>(json), "{json}");
    }
    let slope = ReedSlope::new(2.0).unwrap();
    assert_eq!(round_trip(&slope), slope);
    for json in ["-0.5", "1001.0"] {
        assert!(refused::<ReedSlope>(json), "{json}");
    }
    let pole = ReflectionPole::new(-0.5).unwrap();
    assert_eq!(round_trip(&pole), pole);
    for json in ["0.5", "-1.0"] {
        assert!(refused::<ReflectionPole>(json), "{json}");
    }
    let lowest = LowestPitch::new(Hz::new(27.5)).unwrap();
    assert_eq!(round_trip(&lowest), lowest);
    assert_eq!(round_trip(&LowestPitch::DEFAULT), LowestPitch::DEFAULT);
    for json in ["0.5", "0.0", "-20.0"] {
        assert!(refused::<LowestPitch>(json), "{json}");
    }
}

#[test]
fn a_dynamics_bandwidth_round_trips_and_refuses_what_is_not_finite_and_above_zero() {
    let bandwidth = DynamicsBandwidth::new(Hz::new(2_000.0)).unwrap();
    assert_eq!(round_trip(&bandwidth), bandwidth);
    for json in ["0.0", "-5.0", "null", "\"2000\""] {
        assert!(refused::<DynamicsBandwidth>(json), "{json}");
    }
}

#[test]
fn the_string_and_clarinet_controls_round_trip() {
    let plucked = KarplusStrongControls {
        frequency: Hz::new(110.0),
        decay: Seconds::new(3.5),
        stretch: DecayStretch::new(0.75).unwrap(),
        dynamics: Some(DynamicsBandwidth::new(Hz::new(1_500.0)).unwrap()),
        inharmonicity: Inharmonicity::new(0.002).unwrap(),
    };
    assert_eq!(round_trip(&plucked), plucked);
    assert_eq!(
        round_trip(&KarplusStrongControls::DEFAULT),
        KarplusStrongControls::DEFAULT
    );
    // No bandwidth limit is `None`, saved as `null`; a missing field is not `None`.
    assert_eq!(KarplusStrongControls::DEFAULT.dynamics, None);
    assert!(serde_json::to_value(KarplusStrongControls::DEFAULT).unwrap()["dynamics"].is_null());
    let mut missing = serde_json::to_value(KarplusStrongControls::DEFAULT).unwrap();
    missing.as_object_mut().unwrap().remove("dynamics");
    assert!(serde_json::from_value::<KarplusStrongControls>(missing).is_err());
    let two_rails = WaveguideControls {
        frequency: Hz::new(330.0),
        decay: Seconds::new(1.25),
        excitation: Normalized::new(0.4).unwrap(),
        pickup: Normalized::new(0.6).unwrap(),
    };
    assert_eq!(round_trip(&two_rails), two_rails);
    let bowed = BowedControls {
        frequency: Hz::new(196.0),
        decay: Seconds::new(0.5),
        bow: Normalized::new(0.15).unwrap(),
        pickup: Normalized::new(0.8).unwrap(),
        capture: CaptureVelocity::new(2.0).unwrap(),
    };
    assert_eq!(round_trip(&bowed), bowed);
    let blown = ClarinetControls {
        frequency: Hz::new(147.0),
        reed: ReedTable::from_closure(ReedClosure::new(0.25).unwrap()),
        reflection: ReflectionPole::new(-0.3).unwrap(),
    };
    assert_eq!(round_trip(&blown), blown);
    assert_eq!(
        round_trip(&ClarinetControls::DEFAULT),
        ClarinetControls::DEFAULT
    );
}

#[test]
fn the_controls_refuse_a_field_outside_its_range() {
    assert!(refused::<KarplusStrongControls>(
        r#"{"frequency":220.0,"decay":2.0,"stretch":2.0,"dynamics":null,"inharmonicity":0.0}"#
    ));
    assert!(refused::<KarplusStrongControls>(
        r#"{"frequency":220.0,"decay":2.0,"stretch":0.5,"dynamics":0.0,"inharmonicity":0.0}"#
    ));
    assert!(refused::<WaveguideControls>(
        r#"{"frequency":220.0,"decay":2.0,"excitation":1.5,"pickup":0.3}"#
    ));
    assert!(refused::<BowedControls>(
        r#"{"frequency":220.0,"decay":1.0,"bow":0.1,"pickup":0.9,"capture":-1.0}"#
    ));
    assert!(refused::<ClarinetControls>(
        r#"{"frequency":220.0,"reed":{"closure":0.5,"slope":0.5},"reflection":0.5}"#
    ));
    // A field left out is not defaulted.
    assert!(refused::<WaveguideControls>(
        r#"{"frequency":220.0,"decay":2.0,"excitation":0.2}"#
    ));
}

#[test]
fn the_bow_and_reed_tables_round_trip_and_refuse_a_corner_outside_the_range() {
    let bow = BowTable::new(
        Normalized::new(0.6).unwrap(),
        CaptureVelocity::new(0.1).unwrap(),
    );
    assert_eq!(round_trip(&bow), bow);
    assert_eq!(
        round_trip(&bow).reflection(-0.2f64),
        bow.reflection(-0.2f64)
    );
    assert!(refused::<BowTable>(r#"{"reflection":1.5,"capture":0.1}"#));
    assert!(refused::<BowTable>(r#"{"reflection":0.5,"capture":-0.1}"#));
    let reed = ReedTable::new(ReedClosure::new(0.3).unwrap(), ReedSlope::new(0.9).unwrap());
    assert_eq!(round_trip(&reed), reed);
    assert_eq!(round_trip(&ReedTable::DEFAULT), ReedTable::DEFAULT);
    assert!(refused::<ReedTable>(r#"{"closure":2.0,"slope":1.0}"#));
    assert!(refused::<ReedTable>(r#"{"closure":0.5,"slope":-1.0}"#));
}
