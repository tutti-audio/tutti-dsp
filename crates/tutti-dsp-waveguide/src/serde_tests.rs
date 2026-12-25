//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_units::{Cents, Hz, Normalized, Seconds};

use crate::{
    ApexRatio, BowTable, BowedControls, BowedLoss, BrassControls, CaptureVelocity,
    ClarinetControls, ConeControls, DecayStretch, DoubleReedControls, DoubleReedFlow,
    DynamicsBandwidth, FluteControls, GuitarStrings, HighestPitch, Inharmonicity, JetOffset,
    JetRatio, KarplusStrongControls, LipDamping, LowestPitch, PressureRecovery, RadiationLoss,
    ReedAperture, ReedClosure, ReedSlope, ReedTable, ReflectionPole, StringLoss, WaveguideControls,
};
use crate::{
    Bridge, BridgeAdmittance, Felt, FeltExponent, FeltHysteresis, FeltRelaxation, FeltStiffness,
    HammerControls, HammerMass, StrikePosition, StrikeSpeed, StringCount, StringImpedance,
    StruckControls,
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
    let highest = HighestPitch::new(Hz::new(3_500.0)).unwrap();
    assert_eq!(round_trip(&highest), highest);
    for json in ["0.5", "0.0", "-20.0"] {
        assert!(refused::<HighestPitch>(json), "{json}");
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
        decay: Some(Seconds::new(3.5)),
        loss: StringLoss::Average(DecayStretch::new(0.75).unwrap()),
        dynamics: Some(DynamicsBandwidth::new(Hz::new(1_500.0)).unwrap()),
        inharmonicity: Inharmonicity::new(0.002).unwrap(),
    };
    assert_eq!(round_trip(&plucked), plucked);
    assert_eq!(
        round_trip(&KarplusStrongControls::DEFAULT),
        KarplusStrongControls::DEFAULT
    );
    // No decay limit is `None`, saved as `null`, and is read back as `None`.
    let forever = KarplusStrongControls {
        decay: None,
        ..plucked
    };
    assert_eq!(round_trip(&forever), forever);
    assert!(serde_json::to_value(forever).unwrap()["decay"].is_null());
    for missing in ["decay", "dynamics"] {
        let mut value = serde_json::to_value(plucked).unwrap();
        value.as_object_mut().unwrap().remove(missing);
        assert!(
            serde_json::from_value::<KarplusStrongControls>(value).is_err(),
            "{missing}"
        );
    }
    // No bandwidth limit is `None`, saved as `null`.
    assert_eq!(KarplusStrongControls::DEFAULT.dynamics, None);
    assert!(serde_json::to_value(KarplusStrongControls::DEFAULT).unwrap()["dynamics"].is_null());
    let two_rails = WaveguideControls {
        frequency: Hz::new(330.0),
        decay: Some(Seconds::new(1.25)),
        excitation: Normalized::new(0.4).unwrap(),
        pickup: Normalized::new(0.6).unwrap(),
        inharmonicity: Inharmonicity::new(4e-4).unwrap(),
        loss: StringLoss::OnePole {
            high_decay: Some(Seconds::new(0.25)),
        },
    };
    assert_eq!(round_trip(&two_rails), two_rails);
    // Each setting is a field the saved controls have to name.
    for missing in ["inharmonicity", "loss"] {
        let mut value = serde_json::to_value(two_rails).unwrap();
        value.as_object_mut().unwrap().remove(missing);
        assert!(
            serde_json::from_value::<WaveguideControls>(value).is_err(),
            "{missing}"
        );
    }
    for loss in [
        StringLoss::Average(DecayStretch::AVERAGE),
        StringLoss::Guitar(GuitarStrings::Bronze),
        StringLoss::default(),
        StringLoss::OnePole { high_decay: None },
    ] {
        assert_eq!(round_trip(&loss), loss);
    }
    let two_rails_forever = WaveguideControls {
        decay: None,
        ..two_rails
    };
    assert_eq!(round_trip(&two_rails_forever), two_rails_forever);
    let bowed = BowedControls {
        frequency: Hz::new(196.0),
        decay: Some(Seconds::new(0.5)),
        bow: Normalized::new(0.15).unwrap(),
        loss: BowedLoss::VIOLIN,
        capture: CaptureVelocity::new(2.0).unwrap(),
    };
    assert_eq!(round_trip(&bowed), bowed);
    let bowed_forever = BowedControls {
        decay: None,
        ..bowed
    };
    assert_eq!(round_trip(&bowed_forever), bowed_forever);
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
    let flute = FluteControls {
        frequency: Hz::new(587.0),
        jet: JetRatio::new(0.25).unwrap(),
        offset: JetOffset::new(0.5).unwrap(),
        noise: Normalized::new(0.1).unwrap(),
    };
    assert_eq!(round_trip(&flute), flute);
    assert_eq!(round_trip(&FluteControls::DEFAULT), FluteControls::DEFAULT);
}

#[test]
fn the_controls_refuse_a_field_outside_its_range() {
    assert!(refused::<KarplusStrongControls>(
        r#"{"frequency":220.0,"decay":2.0,"loss":{"Average":2.0},"dynamics":null,"inharmonicity":0.0}"#
    ));
    assert!(refused::<KarplusStrongControls>(
        r#"{"frequency":220.0,"decay":2.0,"loss":{"Average":0.5},"dynamics":0.0,"inharmonicity":0.0}"#
    ));
    assert!(refused::<WaveguideControls>(
        r#"{"frequency":220.0,"decay":2.0,"excitation":1.5,"pickup":0.3,"inharmonicity":0.0,"loss":{"Average":0.5}}"#
    ));
    assert!(!refused::<WaveguideControls>(
        r#"{"frequency":220.0,"decay":2.0,"excitation":0.5,"pickup":0.3,"inharmonicity":0.0,"loss":{"Average":0.5}}"#
    ));
    assert!(refused::<BowedControls>(
        r#"{"frequency":220.0,"decay":1.0,"bow":0.1,"loss":{"frequency":1000.0,"time":1.0},"capture":-1.0}"#
    ));
    assert!(refused::<BowedControls>(
        r#"{"frequency":220.0,"decay":1.0,"bow":0.1,"loss":{"frequency":1000.0,"time":0.1},"capture":0.5}"#
    ));
    assert!(refused::<ClarinetControls>(
        r#"{"frequency":220.0,"reed":{"closure":0.5,"slope":0.5},"reflection":0.5}"#
    ));
    assert!(refused::<FluteControls>(
        r#"{"frequency":440.0,"jet":0.0,"offset":0.25,"noise":0.0}"#
    ));
    assert!(refused::<FluteControls>(
        r#"{"frequency":440.0,"jet":0.25,"offset":0.0,"noise":0.0}"#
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

#[test]
fn the_brass_controls_round_trip_and_refuse_a_damping_outside_its_range() {
    let damping = LipDamping::new(0.1).unwrap();
    assert_eq!(round_trip(&damping), damping);
    for json in ["0.0", "0.5", "-0.05", "null"] {
        assert!(refused::<LipDamping>(json), "{json}");
    }
    let brass = BrassControls {
        frequency: Hz::new(87.0),
        lip: Hz::new(240.0),
        damping,
        reflection: ReflectionPole::new(-0.3).unwrap(),
    };
    assert_eq!(round_trip(&brass), brass);
    assert_eq!(round_trip(&BrassControls::DEFAULT), BrassControls::DEFAULT);
    assert!(refused::<BrassControls>(
        r#"{"frequency":87.0,"lip":240.0,"damping":1.0,"reflection":-0.5}"#
    ));
    // A field left out is not defaulted.
    assert!(refused::<BrassControls>(
        r#"{"frequency":87.0,"lip":240.0,"reflection":-0.5}"#
    ));
}

#[test]
fn the_cone_and_double_reed_controls_round_trip_and_refuse_a_value_outside_its_range() {
    let apex = ApexRatio::new(0.4).unwrap();
    let loss = RadiationLoss::new(0.05).unwrap();
    let flow = DoubleReedFlow::new(
        ReedAperture::new(0.2).unwrap(),
        PressureRecovery::new(-0.5).unwrap(),
    );
    assert_eq!(round_trip(&apex), apex);
    assert_eq!(round_trip(&loss), loss);
    assert_eq!(round_trip(&flow), flow);
    for json in ["0.1", "0.5", "null"] {
        assert!(refused::<ApexRatio>(json), "{json}");
    }
    for json in ["0.0", "0.2", "\"0.05\""] {
        assert!(refused::<RadiationLoss>(json), "{json}");
    }
    assert!(refused::<ReedAperture>("0.5"));
    assert!(refused::<PressureRecovery>("1.0"));
    let cone = ConeControls {
        frequency: Hz::new(87.0),
        apex,
        loss,
    };
    assert_eq!(round_trip(&cone), cone);
    let reed = DoubleReedControls {
        frequency: Hz::new(233.0),
        reed: flow,
        apex,
        loss,
    };
    assert_eq!(round_trip(&reed), reed);
    assert!(refused::<ConeControls>(
        r#"{"frequency":87.0,"apex":0.9,"loss":0.03}"#
    ));
    assert!(refused::<DoubleReedControls>(
        r#"{"frequency":87.0,"reed":{"aperture":0.3,"recovery":2.0},"apex":0.3,"loss":0.03}"#
    ));
    // A field left out is not defaulted.
    assert!(refused::<DoubleReedControls>(
        r#"{"frequency":87.0,"apex":0.3,"loss":0.03}"#
    ));
}

#[test]
fn the_hammer_and_struck_string_values_round_trip_and_refuse_what_is_outside_their_range() {
    macro_rules! check {
        ($t:ty, $good:expr, $($bad:expr),+) => {
            let value = <$t>::new($good).unwrap();
            assert_eq!(round_trip(&value), value);
            $(assert!(refused::<$t>($bad), $bad);)+
        };
    }
    check!(StrikeSpeed, 2.5, "-0.1", "10.5", "null");
    check!(HammerMass, 9e-3, "0.0", "0.2");
    check!(FeltStiffness, 4e9, "1.0", "1e17");
    check!(FeltExponent, 3.0, "0.9", "5.1");
    check!(FeltHysteresis, 0.9, "-0.1", "1.0");
    check!(FeltRelaxation, Seconds::new(1e-5), "-1.0", "0.02");
    check!(StringImpedance, 2.0, "0.0", "2e5");
    check!(StrikePosition, 0.125, "0.0", "0.6");
    check!(BridgeAdmittance, 0.001, "-0.1", "1.5");
    let hammer = HammerControls {
        mass: HammerMass::new(7e-3).unwrap(),
        felt: Felt {
            hysteresis: FeltHysteresis::new(0.9).unwrap(),
            ..Felt::DEFAULT
        },
    };
    assert_eq!(round_trip(&hammer), hammer);
    let note = StruckControls {
        frequency: Hz::new(440.0),
        detune: [Cents::new(-1.0), Cents::new(1.0), Cents::new(0.25)],
        decay: crate::StringDecay::Unbounded,
        ..StruckControls::DEFAULT
    };
    assert_eq!(round_trip(&note), note);
    let times = crate::StringDecay::piano_at(Hz::new(440.0));
    assert_eq!(round_trip(&times), times);
    let crate::StringDecay::Times { high, .. } = times else {
        panic!("{times:?}");
    };
    let loss = crate::StringLoss::Fitted { high };
    assert_eq!(round_trip(&loss), loss);
    for count in [StringCount::One, StringCount::Two, StringCount::Three] {
        assert_eq!(round_trip(&count), count);
    }
    // A decay left out is not read as no limit.
    let admittance = Bridge::Admittance(BridgeAdmittance::new(0.001).unwrap());
    assert_eq!(round_trip(&admittance), admittance);
    for missing in ["decay", "bridge"] {
        let mut value = serde_json::to_value(note).unwrap();
        value.as_object_mut().unwrap().remove(missing);
        assert!(
            serde_json::from_value::<StruckControls>(value).is_err(),
            "{missing}"
        );
    }
}
