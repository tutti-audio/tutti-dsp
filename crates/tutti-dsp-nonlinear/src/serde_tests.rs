// The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use serde::de::value::{Error as ValueError, SeqDeserializer};
use tutti_units::{Db, Drive, Gain, Hz, Normalized};

use crate::{
    Antialiasing, ChebyshevCurve, ClipperDrive, Curve, DiodeClipperControls, FoldLoad,
    HarmonicCount, HysteresisControls, HysteresisDrive, HysteresisMaterial, LockhartFold,
    MAX_HARMONICS, SecondOrderCurve, TubeDrive, TubeStageControls, Waveshape, WaveshaperControls,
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

const CURVES: [Curve; 8] = [
    Curve::Tanh,
    Curve::Atan,
    Curve::Softsign,
    Curve::HardClip,
    Curve::TriangleFold,
    Curve::Crush,
    Curve::SoftCrush,
    Curve::TanhClip,
];

#[test]
fn every_curve_and_order_round_trips_and_an_unknown_name_is_refused() {
    for curve in CURVES {
        assert_eq!(round_trip(&curve), curve);
    }
    assert!(refused::<Curve>(r#""Sine""#));
    for order in [
        Antialiasing::Off,
        Antialiasing::FirstOrder,
        Antialiasing::SecondOrder,
    ] {
        assert_eq!(round_trip(&order), order);
    }
    assert!(refused::<Antialiasing>(r#""ThirdOrder""#));
    for curve in [SecondOrderCurve::HardClip, SecondOrderCurve::Softsign] {
        assert_eq!(round_trip(&curve), curve);
    }
    // The curves without a second order are not named by `SecondOrderCurve`.
    assert!(refused::<SecondOrderCurve>(r#""Tanh""#));
}

#[test]
fn a_shape_round_trips_in_every_form_and_refuses_a_second_order_that_does_not_exist() {
    for curve in CURVES {
        let shape = Waveshape::new(curve);
        assert_eq!(round_trip(&shape), shape);
        assert_eq!(
            round_trip(&shape.with_first_order_antialiasing()),
            shape.with_first_order_antialiasing()
        );
    }
    for curve in [SecondOrderCurve::HardClip, SecondOrderCurve::Softsign] {
        let shape = Waveshape::second_order(curve);
        assert_eq!(round_trip(&shape), shape);
    }
    let saved =
        serde_json::to_string(&Waveshape::second_order(SecondOrderCurve::Softsign)).unwrap();
    assert_eq!(saved, r#"{"SecondOrder":"Softsign"}"#);
    assert!(refused::<Waveshape>(r#"{"SecondOrder":"Tanh"}"#));
    assert!(refused::<Waveshape>(r#"{"ThirdOrder":"Tanh"}"#));
}

#[test]
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    let drive = ClipperDrive::new(Db::new(-12.0)).unwrap();
    assert_eq!(round_trip(&drive), drive);
    // The last is silence, which is a level but no drive.
    for json in ["61.0", "-60.5", "\"loud\"", "\"-inf\""] {
        assert!(refused::<ClipperDrive>(json), "{json}");
    }
    let drive = TubeDrive::new(Db::new(30.0)).unwrap();
    assert_eq!(round_trip(&drive), drive);
    for json in ["30.5", "-61.0"] {
        assert!(refused::<TubeDrive>(json), "{json}");
    }
    let drive = HysteresisDrive::new(Db::new(-24.0)).unwrap();
    assert_eq!(round_trip(&drive), drive);
    for json in ["18.5", "-24.5"] {
        assert!(refused::<HysteresisDrive>(json), "{json}");
    }
    let load = FoldLoad::new(10_000.0).unwrap();
    assert_eq!(round_trip(&load), load);
    for json in ["999.0", "50001.0"] {
        assert!(refused::<FoldLoad>(json), "{json}");
    }
    for count in [1, 16] {
        let count = HarmonicCount::new(count).unwrap();
        assert_eq!(round_trip(&count), count);
    }
    for json in ["0", "17"] {
        assert!(refused::<HarmonicCount>(json), "{json}");
    }
}

#[test]
fn the_controls_the_material_and_the_fold_round_trip() {
    let controls = DiodeClipperControls {
        cutoff: Hz::new(1_200.0),
        drive: ClipperDrive::new(Db::new(24.0)).unwrap(),
    };
    assert_eq!(round_trip(&controls), controls);
    assert_eq!(
        round_trip(&DiodeClipperControls::DEFAULT),
        DiodeClipperControls::DEFAULT
    );
    assert_eq!(
        round_trip(&TubeStageControls::DEFAULT),
        TubeStageControls::DEFAULT
    );
    assert_eq!(
        round_trip(&HysteresisControls::DEFAULT),
        HysteresisControls::DEFAULT
    );
    let waveshaper = WaveshaperControls {
        drive: Drive::new(3.5),
    };
    assert_eq!(round_trip(&waveshaper), waveshaper);
    let material = HysteresisMaterial {
        saturation: Normalized::new(0.35).unwrap(),
        coercivity: Normalized::new(1.0).unwrap(),
    };
    assert_eq!(round_trip(&material), material);
    assert_eq!(
        round_trip(&HysteresisMaterial::default()),
        HysteresisMaterial::default()
    );
    let fold = LockhartFold::new(FoldLoad::new(22_000.0).unwrap());
    assert_eq!(round_trip(&fold), fold);
    // A drive outside the range of its type, in a control.
    assert!(refused::<TubeStageControls>(r#"{"drive":31.0}"#));
    assert!(refused::<HysteresisMaterial>(
        r#"{"saturation":1.5,"coercivity":0.5}"#
    ));
    assert!(refused::<LockhartFold>(r#"500.0"#));
}

#[test]
fn a_chebyshev_curve_round_trips_and_refuses_what_its_constructor_refuses() {
    let weights = [0.5, 0.0, -0.25, 0.125].map(Gain::new);
    let curve = ChebyshevCurve::try_from(&weights[..]).unwrap();
    assert_eq!(round_trip(&curve), curve);
    assert_eq!(
        serde_json::to_string(&curve).unwrap(),
        "[0.5,0.0,-0.25,0.125]"
    );
    let full = ChebyshevCurve::try_from(&[Gain::UNITY; MAX_HARMONICS][..]).unwrap();
    assert_eq!(round_trip(&full), full);
    // The count of a read curve is the length of the list.
    assert_eq!(round_trip(&curve).count().get(), 4);

    assert!(refused::<ChebyshevCurve>("[]"));
    let too_many = format!("[{}]", vec!["0.5"; MAX_HARMONICS + 1].join(","));
    assert!(refused::<ChebyshevCurve>(&too_many));
    assert!(refused::<ChebyshevCurve>(r#"{"count":1}"#));
    // JSON has no NaN or infinity, so the weights come from a sequence of floats.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let read = ChebyshevCurve::deserialize(SeqDeserializer::<_, ValueError>::new(
            [0.5, bad].into_iter(),
        ));
        assert!(read.is_err(), "{bad}");
    }
}
