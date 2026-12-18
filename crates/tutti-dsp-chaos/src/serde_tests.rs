//! The `serde` feature: parameters round-trip and refuse a value outside their range; the maps and
//! flows built from them round-trip and refuse a bad parameter.

use serde::Deserialize;
use serde::de::IntoDeserializer;
use serde::de::value::{Error as ValueError, F64Deserializer};

use crate::{
    Coefficient, Henon, HenonA, HenonB, Logistic, LogisticRate, Lorenz, Rossler, StepSize,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

fn nan() -> F64Deserializer<ValueError> {
    f64::NAN.into_deserializer()
}

#[test]
fn the_parameters_round_trip_at_their_edges() {
    assert_eq!(round_trip(&LogisticRate::new(4.0).unwrap()).get(), 4.0);
    assert_eq!(round_trip(&LogisticRate::new(0.0).unwrap()).get(), 0.0);
    assert_eq!(round_trip(&HenonA::new(1.4).unwrap()).get(), 1.4);
    assert_eq!(round_trip(&HenonB::new(1.0).unwrap()).get(), 1.0);
    assert_eq!(round_trip(&Coefficient::new(1000.0).unwrap()).get(), 1000.0);
    assert_eq!(round_trip(&StepSize::new(0.1).unwrap()).get(), 0.1);
}

#[test]
fn a_parameter_refuses_a_value_outside_its_range() {
    assert!(serde_json::from_str::<LogisticRate>("4.1").is_err());
    assert!(serde_json::from_str::<LogisticRate>("-0.1").is_err());
    assert!(serde_json::from_str::<HenonA>("2.1").is_err());
    assert!(serde_json::from_str::<HenonB>("1.1").is_err());
    assert!(serde_json::from_str::<Coefficient>("0.0").is_err());
    assert!(serde_json::from_str::<Coefficient>("1000.5").is_err());
    assert!(serde_json::from_str::<StepSize>("0.0").is_err());
    assert!(serde_json::from_str::<StepSize>("0.11").is_err());
}

#[test]
fn a_parameter_refuses_a_nan() {
    assert!(LogisticRate::deserialize(nan()).is_err());
    assert!(HenonA::deserialize(nan()).is_err());
    assert!(HenonB::deserialize(nan()).is_err());
    assert!(Coefficient::deserialize(nan()).is_err());
    assert!(StepSize::deserialize(nan()).is_err());
}

#[test]
fn the_maps_and_flows_round_trip() {
    let logistic = Logistic::new(LogisticRate::new(3.9).unwrap());
    assert_eq!(round_trip(&logistic), logistic);
    let henon = Henon::new(HenonA::new(1.4).unwrap(), HenonB::new(0.3).unwrap());
    assert_eq!(round_trip(&henon), henon);
    assert_eq!(round_trip(&Lorenz::classical()), Lorenz::classical());
    assert_eq!(round_trip(&Rossler::classical()), Rossler::classical());
}

#[test]
fn a_map_or_flow_refuses_a_bad_parameter() {
    assert!(serde_json::from_str::<Logistic>(r#"{"rate":5.0}"#).is_err());
    assert!(serde_json::from_str::<Henon>(r#"{"a":1.4,"b":2.0}"#).is_err());
    assert!(serde_json::from_str::<Lorenz>(r#"{"sigma":10.0,"rho":0.0,"beta":2.0}"#).is_err());
    assert!(serde_json::from_str::<Rossler>(r#"{"a":0.2,"b":0.2}"#).is_err());
}
