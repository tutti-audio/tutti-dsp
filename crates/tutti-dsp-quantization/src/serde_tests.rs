//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use serde::de::value::{Error as ValueError, MapDeserializer, SeqDeserializer};
use tutti_units::{BitDepth, HoldFactor};

use crate::{BitCrusherControls, DitherShape, NoiseShaping, SigmaDeltaOrder};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_dither_shapes_round_trip() {
    for shape in [
        DitherShape::Rectangular,
        DitherShape::Triangular,
        DitherShape::HighPassTriangular,
    ] {
        assert_eq!(round_trip(&shape), shape);
    }
    assert!(serde_json::from_str::<DitherShape>("\"Gaussian\"").is_err());
}

#[test]
fn the_sigma_delta_order_round_trips_and_refuses_a_value_outside_its_range() {
    for order in 1..=4 {
        let order = SigmaDeltaOrder::new(order).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    assert!(serde_json::from_str::<SigmaDeltaOrder>("0").is_err());
    assert!(serde_json::from_str::<SigmaDeltaOrder>("5").is_err());
    assert!(serde_json::from_str::<SigmaDeltaOrder>("256").is_err());
    assert!(serde_json::from_str::<SigmaDeltaOrder>("-1").is_err());
}

#[test]
fn the_bit_crusher_controls_round_trip() {
    let controls = BitCrusherControls {
        bits: BitDepth::new(5.5).unwrap(),
        hold: HoldFactor::new(3.0).unwrap(),
    };
    assert_eq!(round_trip(&controls), controls);
    assert_eq!(
        round_trip(&BitCrusherControls::DEFAULT),
        BitCrusherControls::DEFAULT
    );
}

#[test]
fn the_bit_crusher_controls_refuse_a_value_outside_a_range() {
    let read = |json: &str| serde_json::from_str::<BitCrusherControls>(json);
    assert!(read(r#"{"bits":8.0,"hold":1.0}"#).is_ok());
    assert!(read(r#"{"bits":-1.0,"hold":1.0}"#).is_err());
    assert!(read(r#"{"bits":1000.0,"hold":1.0}"#).is_err());
    assert!(read(r#"{"bits":8.0,"hold":0.0}"#).is_err());
    assert!(read(r#"{"bits":8.0}"#).is_err());
}

#[test]
fn a_noise_shaping_filter_round_trips() {
    for taps in [&[-1.0][..], &[-4.0, 6.0, -4.0, 1.0], &[0.1, -0.25, 1e-300]] {
        let shaping = NoiseShaping::from_taps(taps).unwrap();
        let back = round_trip(&shaping);
        assert_eq!(back, shaping);
        assert_eq!(back.taps(), taps);
    }
    let designed = NoiseShaping::sigma_delta(SigmaDeltaOrder::new(3).unwrap());
    assert_eq!(round_trip(&designed), designed);
}

#[test]
fn a_noise_shaping_filter_refuses_no_taps() {
    assert!(serde_json::from_str::<NoiseShaping>(r#"{"taps":[]}"#).is_err());
    assert!(serde_json::from_str::<NoiseShaping>("{}").is_err());
    assert!(serde_json::from_str::<NoiseShaping>(r#"{"taps":["x"]}"#).is_err());
}

#[test]
fn a_noise_shaping_filter_refuses_a_non_finite_tap() {
    let read = |taps: [f64; 3]| {
        let fields = [(
            "taps",
            SeqDeserializer::<_, ValueError>::new(taps.into_iter()),
        )];
        NoiseShaping::deserialize(MapDeserializer::<_, ValueError>::new(fields.into_iter()))
    };
    assert!(read([-1.0, 0.5, 0.25]).is_ok());
    assert!(read([-1.0, f64::NAN, 0.25]).is_err());
    assert!(read([f64::INFINITY, 0.5, 0.25]).is_err());
    assert!(read([-1.0, 0.5, f64::NEG_INFINITY]).is_err());
}
