//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_units::{PositiveHz, SampleRate};

use crate::{
    PitchTransitionWidth, Pyin, PyinConfig, SwitchProbability, ThresholdMean, Yin, YinConfig,
    YinThreshold,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_range_types_round_trip_at_their_ends() {
    for x in [0.01, 0.1, 0.5] {
        let threshold = YinThreshold::new(x).unwrap();
        assert_eq!(round_trip(&threshold), threshold);
    }
    for x in [0.02, 0.1, 0.5] {
        let mean = ThresholdMean::new(x).unwrap();
        assert_eq!(round_trip(&mean), mean);
    }
    for x in [f64::MIN_POSITIVE, 0.01, 0.5] {
        let switch = SwitchProbability::new(x).unwrap();
        assert_eq!(round_trip(&switch), switch);
    }
    for x in [10.0, 250.0, 1_200.0] {
        let width = PitchTransitionWidth::new(x).unwrap();
        assert_eq!(round_trip(&width), width);
    }
}

#[test]
fn the_range_types_refuse_a_value_outside_their_range() {
    for json in ["0.0", "0.009", "0.51", "-0.1", "\"0.1\""] {
        assert!(
            serde_json::from_str::<YinThreshold>(json).is_err(),
            "{json}"
        );
    }
    for json in ["0.0", "0.019", "0.51", "-0.1"] {
        assert!(
            serde_json::from_str::<ThresholdMean>(json).is_err(),
            "{json}"
        );
    }
    for json in ["0.0", "-0.01", "0.51", "1.0"] {
        assert!(
            serde_json::from_str::<SwitchProbability>(json).is_err(),
            "{json}"
        );
    }
    for json in ["0.0", "9.9", "1200.5", "-250.0"] {
        assert!(
            serde_json::from_str::<PitchTransitionWidth>(json).is_err(),
            "{json}"
        );
    }
}

#[test]
fn the_configs_round_trip_and_build_the_same_detector() {
    let rate = SampleRate::new(44_100.0).unwrap();
    let yin = YinConfig::new(rate);
    let back = round_trip(&yin);
    assert_eq!(back, yin);
    assert_eq!(
        Yin::new(back).unwrap().frame_len(),
        Yin::new(yin).unwrap().frame_len()
    );

    let mut pyin = PyinConfig::new(SampleRate::new(16_000.0).unwrap());
    pyin.lowest = PositiveHz::new(80.0).unwrap();
    pyin.threshold_mean = ThresholdMean::new(0.2).unwrap();
    pyin.switch = SwitchProbability::new(0.05).unwrap();
    pyin.transition_width = PitchTransitionWidth::new(400.0).unwrap();
    let back = round_trip(&pyin);
    assert_eq!(back, pyin);
    assert_eq!(
        Pyin::new(back).unwrap().frame_len(),
        Pyin::new(pyin).unwrap().frame_len()
    );
}

#[test]
fn a_config_refuses_a_broken_field_or_a_missing_one() {
    let yin = |rate: &str, lowest: &str, highest: &str, threshold: &str| {
        serde_json::from_str::<YinConfig>(&format!(
            r#"{{"sample_rate":{rate},"lowest":{lowest},"highest":{highest},"threshold":{threshold}}}"#
        ))
    };
    assert!(yin("44100.0", "50.0", "2000.0", "0.1").is_ok());
    assert!(yin("0.0", "50.0", "2000.0", "0.1").is_err());
    assert!(yin("44100.0", "0.0", "2000.0", "0.1").is_err());
    assert!(yin("44100.0", "50.0", "-2000.0", "0.1").is_err());
    assert!(yin("44100.0", "50.0", "2000.0", "0.9").is_err());
    assert!(serde_json::from_str::<YinConfig>(r#"{"sample_rate":44100.0}"#).is_err());

    let pyin = |switch: &str, width: &str| {
        serde_json::from_str::<PyinConfig>(&format!(
            r#"{{"sample_rate":16000.0,"lowest":55.0,"highest":880.0,"threshold_mean":0.1,"switch":{switch},"transition_width":{width}}}"#
        ))
    };
    assert!(pyin("0.01", "250.0").is_ok());
    assert!(pyin("0.0", "250.0").is_err());
    assert!(pyin("0.01", "5.0").is_err());
}

#[test]
fn a_saved_band_out_of_order_is_refused_when_the_detector_is_built() {
    // The config has public fields, so it reads back as written; the detector refuses the band.
    let json = r#"{"sample_rate":44100.0,"lowest":2000.0,"highest":50.0,"threshold":0.1}"#;
    let config = serde_json::from_str::<YinConfig>(json).unwrap();
    assert!(Yin::new(config).is_err());
}
