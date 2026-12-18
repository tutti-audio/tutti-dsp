//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_music::PitchClassSet;
use tutti_units::{Amplitude, Normalized, PositiveHz};

use crate::{
    ChordConfig, ChordTemplates, ChromaConfig, HarmonicCount, HarmonicDecay, KeyProfile, PeakFloor,
    SelfTransition, Sharpness,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_range_types_round_trip_at_their_ends() {
    for n in [1, 4, 16] {
        let count = HarmonicCount::new(n).unwrap();
        assert_eq!(round_trip(&count), count);
    }
    for x in [0.01, 0.6, 1.0] {
        let decay = HarmonicDecay::new(x).unwrap();
        assert_eq!(round_trip(&decay), decay);
    }
    for x in [-120.0, -40.0, 0.0] {
        let floor = PeakFloor::new(x).unwrap();
        assert_eq!(round_trip(&floor), floor);
    }
    for x in [0.001, 0.9, 0.999] {
        let stay = SelfTransition::new(x).unwrap();
        assert_eq!(round_trip(&stay), stay);
    }
    for x in [0.01, 8.0, 100.0] {
        let sharpness = Sharpness::new(x).unwrap();
        assert_eq!(round_trip(&sharpness), sharpness);
    }
}

#[test]
fn the_range_types_refuse_a_value_outside_their_range() {
    for json in ["0", "17", "-1", "1.5", "\"4\""] {
        assert!(
            serde_json::from_str::<HarmonicCount>(json).is_err(),
            "{json}"
        );
    }
    for json in ["0.0", "0.009", "1.01", "-0.5"] {
        assert!(
            serde_json::from_str::<HarmonicDecay>(json).is_err(),
            "{json}"
        );
    }
    for json in ["-120.5", "0.5", "10.0"] {
        assert!(serde_json::from_str::<PeakFloor>(json).is_err(), "{json}");
    }
    for json in ["0.0", "0.0009", "1.0", "-0.5"] {
        assert!(
            serde_json::from_str::<SelfTransition>(json).is_err(),
            "{json}"
        );
    }
    for json in ["0.0", "0.009", "100.5", "-8.0"] {
        assert!(serde_json::from_str::<Sharpness>(json).is_err(), "{json}");
    }
}

#[test]
fn the_key_profiles_round_trip_by_name() {
    for profile in [KeyProfile::Krumhansl, KeyProfile::Temperley] {
        assert_eq!(round_trip(&profile), profile);
    }
    assert_eq!(
        serde_json::to_string(&KeyProfile::Temperley).unwrap(),
        r#""Temperley""#
    );
    assert!(serde_json::from_str::<KeyProfile>(r#""Albrecht""#).is_err());
}

#[test]
fn the_configs_round_trip() {
    let chord = ChordConfig {
        self_transition: SelfTransition::new(0.95).unwrap(),
        sharpness: Sharpness::new(12.0).unwrap(),
    };
    assert_eq!(round_trip(&chord), chord);
    assert_eq!(round_trip(&ChordConfig::default()), ChordConfig::default());

    let chroma = ChromaConfig {
        band_min: PositiveHz::new(60.0).unwrap(),
        band_max: PositiveHz::new(4_000.0).unwrap(),
        harmonics: HarmonicCount::new(6).unwrap(),
        harmonic_decay: HarmonicDecay::new(0.5).unwrap(),
        peak_floor: PeakFloor::new(-60.0).unwrap(),
        silence: Amplitude::new(0.001).unwrap(),
    };
    assert_eq!(round_trip(&chroma), chroma);
    assert_eq!(
        round_trip(&ChromaConfig::default()),
        ChromaConfig::default()
    );
}

#[test]
fn a_config_refuses_a_broken_field_or_a_missing_one() {
    let chord = |stay: &str, sharpness: &str| {
        serde_json::from_str::<ChordConfig>(&format!(
            r#"{{"self_transition":{stay},"sharpness":{sharpness}}}"#
        ))
    };
    assert!(chord("0.9", "8.0").is_ok());
    assert!(chord("1.0", "8.0").is_err());
    assert!(chord("0.9", "0.0").is_err());
    assert!(serde_json::from_str::<ChordConfig>(r#"{"sharpness":8.0}"#).is_err());

    let chroma = |min: &str, harmonics: &str| {
        serde_json::from_str::<ChromaConfig>(&format!(
            r#"{{"band_min":{min},"band_max":5000.0,"harmonics":{harmonics},"harmonic_decay":0.6,"peak_floor":-40.0,"silence":0.01}}"#
        ))
    };
    assert!(chroma("100.0", "4").is_ok());
    assert!(chroma("0.0", "4").is_err());
    assert!(chroma("-100.0", "4").is_err());
    assert!(chroma("100.0", "0").is_err());
}

fn shape(bits: u16) -> PitchClassSet {
    PitchClassSet::new(bits).unwrap()
}

#[test]
fn a_chord_table_round_trips() {
    let triads = ChordTemplates::triads();
    assert_eq!(round_trip(&triads), triads);
    let sevenths = ChordTemplates::new(
        &[
            shape(0b0100_1001_0001),
            shape(0b0100_0100_1001),
            shape(0b0001),
        ],
        Normalized::new(0.7).unwrap(),
    )
    .unwrap();
    let back = round_trip(&sevenths);
    assert_eq!(back, sevenths);
    assert_eq!(back.states(), 37);
}

#[test]
fn a_chord_table_refuses_what_new_refuses() {
    let read = |json: &str| serde_json::from_str::<ChordTemplates>(json);
    assert!(read(r#"{"shapes":[145],"no_chord":0.85}"#).is_ok());
    // No shapes, an empty shape, and a score outside `0..=1`.
    assert!(read(r#"{"shapes":[],"no_chord":0.85}"#).is_err());
    assert!(read(r#"{"shapes":[145,0],"no_chord":0.85}"#).is_err());
    assert!(read(r#"{"shapes":[145],"no_chord":1.5}"#).is_err());
    // A shape with a class beyond the twelfth, and a missing field.
    assert!(read(r#"{"shapes":[4096],"no_chord":0.85}"#).is_err());
    assert!(read(r#"{"shapes":[145]}"#).is_err());
    // More shapes than a `u16` counts states for.
    let many = |n: usize| {
        format!(
            r#"{{"shapes":[{}],"no_chord":0.5}}"#,
            vec!["1"; n].join(",")
        )
    };
    assert!(read(&many(5_461)).is_ok());
    assert!(read(&many(5_462)).is_err());
}
