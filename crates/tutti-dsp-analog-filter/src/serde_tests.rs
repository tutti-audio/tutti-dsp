//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_units::{Drive, Hz, Mix, Normalized, Resonance};

use crate::{
    DiodeLadderControls, DiodeSaturation, LadderControls, LadderSaturation, LadderType,
    SallenKeyControls, SallenKeyMode, SallenKeySaturation, SaturatedSvfControls,
    SaturatedSvfDamping, SaturatedSvfOutput,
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
fn the_vocabularies_round_trip_and_refuse_an_unknown_name() {
    for ladder_type in [
        LadderType::LP12,
        LadderType::LP24,
        LadderType::HP12,
        LadderType::HP24,
    ] {
        assert_eq!(round_trip(&ladder_type), ladder_type);
    }
    assert!(refused::<LadderType>(r#""BP12""#));
    for saturation in [
        LadderSaturation::Linear,
        LadderSaturation::Input,
        LadderSaturation::PerStage,
    ] {
        assert_eq!(round_trip(&saturation), saturation);
    }
    assert!(refused::<LadderSaturation>(r#""Output""#));
    for saturation in [DiodeSaturation::Linear, DiodeSaturation::Tanh] {
        assert_eq!(round_trip(&saturation), saturation);
    }
    assert!(refused::<DiodeSaturation>(r#""Asinh""#));
    for mode in [
        SallenKeyMode::LowPass,
        SallenKeyMode::BandPass,
        SallenKeyMode::HighPass,
    ] {
        assert_eq!(round_trip(&mode), mode);
    }
    assert!(refused::<SallenKeyMode>(r#""Notch""#));
    for saturation in [
        SallenKeySaturation::Linear,
        SallenKeySaturation::Asinh {
            linear_part: Normalized::new(0.25).unwrap(),
        },
    ] {
        assert_eq!(round_trip(&saturation), saturation);
    }
    assert!(refused::<SallenKeySaturation>(
        r#"{"Asinh":{"linear_part":1.5}}"#
    ));
    assert!(refused::<SallenKeySaturation>(r#"{"Asinh":{}}"#));
    for output in [
        SaturatedSvfOutput::Morph(Mix::new(0.75).unwrap()),
        SaturatedSvfOutput::BandPass,
    ] {
        assert_eq!(round_trip(&output), output);
    }
    assert!(refused::<SaturatedSvfOutput>(r#"{"Morph":2.0}"#));
    for damping in [SaturatedSvfDamping::Linear, SaturatedSvfDamping::Sinh] {
        assert_eq!(round_trip(&damping), damping);
    }
    assert!(refused::<SaturatedSvfDamping>(r#""Tanh""#));
}

#[test]
fn the_ladder_controls_round_trip_and_refuse_a_resonance_outside_its_range() {
    for ladder_type in [LadderType::LP24, LadderType::HP12] {
        let controls = LadderControls {
            ladder_type,
            cutoff: Hz::new(1_250.0),
            resonance: Resonance::new(0.75).unwrap(),
            drive: Drive::new(2.5),
            saturation: LadderSaturation::PerStage,
        };
        assert_eq!(round_trip(&controls), controls);
    }
    assert!(refused::<LadderControls>(
        r#"{"ladder_type":"LP24","cutoff":1000.0,"resonance":1.5,"drive":1.0,"saturation":"Linear"}"#
    ));
    assert!(refused::<LadderControls>(
        r#"{"ladder_type":"LP24","cutoff":1000.0,"resonance":0.5,"drive":1.0}"#
    ));
    let diode = DiodeLadderControls {
        cutoff: Hz::new(800.0),
        resonance: Resonance::new(0.5).unwrap(),
        drive: Drive::new(1.5),
        saturation: DiodeSaturation::Tanh,
    };
    assert_eq!(round_trip(&diode), diode);
    assert!(refused::<DiodeLadderControls>(
        r#"{"cutoff":800.0,"resonance":-0.5,"drive":1.0,"saturation":"Tanh"}"#
    ));
}

#[test]
fn the_sallen_key_and_saturated_svf_controls_round_trip() {
    let sallen_key = SallenKeyControls {
        mode: SallenKeyMode::BandPass,
        cutoff: Hz::new(2_000.0),
        resonance: Resonance::new(0.625).unwrap(),
        drive: Drive::new(3.0),
        saturation: SallenKeySaturation::Asinh {
            linear_part: Normalized::new(0.5).unwrap(),
        },
    };
    assert_eq!(round_trip(&sallen_key), sallen_key);
    assert!(refused::<SallenKeyControls>(
        r#"{"mode":"LowPass","cutoff":2000.0,"resonance":2.0,"drive":1.0,"saturation":"Linear"}"#
    ));
    let svf = SaturatedSvfControls {
        output: SaturatedSvfOutput::Morph(Mix::new(0.25).unwrap()),
        cutoff: Hz::new(440.0),
        resonance: Resonance::new(0.875).unwrap(),
        drive: Drive::new(0.5),
        saturation: SaturatedSvfDamping::Sinh,
    };
    assert_eq!(round_trip(&svf), svf);
    assert!(refused::<SaturatedSvfControls>(
        r#"{"output":"BandPass","cutoff":440.0,"resonance":0.5,"drive":1.0,"saturation":"Hard"}"#
    ));
}
