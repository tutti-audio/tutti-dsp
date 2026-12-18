//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use core::num::NonZeroUsize;

use serde::Deserialize;
use tutti_buffers::ChannelCount;
use tutti_dsp_delay_line::{DelayTime, InterpolationMode, LagrangeOrder};
use tutti_units::{Feedback, Hz, Normalized, Phase, SampleRate, Samples, Seconds};

use crate::{ModulatedDelayLayout, PhaserControls, PhaserLayout, Sweep, SweepRange};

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
fn a_sweep_round_trips_and_refuses_a_feedback_outside_its_range() {
    for sweep in [Sweep::DEFAULT, Sweep::CHORUS, Sweep::FLANGER] {
        assert_eq!(round_trip(&sweep), sweep);
    }
    let vibrato = Sweep {
        centre: Seconds::new(0.002),
        depth: Seconds::new(0.0005),
        rate: Hz::new(5.0),
        feedback: Feedback::NEUTRAL,
    };
    assert_eq!(round_trip(&vibrato), vibrato);
    assert!(refused::<Sweep>(
        r#"{"centre":0.01,"depth":0.005,"rate":1.0,"feedback":1.5}"#
    ));
    assert!(refused::<Sweep>(
        r#"{"centre":0.01,"depth":0.005,"rate":1.0}"#
    ));
}

#[test]
fn the_phaser_controls_round_trip_and_refuse_a_depth_outside_its_range() {
    let controls = PhaserControls {
        rate: Hz::new(-0.75),
        depth: Normalized::new(0.8).unwrap(),
        feedback: Feedback::new(0.9).unwrap(),
    };
    assert_eq!(round_trip(&controls), controls);
    assert_eq!(
        round_trip(&PhaserControls::DEFAULT),
        PhaserControls::DEFAULT
    );
    assert!(refused::<PhaserControls>(
        r#"{"rate":0.3,"depth":2.0,"feedback":0.5}"#
    ));
    assert!(refused::<PhaserControls>(
        r#"{"rate":0.3,"depth":0.5,"feedback":-2.0}"#
    ));
}

#[test]
fn a_sweep_range_round_trips_and_refuses_what_its_constructor_refuses() {
    let range = SweepRange::new(Hz::new(120.0), Hz::new(9_000.0)).unwrap();
    assert_eq!(round_trip(&range), range);
    assert_eq!(round_trip(&SweepRange::DEFAULT), SweepRange::DEFAULT);
    // A bottom of zero or below, a bottom above the top, and a bound that is not a number.
    for json in [
        r#"{"min":0.0,"max":1000.0}"#,
        r#"{"min":-5.0,"max":1000.0}"#,
        r#"{"min":2000.0,"max":1000.0}"#,
        r#"{"min":null,"max":1000.0}"#,
        r#"{"min":100.0}"#,
    ] {
        assert!(refused::<SweepRange>(json), "{json}");
    }
}

#[test]
fn a_modulated_delay_layout_round_trips() {
    let longest = DelayTime::new(Seconds::new(0.05)).unwrap();
    let plain = ModulatedDelayLayout::new(
        ChannelCount::STEREO,
        SampleRate::HZ_48000,
        longest,
        Samples::new(240),
    );
    assert_eq!(round_trip(&plain), plain);
    let full = plain
        .with_spread(Phase::new(0.25).unwrap())
        .with_interpolation(InterpolationMode::Lagrange(LagrangeOrder::MID));
    assert_eq!(round_trip(&full), full);
    let value = serde_json::to_value(plain).unwrap();
    let with = |field: &str, replacement: serde_json::Value| {
        let mut value = value.clone();
        value[field] = replacement;
        serde_json::from_value::<ModulatedDelayLayout>(value)
    };
    // The longest delay is a `DelayTime`, and the spread a `Phase`.
    assert!(with("longest", serde_json::json!(0.0)).is_err());
    assert!(with("spread", serde_json::json!(1.5)).is_err());
    assert!(with("interpolation", serde_json::json!("Cubic")).is_err());
}

#[test]
fn a_phaser_layout_round_trips_through_its_constructor_and_refuses_a_top_above_the_ceiling() {
    let layout = PhaserLayout::new(
        ChannelCount::STEREO,
        SampleRate::HZ_48000,
        NonZeroUsize::new(6).unwrap(),
        SweepRange::new(Hz::new(150.0), Hz::new(21_600.0)).unwrap(),
        Samples::new(480),
    )
    .unwrap()
    .with_spread(Phase::new(0.5).unwrap());
    assert_eq!(round_trip(&layout), layout);

    let value = serde_json::to_value(layout).unwrap();
    let with = |field: &str, replacement: serde_json::Value| {
        let mut value = value.clone();
        value[field] = replacement;
        serde_json::from_value::<PhaserLayout>(value)
    };
    // The same range at a lower rate is above the ceiling of that rate.
    let low_rate = serde_json::to_value(SampleRate::HZ_44100).unwrap();
    let high_top = serde_json::json!({"min": 150.0, "max": 21_600.0});
    assert!(with("sample_rate", low_rate.clone()).is_err());
    assert!(with("range", high_top).is_ok());
    // Zero stages is not a `NonZeroUsize`.
    assert!(with("stages", serde_json::json!(0)).is_err());
    assert!(with("spread", serde_json::json!(-1.0)).is_err());
}
