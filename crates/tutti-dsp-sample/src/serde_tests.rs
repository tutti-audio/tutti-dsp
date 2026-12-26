//! The `serde` feature: each saved type comes back equal under the names it saves as, and each
//! invalid value is refused.

use core::fmt::Debug;
use core::num::{NonZeroU32, NonZeroUsize};

use serde::Serialize;
use serde::de::DeserializeOwned;
use tutti_dsp_interpolation::FadeLaw;
use tutti_units::Samples;

use crate::{Crossfade, Direction, Loop, LoopMode, LoopType, ReadRate, SampleLayout};

/// `value` saves as exactly `json`, and `json` reads back as it.
fn saves_as<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: T, json: &str) {
    assert_eq!(serde_json::to_string(&value).unwrap(), json);
    assert_eq!(serde_json::from_str::<T>(json).unwrap(), value, "{json}");
}

/// Why reading `json` as a `T` was refused.
fn refusal<T: DeserializeOwned + Debug>(json: &str) -> String {
    serde_json::from_str::<T>(json).unwrap_err().to_string()
}

fn crossfade() -> Crossfade {
    Crossfade {
        frames: NonZeroUsize::new(8).unwrap(),
        law: FadeLaw::EqualPower,
    }
}

fn looped() -> Loop {
    Loop::new(Samples::new(100)..Samples::new(400))
        .unwrap()
        .with_type(LoopType::Backward)
        .unwrap()
        .with_crossfade(crossfade())
        .unwrap()
        .with_repeats(NonZeroU32::new(3).unwrap())
}

const LOOP: &str = r#"{"start":100,"end":400,"crossfade":{"frames":8,"law":"EqualPower"},"loop_type":"Backward","repeats":3}"#;

#[test]
fn each_type_saves_under_its_names_and_reads_back() {
    saves_as(crossfade(), r#"{"frames":8,"law":"EqualPower"}"#);
    saves_as(LoopType::Forward, r#""Forward""#);
    saves_as(LoopType::Alternating, r#""Alternating""#);
    saves_as(LoopType::Backward, r#""Backward""#);
    saves_as(Direction::Forward, r#""Forward""#);
    saves_as(Direction::Reverse, r#""Reverse""#);
    saves_as(looped(), LOOP);
    saves_as(LoopMode::NoLoop, r#""NoLoop""#);
    saves_as(
        LoopMode::Continuous(looped()),
        &format!(r#"{{"Continuous":{LOOP}}}"#),
    );
    saves_as(
        LoopMode::UntilRelease(looped()),
        &format!(r#"{{"UntilRelease":{LOOP}}}"#),
    );
    let layout = SampleLayout::new(Samples::new(1_000))
        .unwrap()
        .with_direction(Direction::Reverse)
        .unwrap()
        .with_region(Samples::new(10)..Samples::new(900))
        .unwrap()
        .with_loop(LoopMode::UntilRelease(looped()))
        .unwrap();
    saves_as(
        layout,
        &format!(
            r#"{{"frames":1000,"start":10,"end":900,"loop_mode":{{"UntilRelease":{LOOP}}},"direction":"Reverse"}}"#
        ),
    );
    saves_as(ReadRate::new(0.5).unwrap(), "0.5");
}

#[test]
fn a_value_the_builders_refuse_is_refused_with_their_error() {
    let loops = [
        (
            r#""start":4,"end":4,"crossfade":null,"loop_type":"Forward""#,
            "has no frame",
        ),
        (
            r#""start":0,"end":4,"crossfade":{"frames":5,"law":"EqualPower"},"loop_type":"Forward""#,
            "does not fit a loop of 4",
        ),
        (
            r#""start":0,"end":4,"crossfade":{"frames":2,"law":"EqualPower"},"loop_type":"Alternating""#,
            "no wrap to crossfade",
        ),
        (
            r#""start":0,"end":4,"crossfade":{"frames":0,"law":"EqualPower"},"loop_type":"Forward""#,
            "nonzero",
        ),
    ];
    for (fields, why) in loops {
        let error = refusal::<Loop>(&format!(r#"{{{fields},"repeats":null}}"#));
        assert!(error.contains(why), "{fields}: {error}");
    }
    let looped = r#"{"Continuous":{"start":2,"end":50,"crossfade":{"frames":8,"law":"EqualPower"},"loop_type":"Forward","repeats":null}}"#;
    let layouts = [
        (r#""start":5,"end":5,"loop_mode":"NoLoop""#, "has no frame"),
        (
            r#""start":0,"end":101,"loop_mode":"NoLoop""#,
            "past a sample of 100 frames",
        ),
        (
            &format!(r#""start":0,"end":40,"loop_mode":{looped}"#),
            "past a region ending at 40",
        ),
        (
            &format!(r#""start":60,"end":100,"loop_mode":{looped}"#),
            "before a region starting at 60",
        ),
        (
            &format!(r#""start":0,"end":100,"loop_mode":{looped}"#),
            "has a lead-in of 2",
        ),
    ];
    for (fields, why) in layouts {
        let error = refusal::<SampleLayout>(&format!(
            r#"{{"frames":100,{fields},"direction":"Forward"}}"#
        ));
        assert!(error.contains(why), "{fields}: {error}");
    }
    for json in ["0.0", "-1.0", "65537.0", "\"1.0\""] {
        assert!(serde_json::from_str::<ReadRate>(json).is_err(), "{json}");
    }
}

#[test]
fn a_type_without_a_default_requires_its_fields() {
    assert!(refusal::<Crossfade>(r#"{"frames":8}"#).contains("missing field `law`"));
    assert!(refusal::<Loop>("{}").contains("missing field `start`"));
    assert!(refusal::<SampleLayout>("{}").contains("missing field `frames`"));
}
