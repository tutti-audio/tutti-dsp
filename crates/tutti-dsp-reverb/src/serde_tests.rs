//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use core::num::NonZeroUsize;

use serde::Deserialize;
use tutti_buffers::{ChannelCount, ChannelIndex};
use tutti_units::{
    AllPassCoefficient, Gain, Hz, Metres, Mix, Normalized, SampleRate, SampleSpan, Seconds, Speed,
};

use crate::{
    AllPass, Axis, Circulant, Dense, FdnControls, FdnLayout, FreeverbControls, Matrix, MaxDecay,
    PlateControls, PlateLayout, Position, Reflection, ReflectionOrder, ShoeboxRoom, SpringControls,
    SpringLayout, SpringLength, StageCount, Tap, VelvetDensity, VelvetLength, Wall,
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

fn metres(x: f64) -> Metres {
    Metres::new(x).unwrap()
}

#[test]
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    let decay = MaxDecay::new(Seconds::new(12.0)).unwrap();
    assert_eq!(round_trip(&decay), decay);
    assert_eq!(round_trip(&MaxDecay::DEFAULT), MaxDecay::DEFAULT);
    for json in ["0.01", "61.0", "0.0", "\"8\""] {
        assert!(refused::<MaxDecay>(json), "{json}");
    }
    for n in [1, 40, 512] {
        let stages = StageCount::new(n).unwrap();
        assert_eq!(round_trip(&stages), stages);
    }
    for json in ["0", "513", "-1", "\"4\""] {
        assert!(refused::<StageCount>(json), "{json}");
    }
    let length = SpringLength::new(Seconds::new(0.08)).unwrap();
    assert_eq!(round_trip(&length), length);
    for json in ["0.004", "1.5"] {
        assert!(refused::<SpringLength>(json), "{json}");
    }
    let density = VelvetDensity::new(Hz::new(4_000.0)).unwrap();
    assert_eq!(round_trip(&density), density);
    assert_eq!(round_trip(&VelvetDensity::DEFAULT), VelvetDensity::DEFAULT);
    for json in ["0.5", "20001.0"] {
        assert!(refused::<VelvetDensity>(json), "{json}");
    }
    let length = VelvetLength::new(Seconds::new(0.2)).unwrap();
    assert_eq!(round_trip(&length), length);
    for json in ["0.0", "1.5"] {
        assert!(refused::<VelvetLength>(json), "{json}");
    }
}

#[test]
fn every_matrix_round_trips() {
    let reflection = Reflection::new(&[1.0, 2.0, 3.0, -0.5]).unwrap();
    let circulant = Circulant::new(&[0.5, 0.5, 0.5, -0.5]).unwrap();
    let dense = Dense::new(2, &[0.6, -0.8, 0.8, 0.6]).unwrap();
    for matrix in [
        Matrix::Householder,
        Matrix::Hadamard,
        Matrix::Identity,
        Matrix::Reflection(reflection.clone()),
        Matrix::Circulant(circulant.clone()),
        Matrix::Dense(dense.clone()),
    ] {
        assert_eq!(round_trip(&matrix), matrix);
    }
    assert_eq!(round_trip(&reflection), reflection);
    assert_eq!(round_trip(&circulant), circulant);
    assert_eq!(round_trip(&dense), dense);
    // The reflection's scale is derived again from the vector, so the matrix acts as before.
    let mut before = [1.0f64, -1.0, 0.5, 2.0];
    let mut after = before;
    Matrix::Reflection(reflection.clone()).apply(&mut before);
    Matrix::Reflection(round_trip(&reflection)).apply(&mut after);
    assert_eq!(before, after);
    assert!(refused::<Matrix>(r#""Walsh""#));
}

#[test]
fn a_matrix_refuses_what_its_constructor_refuses() {
    // An empty vector, and a vector of length zero.
    assert!(refused::<Reflection>(r#"{"vector":[]}"#));
    assert!(refused::<Reflection>(r#"{"vector":[0.0,0.0]}"#));
    assert!(refused::<Matrix>(r#"{"Reflection":{"vector":[]}}"#));
    // A first row whose circulant is not orthogonal, and an empty one.
    assert!(refused::<Circulant>(r#"{"row":[1.0,1.0,0.0]}"#));
    assert!(refused::<Circulant>(r#"{"row":[]}"#));
    assert!(refused::<Matrix>(r#"{"Circulant":{"row":[0.9,0.9]}}"#));
    // More lines than a network has.
    let row = vec!["0.0"; crate::MAX_LINES + 1].join(",");
    assert!(refused::<Circulant>(&format!(r#"{{"row":[{row}]}}"#)));
    // A dense matrix of the wrong count of entries, one that is not orthogonal, and one of order 0.
    assert!(refused::<Dense>(r#"{"order":2,"entries":[1.0,0.0,0.0]}"#));
    assert!(refused::<Dense>(
        r#"{"order":2,"entries":[1.0,1.0,0.0,1.0]}"#
    ));
    assert!(refused::<Dense>(r#"{"order":0,"entries":[]}"#));
    assert!(refused::<Matrix>(
        r#"{"Dense":{"order":2,"entries":[2.0,0.0,0.0,2.0]}}"#
    ));
    // The orthogonality is checked against the matrix's tolerance, 1e-9.
    assert!(refused::<Dense>(
        r#"{"order":2,"entries":[1.000001,0.0,0.0,1.0]}"#
    ));
    assert!(!refused::<Dense>(
        r#"{"order":2,"entries":[1.0000000000001,0.0,0.0,1.0]}"#
    ));
}

#[test]
fn an_fdn_layout_round_trips() {
    let layout = FdnLayout::tuned(SampleRate::HZ_48000, 8)
        .with_matrix(Matrix::Hadamard)
        .with_width(ChannelCount::from_count(4))
        .with_max_decay(MaxDecay::new(Seconds::new(20.0)).unwrap())
        .with_crossover([Hz::new(250.0), Hz::new(3_500.0)]);
    assert_eq!(round_trip(&layout), layout);
    let plain = FdnLayout::new(vec![NonZeroUsize::new(997).unwrap()]);
    assert_eq!(round_trip(&plain), plain);
    // A length of zero is not a `NonZeroUsize`; a matrix is read through its own refusals.
    assert!(refused::<FdnLayout>(
        r#"{"lengths":[0],"matrix":"Householder","width":2,"max_decay":8.0,"crossover":[300.0,4000.0]}"#
    ));
    assert!(refused::<FdnLayout>(
        r#"{"lengths":[7],"matrix":{"Dense":{"order":1,"entries":[3.0]}},"width":2,"max_decay":8.0,"crossover":[300.0,4000.0]}"#
    ));
}

#[test]
fn the_fdn_controls_round_trip_with_a_decay_of_none_saved_as_null() {
    assert_eq!(round_trip(&FdnControls::DEFAULT), FdnControls::DEFAULT);
    let lossless = round_trip(&FdnControls::LOSSLESS);
    assert_eq!(lossless, FdnControls::LOSSLESS);
    let json = serde_json::to_value(FdnControls::LOSSLESS).unwrap();
    for field in ["low", "mid", "high"] {
        assert!(json[field].is_null(), "{field}");
    }
    assert!(json["size"].is_number());
    let controls = FdnControls {
        low: Some(Seconds::new(3.5)),
        mid: Some(Seconds::new(2.5)),
        high: Some(Seconds::new(0.75)),
        size: Mix::new(0.25).unwrap(),
        diffusion: Mix::new(0.75).unwrap(),
        depth: Mix::new(0.125).unwrap(),
        rate: Hz::new(0.75),
    };
    assert_eq!(round_trip(&controls), controls);
    // A field outside its range is the field type's refusal; a missing field is not defaulted.
    let with = |field: &str, replacement: serde_json::Value| {
        let mut value = serde_json::to_value(FdnControls::DEFAULT).unwrap();
        value[field] = replacement;
        serde_json::from_value::<FdnControls>(value)
    };
    assert!(with("size", serde_json::json!(1.5)).is_err());
    assert!(with("low", serde_json::json!("long")).is_err());
    // A decay of `null` is `None`, no limit; a time that is not finite and above zero is the
    // reverb's refusal at `retarget`, not the read's.
    assert_eq!(with("low", serde_json::Value::Null).unwrap().low, None);
    let mut value = serde_json::to_value(FdnControls::DEFAULT).unwrap();
    value.as_object_mut().unwrap().remove("low");
    assert!(serde_json::from_value::<FdnControls>(value).is_err());
}

#[test]
fn the_plate_spring_and_freeverb_settings_round_trip() {
    let layout = PlateLayout::new(MaxDecay::new(Seconds::new(30.0)).unwrap());
    assert_eq!(round_trip(&layout), layout);
    assert_eq!(round_trip(&PlateLayout::DEFAULT), PlateLayout::DEFAULT);
    let plate = PlateControls {
        decay: Some(Seconds::new(4.5)),
        damping: Mix::new(0.25).unwrap(),
        bandwidth: Hz::new(9_000.0),
        diffusion: Mix::new(0.5).unwrap(),
        depth: Mix::new(0.5).unwrap(),
        rate: Hz::new(2.0),
    };
    assert_eq!(round_trip(&plate), plate);
    let forever = PlateControls {
        decay: None,
        ..plate
    };
    assert_eq!(round_trip(&forever), forever);
    assert!(refused::<PlateControls>(
        r#"{"decay":1.0,"damping":2.0,"bandwidth":9000.0,"diffusion":0.5,"depth":0.5,"rate":1.0}"#
    ));

    let spring_layout = SpringLayout::DEFAULT
        .with_width(ChannelCount::from_count(3))
        .with_stages(StageCount::new(80).unwrap())
        .with_length(SpringLength::new(Seconds::new(0.06)).unwrap())
        .with_max_decay(MaxDecay::new(Seconds::new(10.0)).unwrap());
    assert_eq!(round_trip(&spring_layout), spring_layout);
    assert_eq!(round_trip(&SpringLayout::DEFAULT), SpringLayout::DEFAULT);
    assert!(refused::<SpringLayout>(
        r#"{"width":2,"stages":0,"length":0.04,"max_decay":8.0}"#
    ));
    let spring = SpringControls {
        decay: Some(Seconds::new(3.0)),
        tone: Hz::new(2_500.0),
        dispersion: Mix::new(0.75).unwrap(),
    };
    assert_eq!(round_trip(&spring), spring);
    let forever = SpringControls {
        decay: None,
        ..spring
    };
    assert_eq!(round_trip(&forever), forever);

    let free = FreeverbControls {
        room: Mix::new(0.75).unwrap(),
        damp: Mix::new(0.25).unwrap(),
    };
    assert_eq!(round_trip(&free), free);
    assert_eq!(
        round_trip(&FreeverbControls::DEFAULT),
        FreeverbControls::DEFAULT
    );
    assert!(refused::<FreeverbControls>(r#"{"room":-0.5,"damp":0.5}"#));
}

fn room() -> ShoeboxRoom {
    ShoeboxRoom::new(
        [metres(10.0), metres(8.0), metres(6.0)],
        Position::new(metres(3.0), metres(4.0), metres(2.0)),
        Position::new(metres(7.0), metres(1.0), metres(1.5)),
        Normalized::new(0.25).unwrap(),
    )
    .unwrap()
}

#[test]
fn a_shoebox_room_round_trips_through_its_constructor() {
    assert_eq!(round_trip(&room()), room());
    let full = room()
        .with_wall(Wall::LowX, Normalized::new(0.5).unwrap())
        .with_wall(Wall::HighZ, Normalized::new(0.0625).unwrap())
        .with_wall(Wall::HighY, Normalized::new(0.75).unwrap())
        .with_order(ReflectionOrder::Second)
        .with_speed(Speed::new(300.0).unwrap())
        .with_direct(true);
    assert_eq!(round_trip(&full), full);
    // Each wall's absorption comes back on its own wall.
    let rate = SampleRate::HZ_48000;
    assert_eq!(round_trip(&full).taps(rate), full.taps(rate));
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        assert_eq!(round_trip(&axis), axis);
    }
    for wall in [
        Wall::LowX,
        Wall::HighX,
        Wall::LowY,
        Wall::HighY,
        Wall::LowZ,
        Wall::HighZ,
    ] {
        assert_eq!(round_trip(&wall), wall);
    }
    assert!(refused::<Wall>(r#""Floor""#));
    assert!(refused::<ReflectionOrder>(r#""Third""#));

    let value = serde_json::to_value(room()).unwrap();
    let with = |field: &str, replacement: serde_json::Value| {
        let mut value = value.clone();
        value[field] = replacement;
        serde_json::from_value::<ShoeboxRoom>(value)
    };
    // A room with no extent, a source outside the room and a listener outside it.
    assert!(with("size", serde_json::json!([10.0, 0.0, 6.0])).is_err());
    let outside = serde_json::json!({"x": 11.0, "y": 1.0, "z": 1.0});
    assert!(with("source", outside.clone()).is_err());
    assert!(with("listener", outside).is_err());
    // An absorption past 1 and a list of the wrong length.
    assert!(
        with(
            "absorption",
            serde_json::json!([0.1, 0.1, 0.1, 0.1, 0.1, 1.5])
        )
        .is_err()
    );
    assert!(with("absorption", serde_json::json!([0.1, 0.1])).is_err());
    assert!(with("speed", serde_json::json!(-1.0)).is_err());
}

#[test]
fn a_tap_and_an_all_pass_round_trip() {
    let tap = Tap {
        delay: SampleSpan::new(123.5).unwrap(),
        gain: Gain::new(-0.5),
        channel: ChannelIndex::new(3).unwrap(),
    };
    assert_eq!(round_trip(&tap), tap);
    assert!(refused::<Tap>(r#"{"delay":-1.0,"gain":0.5,"channel":0}"#));
    assert!(refused::<Tap>(
        r#"{"delay":1.0,"gain":0.5,"channel":70000}"#
    ));
    let all_pass = AllPass {
        delay: NonZeroUsize::new(347).unwrap(),
        gain: AllPassCoefficient::new(0.625).unwrap(),
    };
    assert_eq!(round_trip(&all_pass), all_pass);
    assert!(refused::<AllPass>(r#"{"delay":0,"gain":0.5}"#));
    assert!(refused::<AllPass>(r#"{"delay":3,"gain":2.0}"#));
}
