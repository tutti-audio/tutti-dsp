//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_buffers::ChannelCount;
use tutti_music::{NoteDuration, NoteValue};
use tutti_units::{Feedback, Gain, Seconds};

use crate::{
    AllPassForm, ChannelTimes, CombForm, DelayControls, DelayLayout, DelaySync, DelayTime,
    FeedbackRouting, InterpolationMode, LagrangeOrder, NoteTimes, ThiranOrder,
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
    let time = DelayTime::new(Seconds::new(0.25)).unwrap();
    assert_eq!(round_trip(&time), time);
    for json in ["0.0", "-1.0", "10.5", "\"1.0\""] {
        assert!(refused::<DelayTime>(json), "{json}");
    }
    for order in 1..=7 {
        let order = LagrangeOrder::new(order).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    for json in ["0", "8", "-1", "\"3\""] {
        assert!(refused::<LagrangeOrder>(json), "{json}");
    }
    for order in 1..=16 {
        let order = ThiranOrder::new(order).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    for json in ["0", "17", "-1"] {
        assert!(refused::<ThiranOrder>(json), "{json}");
    }
}

#[test]
fn the_vocabularies_round_trip_and_refuse_an_unknown_name() {
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Linear,
        InterpolationMode::CubicHermite,
        InterpolationMode::Lagrange(LagrangeOrder::MID),
    ] {
        assert_eq!(round_trip(&mode), mode);
    }
    assert!(refused::<InterpolationMode>(r#"{"Lagrange":9}"#));
    assert!(refused::<InterpolationMode>(r#""Cubic""#));
    for sync in [DelaySync::Free, DelaySync::Synced] {
        assert_eq!(round_trip(&sync), sync);
    }
    assert!(refused::<DelaySync>(r#""Tempo""#));
    for form in [CombForm::Feedforward, CombForm::Feedback] {
        assert_eq!(round_trip(&form), form);
    }
    assert!(refused::<CombForm>(r#""Both""#));
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        assert_eq!(round_trip(&form), form);
    }
    assert!(refused::<AllPassForm>(r#""Plain""#));
}

#[test]
fn the_controls_round_trip() {
    let controls = DelayControls {
        sync: DelaySync::Synced,
        time: Seconds::new(0.375),
        feedback: Feedback::new(0.5).unwrap(),
        cross_feedback: Feedback::new(0.25).unwrap(),
    };
    assert_eq!(round_trip(&controls), controls);
    assert_eq!(round_trip(&DelayControls::DEFAULT), DelayControls::DEFAULT);
    // A feedback outside its range is the field type's refusal.
    assert!(refused::<DelayControls>(
        r#"{"sync":"Free","time":0.0,"feedback":2.0,"cross_feedback":0.0}"#
    ));
}

#[test]
fn channel_times_round_trip_in_both_forms_and_refuse_an_invalid_list() {
    let linked = ChannelTimes::linked();
    assert_eq!(round_trip(&linked), linked);
    let each = ChannelTimes::try_from(&[Seconds::new(0.75), Seconds::ZERO][..]).unwrap();
    assert_eq!(round_trip(&each), each);
    // An empty list of times of its own is not the same as linked.
    let empty = ChannelTimes::try_from(&[][..]).unwrap();
    assert!(!empty.is_linked());
    assert_eq!(round_trip(&empty), empty);
    assert!(refused::<ChannelTimes>(r#"{"Each":[-0.5]}"#));
    let too_many = format!(
        r#"{{"Each":[{}]}}"#,
        vec!["0.1"; tutti_buffers::MAX_CHANNELS].join(",")
    );
    assert!(refused::<ChannelTimes>(&too_many));
    assert!(refused::<ChannelTimes>(r#""Free""#));
}

#[test]
fn note_times_round_trip_in_both_forms_and_refuse_an_invalid_list() {
    let linked = NoteTimes::linked(NoteDuration::new(NoteValue::EIGHTH).dotted());
    assert_eq!(round_trip(&linked), linked);
    let each =
        NoteTimes::try_from(&[NoteDuration::QUARTER, NoteDuration::new(NoteValue::HALF)][..])
            .unwrap();
    assert_eq!(round_trip(&each), each);
    assert!(refused::<NoteTimes>(r#"{"Each":[]}"#));
    let note = serde_json::to_string(&NoteDuration::QUARTER).unwrap();
    let too_many = format!(
        r#"{{"Each":[{}]}}"#,
        vec![note.as_str(); tutti_buffers::MAX_CHANNELS + 1].join(",")
    );
    assert!(refused::<NoteTimes>(&too_many));
}

#[test]
fn a_routing_round_trips_and_refuses_a_matrix_the_constructor_refuses() {
    let width = ChannelCount::from_count(3);
    for routing in [
        FeedbackRouting::swap(),
        FeedbackRouting::ring(width),
        FeedbackRouting::none(width),
        FeedbackRouting::none(ChannelCount::MONO),
    ] {
        assert_eq!(round_trip(&routing), routing);
    }
    let matrix = [0.5, 0.25, 0.0, -0.25, 0.0, 0.5, 0.0, 0.125, 0.75].map(Gain::new);
    let mixed = FeedbackRouting::new(width, &matrix).unwrap();
    assert_eq!(round_trip(&mixed), mixed);
    // A routing the constructor normalized is read back through the same constructor.
    let heavy = [0.9, 0.9, 0.9, 0.1, 0.2, 0.3, 0.7, 0.2, 0.1].map(Gain::new);
    let normalized = FeedbackRouting::normalized(width, &heavy).unwrap();
    assert_eq!(round_trip(&normalized), normalized);
    // A normalized row can sum a unit in the last place past 1: it is read back, as written.
    let mut seed = 12_345_u64;
    for _ in 0..2_000 {
        let matrix: Vec<Gain> = (0..9)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                Gain::new(((seed >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0)
            })
            .collect();
        let routing = FeedbackRouting::normalized(width, &matrix).unwrap();
        assert_eq!(round_trip(&routing), routing);
    }

    // The wrong number of weights.
    assert!(refused::<FeedbackRouting>(
        r#"{"width":2,"weights":[0.0,1.0,1.0]}"#
    ));
    // A row that sums past 1.
    assert!(refused::<FeedbackRouting>(
        r#"{"width":2,"weights":[0.75,0.75,0.0,0.0]}"#
    ));
    // A row past the rounding slack.
    assert!(refused::<FeedbackRouting>(
        r#"{"width":2,"weights":[0.5,0.5000001,0.0,0.0]}"#
    ));
    // A width past the supported channels.
    assert!(refused::<FeedbackRouting>(
        r#"{"width":70000,"weights":[]}"#
    ));
}

#[test]
fn a_layout_round_trips_through_its_builder_and_refuses_what_the_builder_refuses() {
    let max = DelayTime::new(Seconds::new(4.0)).unwrap();
    let plain = DelayLayout::new(ChannelCount::STEREO, max).unwrap();
    assert_eq!(round_trip(&plain), plain);
    let full = DelayLayout::new(ChannelCount::from_count(3), max)
        .unwrap()
        .with_interpolation(InterpolationMode::Lagrange(LagrangeOrder::new(5).unwrap()))
        .with_routing(FeedbackRouting::ring(ChannelCount::from_count(3)))
        .unwrap()
        .with_times(ChannelTimes::try_from(&[Seconds::new(0.75), Seconds::new(1.5)][..]).unwrap())
        .unwrap()
        .with_notes(
            NoteTimes::try_from(
                &[
                    NoteDuration::QUARTER,
                    NoteDuration::new(NoteValue::EIGHTH).dotted(),
                    NoteDuration::new(NoteValue::HALF),
                ][..],
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(round_trip(&full), full);

    let value = serde_json::to_value(plain).unwrap();
    let with = |field: &str, replacement: serde_json::Value| {
        let mut value = value.clone();
        value[field] = replacement;
        serde_json::from_value::<DelayLayout>(value)
    };
    // A routing of another width.
    let routing = serde_json::to_value(FeedbackRouting::none(ChannelCount::MONO)).unwrap();
    assert!(with("routing", routing).is_err());
    // A time past the longest delay, and a list of times of the wrong length.
    let past = serde_json::json!({"Each": [5.0]});
    assert!(with("times", past).is_err());
    let short = serde_json::json!({"Each": [1.0, 1.0]});
    assert!(with("times", short).is_err());
    // A list of notes of the wrong length.
    let notes =
        serde_json::to_value(NoteTimes::try_from(&[NoteDuration::QUARTER][..]).unwrap()).unwrap();
    assert!(with("notes", notes).is_err());
    // More channels than a delay has.
    assert!(with("width", serde_json::json!(65)).is_err());
    // A longest delay outside the range.
    assert!(with("max_delay", serde_json::json!(0.0)).is_err());
}
