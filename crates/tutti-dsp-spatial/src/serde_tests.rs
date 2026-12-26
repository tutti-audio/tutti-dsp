//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_buffers::{
    AmbisonicOrder, ChannelCount, ChannelIndex, ChannelMap, MAX_CHANNELS, SoundSystem,
};
use tutti_units::{
    Amplitude, Azimuth, Direction, Elevation, Hz, Metres, SampleRate, Samples, Speed,
};

use crate::{
    AmbisonicMirror, DbapLayout, DirectionSet, DistanceDesign, Dominance, Fold, FoldEnd,
    FoldLevels, MidSide, MirrorAxis, NearFieldFilter, NearFieldRadius, PanLaw, Polarity, Position,
    ReferenceDistance, Rolloff, Route, ShadowGain, ShadowSetting, SpeakerLayout, SpreadAngle,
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

/// A value handed to a deserializer as it is, so a test can give a number JSON cannot hold: a NaN
/// or an infinity.
#[derive(Clone)]
#[cfg_attr(
    not(feature = "fft"),
    expect(dead_code, reason = "the crosstalk tests build lists and indices")
)]
enum Raw {
    Float(f64),
    Index(u64),
    List(Vec<Raw>),
    Map(Vec<(&'static str, Raw)>),
}

impl<'de> serde::Deserializer<'de> for Raw {
    type Error = serde::de::value::Error;

    fn deserialize_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        use serde::de::value::{MapDeserializer, SeqDeserializer};
        match self {
            Self::Float(x) => visitor.visit_f64(x),
            Self::Index(n) => visitor.visit_u64(n),
            Self::List(items) => visitor.visit_seq(SeqDeserializer::new(items.into_iter())),
            Self::Map(entries) => visitor.visit_map(MapDeserializer::new(entries.into_iter())),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option
        unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier
        ignored_any
    }
}

impl<'de> serde::de::IntoDeserializer<'de, serde::de::value::Error> for Raw {
    type Deserializer = Self;

    fn into_deserializer(self) -> Self {
        self
    }
}

fn raw_refused<T: for<'de> Deserialize<'de>>(raw: Raw) -> bool {
    T::deserialize(raw).is_err()
}

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn quad() -> [Direction; 4] {
    [
        direction(45.0, 0.0),
        direction(135.0, 0.0),
        direction(-135.0, 0.0),
        direction(-45.0, 0.0),
    ]
}

#[test]
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    let rolloff = Rolloff::new(9.0).unwrap();
    assert_eq!(round_trip(&rolloff), rolloff);
    for json in ["-1.0", "25.0"] {
        assert!(refused::<Rolloff>(json), "{json}");
    }
    let reference = ReferenceDistance::new(2.5).unwrap();
    assert_eq!(round_trip(&reference), reference);
    for json in ["0.0005", "-1.0"] {
        assert!(refused::<ReferenceDistance>(json), "{json}");
    }
    let spread = SpreadAngle::new(45.0).unwrap();
    assert_eq!(round_trip(&spread), spread);
    for json in ["-1.0", "181.0"] {
        assert!(refused::<SpreadAngle>(json), "{json}");
    }
    let radius = NearFieldRadius::new(1.5).unwrap();
    assert_eq!(round_trip(&radius), radius);
    for json in ["0.001", "1001.0"] {
        assert!(refused::<NearFieldRadius>(json), "{json}");
    }
    let dominance = Dominance::new(-12.0).unwrap();
    assert_eq!(round_trip(&dominance), dominance);
    for json in ["41.0", "-41.0"] {
        assert!(refused::<Dominance>(json), "{json}");
    }
    let gain = ShadowGain::new(0.75).unwrap();
    assert_eq!(round_trip(&gain), gain);
    for json in ["1.0", "-0.1", "1.5"] {
        assert!(refused::<ShadowGain>(json), "{json}");
    }
}

#[test]
fn the_vocabularies_round_trip_and_refuse_an_unknown_name() {
    for law in [
        PanLaw::Linear,
        PanLaw::SquareRoot,
        PanLaw::Sine,
        PanLaw::Compromise,
    ] {
        assert_eq!(round_trip(&law), law);
    }
    assert!(refused::<PanLaw>(r#""Cosine""#));
    for mode in [MidSide::Encode, MidSide::Decode] {
        assert_eq!(round_trip(&mode), mode);
    }
    for axis in [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z] {
        assert_eq!(round_trip(&axis), axis);
    }
    assert!(refused::<MirrorAxis>(r#""W""#));
    for end in [FoldEnd::From, FoldEnd::To] {
        assert_eq!(round_trip(&end), end);
    }
}

#[test]
fn the_settings_with_no_invariant_of_their_own_round_trip() {
    let shadow = ShadowSetting {
        delay: Samples::new(24),
        gain: ShadowGain::new(0.5).unwrap(),
    };
    assert_eq!(round_trip(&shadow), shadow);
    assert!(refused::<ShadowSetting>(r#"{"delay":24,"gain":1.0}"#));
    let design = DistanceDesign {
        max_distance: Metres::new(50.0).unwrap(),
        reference: ReferenceDistance::new(2.0).unwrap(),
        speed: Speed::new(343.0).unwrap(),
        air_cutoff: Some(Hz::new(12_000.0)),
        glide: Samples::new(128),
        slew: 0.25,
    };
    assert_eq!(round_trip(&design), design);
    let open = DistanceDesign {
        air_cutoff: None,
        ..design
    };
    assert_eq!(round_trip(&open), open);
    let fresh = DistanceDesign::new(Metres::new(20.0).unwrap());
    assert_eq!(round_trip(&fresh), fresh);
    assert!(refused::<DistanceDesign>(
        &serde_json::to_string(&design)
            .unwrap()
            .replace("\"reference\":2.0", "\"reference\":0.0")
    ));
    let levels = FoldLevels {
        lfe: Some(Amplitude::new(0.5).unwrap()),
        ..FoldLevels::DEFAULT
    };
    assert_eq!(round_trip(&levels), levels);
    assert_eq!(round_trip(&FoldLevels::DEFAULT), FoldLevels::DEFAULT);
}

#[test]
fn a_speaker_layout_round_trips_through_its_constructor() {
    let layout = SpeakerLayout::new(&quad()).unwrap();
    let back = round_trip(&layout);
    assert_eq!(back, layout);
    assert_eq!(back.directions(), layout.directions());
    // A layout with height, whose imaginary speakers close it, comes back as the constructor makes it.
    let cube: Vec<Direction> = quad()
        .iter()
        .flat_map(|d| {
            [
                direction(d.azimuth.get(), 35.0),
                direction(d.azimuth.get(), -35.0),
            ]
        })
        .collect();
    let height = SpeakerLayout::new(&cube).unwrap();
    assert_eq!(round_trip(&height), height);
    // A dome with no speaker below the listener is closed by imaginary ones.
    let dome = SpeakerLayout::new(&[
        direction(45.0, 0.0),
        direction(135.0, 0.0),
        direction(-135.0, 0.0),
        direction(-45.0, 0.0),
        direction(0.0, 60.0),
    ])
    .unwrap();
    assert_eq!(round_trip(&dome), dome);
    let from_system = SpeakerLayout::try_from(SoundSystem::Surround51).unwrap();
    assert_eq!(round_trip(&from_system), from_system);
    // The same gains come out of the layout read back.
    let source = direction(10.0, 0.0);
    assert_eq!(
        back.gains(source).as_slice(),
        layout.gains(source).as_slice()
    );

    // Refused as the constructor refuses it: none, two that are one, all on a line, too many.
    assert!(refused::<SpeakerLayout>(r#"{"directions":[]}"#));
    let one = serde_json::to_string(&direction(30.0, 0.0)).unwrap();
    assert!(refused::<SpeakerLayout>(&format!(
        r#"{{"directions":[{one},{one}]}}"#
    )));
    let line = [direction(0.0, 0.0), direction(180.0, 0.0)];
    assert!(refused::<SpeakerLayout>(&format!(
        r#"{{"directions":{}}}"#,
        serde_json::to_string(&line).unwrap()
    )));
    let many: Vec<Direction> = (0..=MAX_CHANNELS)
        .map(|k| direction(k as f64 * 5.0 - 40.0, 0.0))
        .collect();
    assert!(refused::<SpeakerLayout>(&format!(
        r#"{{"directions":{}}}"#,
        serde_json::to_string(&many).unwrap()
    )));
}

#[test]
fn a_direction_set_round_trips_through_its_constructor() {
    let set = DirectionSet::new(&quad()).unwrap();
    assert_eq!(round_trip(&set), set);
    assert!(refused::<DirectionSet>(r#"{"directions":[]}"#));
    let many: Vec<Direction> = (0..=DirectionSet::MAX)
        .map(|k| direction(k as f64 * 0.08 - 160.0, (k % 7) as f64 * 10.0 - 30.0))
        .collect();
    assert!(refused::<DirectionSet>(&format!(
        r#"{{"directions":{}}}"#,
        serde_json::to_string(&many).unwrap()
    )));
    let coincident = serde_json::to_string(&[
        direction(1.0, 0.0),
        direction(1.0, 0.0),
        direction(90.0, 0.0),
    ])
    .unwrap();
    assert!(refused::<DirectionSet>(&format!(
        r#"{{"directions":{coincident}}}"#
    )));
}

fn route(from: usize, to: usize, gain: f64) -> Route {
    Route {
        input: ChannelIndex::new(from).unwrap(),
        output: ChannelIndex::new(to).unwrap(),
        gain,
    }
}

#[test]
fn a_fold_round_trips_through_its_routes_at_both_widths() {
    let routes = [
        route(0, 0, 1.0),
        route(1, 1, 0.5),
        route(2, 0, 0.25),
        route(2, 1, 0.25),
    ];
    let stereo = ChannelCount::STEREO;
    let wide = ChannelCount::from_count(3);
    let fold32 = Fold::<f32>::from_routes(wide, stereo, &routes).unwrap();
    assert_eq!(round_trip(&fold32), fold32);
    let fold64 = Fold::<f64>::from_routes(wide, stereo, &routes).unwrap();
    assert_eq!(round_trip(&fold64), fold64);
    assert_eq!(round_trip(&route(1, 2, 0.75)), route(1, 2, 0.75));
    // A fold between sound systems, and a chain of two.
    let src = ChannelMap::from(SoundSystem::Surround51);
    let dst = ChannelMap::from(SoundSystem::Stereo);
    let down = Fold::<f64>::between(&src, &dst).unwrap();
    assert_eq!(round_trip(&down), down);
    let identity = Fold::<f64>::between(&dst, &dst).unwrap();
    assert!(round_trip(&identity).is_identity());
    let chain = down.then(&identity).unwrap();
    assert_eq!(round_trip(&chain), chain);
    assert_eq!(round_trip(&down).inputs(), down.inputs());
    assert_eq!(round_trip(&down).outputs(), down.outputs());

    let form = |from: u16, to: u16, routes: &str| {
        format!(r#"{{"inputs":{from},"outputs":{to},"routes":{routes}}}"#)
    };
    let one = |from: usize, to: usize, gain: &str| {
        format!(r#"[{{"input":{from},"output":{to},"gain":{gain}}}]"#)
    };
    assert!(!refused::<Fold<f32>>(&form(2, 2, &one(0, 1, "0.5"))));
    // A route from or to a channel that is not in the width.
    assert!(refused::<Fold<f32>>(&form(2, 2, &one(2, 1, "0.5"))));
    assert!(refused::<Fold<f32>>(&form(2, 2, &one(0, 2, "0.5"))));
    // A width of no channels.
    assert!(refused::<Fold<f32>>(&form(0, 2, "[]")));
    assert!(refused::<Fold<f32>>(&form(2, 0, "[]")));
    // A gain that is not a number.
    assert!(refused::<Fold<f32>>(&form(2, 2, &one(0, 1, "null"))));
    assert!(refused::<Fold<f32>>(&form(2, 2, &one(0, 1, "\"loud\""))));
}

#[test]
fn a_dbap_layout_round_trips_through_its_constructors() {
    let position = |x, y, z| Position::new(x, y, z).unwrap();
    let positions = [
        position(1.0, 1.0, 0.0),
        position(-1.0, 1.0, 0.0),
        position(-1.0, -1.0, 0.5),
    ];
    assert_eq!(round_trip(&positions[2]), positions[2]);
    assert!(refused::<Position>(r#"{"x":1.0,"y":null,"z":0.0}"#));
    let coordinates = |x: f64, y: f64, z: f64| {
        Raw::Map(vec![
            ("x", Raw::Float(x)),
            ("y", Raw::Float(y)),
            ("z", Raw::Float(z)),
        ])
    };
    assert!(!raw_refused::<Position>(coordinates(1.0, 2.0, 3.0)));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(raw_refused::<Position>(coordinates(bad, 0.0, 0.0)));
        assert!(raw_refused::<Position>(coordinates(0.0, 0.0, bad)));
    }
    assert!(refused::<Position>(r#"{"x":1.0,"y":2.0}"#));
    let plain = DbapLayout::new(&positions).unwrap();
    assert_eq!(round_trip(&plain), plain);
    let weights = [0.5, 1.0, 2.0].map(|w| Amplitude::new(w).unwrap());
    let weighted = plain.clone().with_weights(&weights).unwrap();
    assert_eq!(round_trip(&weighted), weighted);
    assert_ne!(round_trip(&weighted), plain);

    let json = serde_json::to_value(&weighted).unwrap();
    let with = |field: &str, value: serde_json::Value| {
        let mut json = json.clone();
        json[field] = value;
        serde_json::from_value::<DbapLayout>(json)
    };
    // A weight for each speaker missing, a weight that is not an amplitude, weights that are all zero,
    // and no speaker.
    assert!(with("weights", serde_json::json!([1.0, 1.0])).is_err());
    assert!(with("weights", serde_json::json!([1.0, -1.0, 1.0])).is_err());
    assert!(with("weights", serde_json::json!([0.0, 0.0, 0.0])).is_err());
    assert!(with("positions", serde_json::json!([])).is_err());
    let many: Vec<_> = (0..=MAX_CHANNELS)
        .map(|_| position(0.0, 0.0, 0.0))
        .collect();
    assert!(with("positions", serde_json::to_value(many).unwrap()).is_err());
}

#[test]
fn a_polarity_round_trips_through_its_constructor() {
    let channel = |c| ChannelIndex::new(c).unwrap();
    let some = Polarity::new(ChannelCount::from_count(4), [channel(1), channel(3)]).unwrap();
    assert_eq!(round_trip(&some), some);
    let all = Polarity::all(ChannelCount::STEREO);
    assert_eq!(round_trip(&all), all);
    let none = Polarity::new(ChannelCount::from_count(3), []).unwrap();
    assert_eq!(round_trip(&none), none);
    let widest = Polarity::all(ChannelCount::from_count(MAX_CHANNELS as u16));
    assert_eq!(round_trip(&widest), widest);
    // A channel that is not in the width.
    assert!(refused::<Polarity>(r#"{"width":2,"inverted":[2]}"#));
    assert!(refused::<Polarity>(r#"{"width":2,"inverted":[70000]}"#));
    assert!(!refused::<Polarity>(r#"{"width":2,"inverted":[1,1]}"#));
}

#[test]
fn an_ambisonic_mirror_and_a_near_field_filter_are_designed_again_on_read() {
    for axis in [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z] {
        for order in 0..=3 {
            let mirror = AmbisonicMirror::new(AmbisonicOrder::new(order).unwrap(), axis);
            assert_eq!(round_trip(&mirror), mirror);
        }
    }
    assert!(refused::<AmbisonicMirror>(r#"{"order":9,"axis":"X"}"#));
    for order in 0..=3 {
        let filter = NearFieldFilter::new(
            AmbisonicOrder::new(order).unwrap(),
            NearFieldRadius::new(1.0).unwrap(),
            NearFieldRadius::new(2.5).unwrap(),
            Speed::SOUND_IN_AIR_20C,
            SampleRate::HZ_48000,
        );
        let back = round_trip(&filter);
        assert_eq!(back, filter);
        assert_eq!(
            back.response(Hz::new(300.0)),
            filter.response(Hz::new(300.0))
        );
    }
    assert!(refused::<NearFieldFilter>(
        r#"{"degree":1,"source":0.0,"speaker":2.0,"speed":343.0,"rate":48000.0}"#
    ));
}

#[cfg(feature = "fft")]
mod crosstalk {
    use super::*;
    use crate::{CrosstalkDesign, CrosstalkFilters, HrtfMeasurement, Regularisation};

    fn filters() -> CrosstalkFilters {
        let (len, far_delay) = (16, 3);
        let mut near = vec![0.0f64; len];
        near[0] = 1.0;
        let mut far = vec![0.0f64; len];
        far[far_delay] = 0.5;
        let left = HrtfMeasurement {
            direction: direction(30.0, 0.0),
            left: &near[..],
            right: &far[..],
        };
        let right = HrtfMeasurement {
            direction: direction(-30.0, 0.0),
            left: &far[..],
            right: &near[..],
        };
        let design = CrosstalkDesign::new(Samples::new(64));
        CrosstalkFilters::design(
            &left,
            &right,
            SampleRate::HZ_48000,
            SampleRate::HZ_48000,
            &design,
        )
        .unwrap()
    }

    #[test]
    fn the_regularisation_and_the_design_round_trip() {
        let regularisation = Regularisation::new(0.125).unwrap();
        assert_eq!(round_trip(&regularisation), regularisation);
        assert_eq!(
            round_trip(&Regularisation::DEFAULT),
            Regularisation::DEFAULT
        );
        for json in ["0.0", "-0.5"] {
            assert!(refused::<Regularisation>(json), "{json}");
        }
        let design = CrosstalkDesign {
            length: Samples::new(512),
            regularisation,
            delay: Samples::new(100),
        };
        assert_eq!(round_trip(&design), design);
        assert_eq!(
            round_trip(&CrosstalkDesign::new(Samples::new(256))),
            CrosstalkDesign::new(Samples::new(256))
        );
    }

    #[test]
    fn the_crosstalk_filters_round_trip_and_refuse_a_set_no_design_makes() {
        let filters = filters();
        let back = round_trip(&filters);
        assert_eq!(back.len(), filters.len());
        assert_eq!(back.delay(), filters.delay());
        assert_eq!(back.sample_rate(), SampleRate::HZ_48000);
        for input in 0..2 {
            for output in 0..2 {
                assert_eq!(back.taps(input, output), filters.taps(input, output));
            }
        }
        assert!(back.response::<f32>(Samples::new(32)).is_ok());

        let value = serde_json::to_value(round_trip(&filters)).unwrap();
        let with = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut value = value.clone();
            edit(&mut value);
            serde_json::from_value::<CrosstalkFilters>(value)
        };
        assert!(with(&|_| {}).is_ok());
        // A response of another length, a filter of fewer than two taps, a delay outside the filter.
        assert!(with(&|v| v["paths"][2] = serde_json::json!([0.0, 1.0])).is_err());
        assert!(with(&|v| v["paths"] = serde_json::json!([[1.0], [1.0], [1.0], [1.0]])).is_err());
        assert!(with(&|v| v["paths"] = serde_json::json!([[], [], [], []])).is_err());
        assert!(with(&|v| v["delay"] = serde_json::json!(64)).is_err());
        assert!(with(&|v| v["delay"] = serde_json::json!(-1)).is_err());
        // A tap that is not a number.
        assert!(with(&|v| v["paths"][0][5] = serde_json::Value::Null).is_err());
        // No rate, and a rate no stream has.
        assert!(with(&|v| v["rate"] = serde_json::json!(0.0)).is_err());
        assert!(
            with(&|v| {
                v.as_object_mut().unwrap().remove("rate");
            })
            .is_err()
        );
        let paths = |tap: f64| {
            let response =
                |first: f64| Raw::List(vec![Raw::Float(first), Raw::Float(0.0), Raw::Float(0.0)]);
            Raw::Map(vec![
                (
                    "paths",
                    Raw::List(vec![
                        response(tap),
                        response(0.0),
                        response(0.0),
                        response(0.0),
                    ]),
                ),
                ("delay", Raw::Index(1)),
                ("rate", Raw::Float(48_000.0)),
            ])
        };
        assert!(!raw_refused::<CrosstalkFilters>(paths(0.5)));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(raw_refused::<CrosstalkFilters>(paths(bad)));
        }
        // More taps than a design makes.
        let long = vec![0.0; (1 << 16) + 1];
        assert!(with(&|v| v["paths"] = serde_json::json!([long, long, long, long])).is_err());
    }
}
