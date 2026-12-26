//! The `serde` feature: the wave choices and the unison law round-trip, and a minBLEP table is read
//! back through its constructor, so an invalid table is refused.

use core::num::NonZeroUsize;

use serde::Deserialize;
use serde::de::value::{Error as ValueError, MapDeserializer, SeqDeserializer};
use serde::de::{Deserializer, IntoDeserializer, Visitor};

use crate::{
    LfoWave, MinBlepTable, MinBlepWave, OscillatorWave, PulseWidth, SubWave, Unison, UnisonCopies,
    UnisonWave,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_waves_round_trip() {
    for wave in [
        OscillatorWave::Sine,
        OscillatorWave::Saw,
        OscillatorWave::Square,
        OscillatorWave::Triangle,
    ] {
        assert_eq!(round_trip(&wave), wave);
    }
    for wave in [MinBlepWave::Saw, MinBlepWave::Square] {
        assert_eq!(round_trip(&wave), wave);
    }
    for wave in [
        LfoWave::Sine,
        LfoWave::Triangle,
        LfoWave::Square,
        LfoWave::Sawtooth,
        LfoWave::SawtoothDown,
        LfoWave::SampleAndHold { seed: u64::MAX },
        LfoWave::SampleAndHoldTwice { seed: 5 },
        LfoWave::Pulse {
            width: PulseWidth::EIGHTH,
        },
    ] {
        assert_eq!(round_trip(&wave), wave);
    }
}

#[test]
fn a_unison_law_round_trips_and_an_impossible_count_is_refused() {
    let three = UnisonCopies::new(3).unwrap();
    assert_eq!(round_trip(&three), three);
    for wave in [
        UnisonWave::Sine,
        UnisonWave::Saw,
        UnisonWave::Pulse,
        UnisonWave::Triangle,
    ] {
        assert_eq!(round_trip(&wave), wave);
    }
    for law in [Unison::even(three), Unison::supersaw()] {
        assert_eq!(round_trip(&law), law);
    }
    assert!(serde_json::from_str::<UnisonCopies>("9").is_err());
    assert!(serde_json::from_str::<Unison>(r#"{"Even":0}"#).is_err());
}

#[test]
fn a_sub_wave_round_trips() {
    let wave = SubWave {
        ratio: tutti_units::FrequencyRatio::OCTAVE,
        offset: -0.25,
        scale: 0.5,
        ..SubWave::new(LfoWave::Square)
    };
    assert_eq!(round_trip(&wave), wave);
}

#[test]
fn an_unknown_wave_is_refused() {
    assert!(serde_json::from_str::<OscillatorWave>("\"Pulse\"").is_err());
    assert!(serde_json::from_str::<MinBlepWave>("\"Triangle\"").is_err());
    assert!(serde_json::from_str::<LfoWave>("\"SampleAndHold\"").is_err());
}

#[test]
fn a_table_round_trips() {
    let table = MinBlepTable::new(&[0.0, 0.25, 0.75, 1.0], NonZeroUsize::new(2).unwrap()).unwrap();
    let back = round_trip(&table);
    assert_eq!(back, table);
    assert_eq!(back.span(), table.span());
}

#[test]
fn a_table_refuses_each_broken_invariant() {
    let read = |json: &str| serde_json::from_str::<MinBlepTable>(json);
    // Too short.
    assert!(read(r#"{"step":[1.0],"oversampling":1}"#).is_err());
    // Starts away from 0.
    assert!(read(r#"{"step":[0.1,1.0],"oversampling":1}"#).is_err());
    // Ends away from 1.
    assert!(read(r#"{"step":[0.0,0.5],"oversampling":1}"#).is_err());
    // An oversampling of 0 is not a `NonZeroUsize`.
    assert!(read(r#"{"step":[0.0,1.0],"oversampling":0}"#).is_err());
    // A missing field.
    assert!(read(r#"{"step":[0.0,1.0]}"#).is_err());
}

/// A value of either field of the table's saved form, so a test can hand the deserializer a NaN,
/// which JSON cannot carry.
enum Field {
    Step([f64; 3]),
    Count(u64),
}

impl<'de> IntoDeserializer<'de, ValueError> for Field {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}

impl<'de> Deserializer<'de> for Field {
    type Error = ValueError;
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, ValueError> {
        match self {
            Self::Step(entries) => visitor.visit_seq(SeqDeserializer::new(entries.into_iter())),
            Self::Count(n) => visitor.visit_u64(n),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum
        identifier ignored_any
    }
}

#[test]
fn a_table_refuses_a_nan_entry() {
    let fields = [
        ("step", Field::Step([0.0, f64::NAN, 1.0])),
        ("oversampling", Field::Count(1)),
    ];
    let table =
        MinBlepTable::deserialize(MapDeserializer::<_, ValueError>::new(fields.into_iter()));
    assert!(table.is_err());
    let finite = [
        ("step", Field::Step([0.0, 0.5, 1.0])),
        ("oversampling", Field::Count(1)),
    ];
    assert!(
        MinBlepTable::deserialize(MapDeserializer::<_, ValueError>::new(finite.into_iter()))
            .is_ok()
    );
}
