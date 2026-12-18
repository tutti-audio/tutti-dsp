//! The `serde` feature: each saved type comes back equal, and a kernel that breaks the rule of
//! its constructor is refused.

use serde::Deserialize;
use serde::de::value::{Error as ValueError, MapDeserializer};
use serde::de::{Deserializer, IntoDeserializer, Visitor};
use tutti_dsp_window::CosineWindow;
use tutti_units::Samples;

use crate::{FadeLaw, Steps, WindowedSinc};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_fade_laws_round_trip() {
    for law in [FadeLaw::EqualAmplitude, FadeLaw::EqualPower] {
        assert_eq!(round_trip(&law), law);
    }
    assert!(serde_json::from_str::<FadeLaw>("\"Linear\"").is_err());
}

#[test]
fn the_step_counts_round_trip() {
    for steps in [
        Steps::Fixed(Samples::new(0)),
        Steps::Fixed(Samples::new(480)),
        Steps::Rate(0.25),
        Steps::Rate(-1.0),
    ] {
        assert_eq!(round_trip(&steps), steps);
    }
    assert!(serde_json::from_str::<Steps>(r#"{"Rate":"fast"}"#).is_err());
    assert!(serde_json::from_str::<Steps>(r#"{"Slow":1}"#).is_err());
}

#[test]
fn a_kernel_reads_back_bit_for_bit() {
    for (cutoff, crossings, window) in [
        (1.0, 16.0, CosineWindow::BLACKMAN),
        (0.37, 7.5, CosineWindow::HANN),
        (3.0, 2.0, CosineWindow::FLAT_TOP),
    ] {
        let kernel = WindowedSinc::new(cutoff, crossings, window).unwrap();
        let back = round_trip(&kernel);
        assert_eq!(back, kernel);
        assert_eq!(back.weight(0.3), kernel.weight(0.3));
    }
}

#[test]
fn a_kernel_refuses_a_cutoff_or_width_that_is_not_finite_and_positive() {
    let read = |json: &str| serde_json::from_str::<WindowedSinc>(json);
    assert!(read(r#"{"cutoff":1.0,"half":8.0,"window":"Hann"}"#).is_ok());
    assert!(read(r#"{"cutoff":0.0,"half":8.0,"window":"Hann"}"#).is_err());
    assert!(read(r#"{"cutoff":-1.0,"half":8.0,"window":"Hann"}"#).is_err());
    assert!(read(r#"{"cutoff":1.0,"half":0.0,"window":"Hann"}"#).is_err());
    assert!(read(r#"{"cutoff":1.0,"half":-2.0,"window":"Hann"}"#).is_err());
    // A NaN or infinity is not a JSON number; a value of the wrong type is refused all the same.
    assert!(read(r#"{"cutoff":null,"half":8.0,"window":"Hann"}"#).is_err());
    assert!(read(r#"{"cutoff":1.0,"half":8.0,"window":"Welch"}"#).is_err());
    assert!(read(r#"{"cutoff":1.0,"half":8.0}"#).is_err());
}

/// A value of one field of the kernel's saved form, so a test can hand the deserializer a NaN or an
/// infinity, which JSON cannot carry.
enum Field {
    Number(f64),
    Name(&'static str),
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
            Self::Number(x) => visitor.visit_f64(x),
            Self::Name(name) => visitor.visit_str(name),
        }
    }
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, ValueError> {
        match self {
            Self::Name(name) => visitor.visit_enum(name.into_deserializer()),
            Self::Number(_) => self.deserialize_any(visitor),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct
        identifier ignored_any
    }
}

#[test]
fn a_kernel_refuses_a_non_finite_value_from_any_format() {
    let read = |cutoff: f64, half: f64| {
        let fields = [
            ("cutoff", Field::Number(cutoff)),
            ("half", Field::Number(half)),
            ("window", Field::Name("Hann")),
        ];
        WindowedSinc::deserialize(MapDeserializer::<_, ValueError>::new(fields.into_iter()))
    };
    assert!(read(1.0, 8.0).is_ok());
    assert!(read(f64::NAN, 8.0).is_err());
    assert!(read(f64::INFINITY, 8.0).is_err());
    assert!(read(1.0, f64::NAN).is_err());
    assert!(read(1.0, f64::INFINITY).is_err());
}
