//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use core::num::NonZeroUsize;

use serde::Deserialize;
use serde::de::value::{Error as ValueError, MapDeserializer, SeqDeserializer};
use tutti_units::{Db, Gain, Hz, SampleRate};

use crate::{
    Fir, FirDesign, FirResponse, MAX_ITERATIONS, Oversampling, OversamplingFactor, Passband,
    RemezBand, RemezDesign, RemezLength, RemezWeight, Stopband,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_range_types_round_trip() {
    let stopband = Stopband::new(Db::new(80.0)).unwrap();
    assert_eq!(round_trip(&stopband), stopband);
    assert_eq!(round_trip(&Stopband::MAX), Stopband::MAX);
    let length = RemezLength::new(31).unwrap();
    assert_eq!(round_trip(&length), length);
    let weight = RemezWeight::new(10.0).unwrap();
    assert_eq!(round_trip(&weight), weight);
    assert_eq!(round_trip(&Passband::DEFAULT), Passband::DEFAULT);
}

#[test]
fn the_range_types_refuse_a_value_outside_their_range() {
    assert!(serde_json::from_str::<Stopband>("0.0").is_err());
    assert!(serde_json::from_str::<Stopband>("-3.0").is_err());
    assert!(serde_json::from_str::<Stopband>("300.5").is_err());
    assert!(serde_json::from_str::<RemezLength>("30").is_err());
    assert!(serde_json::from_str::<RemezLength>("1").is_err());
    assert!(serde_json::from_str::<RemezLength>("8193").is_err());
    assert!(serde_json::from_str::<RemezWeight>("0.0").is_err());
    assert!(serde_json::from_str::<RemezWeight>("-1.0").is_err());
    assert!(serde_json::from_str::<Passband>("0.0").is_err());
    assert!(serde_json::from_str::<Passband>("1.0").is_err());
}

#[test]
fn a_float_range_type_refuses_a_nan_and_an_infinity() {
    use serde::de::IntoDeserializer;
    use serde::de::value::F64Deserializer;

    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let from = || -> F64Deserializer<ValueError> { x.into_deserializer() };
        assert!(Stopband::deserialize(from()).is_err());
        assert!(RemezWeight::deserialize(from()).is_err());
        assert!(Passband::deserialize(from()).is_err());
    }
}

#[test]
fn the_vocabulary_round_trips() {
    for factor in [
        OversamplingFactor::X2,
        OversamplingFactor::X4,
        OversamplingFactor::X8,
    ] {
        assert_eq!(round_trip(&factor), factor);
    }
    assert!(serde_json::from_str::<OversamplingFactor>("\"X16\"").is_err());
    for response in [
        FirResponse::LowPass {
            cutoff: Hz::new(4_000.0),
        },
        FirResponse::HighPass {
            cutoff: Hz::new(100.0),
        },
        FirResponse::BandPass {
            low: Hz::new(300.0),
            high: Hz::new(3_400.0),
        },
        FirResponse::BandStop {
            low: Hz::new(50.0),
            high: Hz::new(60.0),
        },
        FirResponse::HalfBand,
    ] {
        assert_eq!(round_trip(&response), response);
    }
    assert!(serde_json::from_str::<FirResponse>(r#"{"AllPass":{}}"#).is_err());
    assert!(serde_json::from_str::<FirResponse>(r#"{"BandPass":{"low":1.0}}"#).is_err());
}

#[test]
fn the_designs_round_trip() {
    let window_method = FirDesign::new(
        FirResponse::BandPass {
            low: Hz::new(500.0),
            high: Hz::new(5_000.0),
        },
        Hz::new(200.0),
    )
    .with_attenuation(Stopband::new(Db::new(90.0)).unwrap());
    assert_eq!(round_trip(&window_method), window_method);

    let oversampling = Oversampling::new(OversamplingFactor::X4)
        .with_attenuation(Stopband::new(Db::new(120.0)).unwrap())
        .with_passband(Passband::new(0.8).unwrap());
    let back = round_trip(&oversampling);
    assert_eq!(back, oversampling);
    assert_eq!(back.factor(), OversamplingFactor::X4);
}

#[test]
fn a_design_refuses_a_field_that_is_not_valid() {
    let oversampling = |json: &str| serde_json::from_str::<Oversampling>(json);
    let good = r#"{"factor":"X2","attenuation":100.0,"passband":0.9}"#;
    assert!(oversampling(good).is_ok());
    assert!(oversampling(&good.replace("0.9", "1.5")).is_err());
    assert!(oversampling(&good.replace("100.0", "0.0")).is_err());
    assert!(oversampling(&good.replace("X2", "X3")).is_err());
    assert!(oversampling(r#"{"factor":"X2","attenuation":100.0}"#).is_err());
}

fn remez() -> RemezDesign {
    RemezDesign::new(
        RemezLength::new(31).unwrap(),
        [
            RemezBand::new(Hz::new(0.0), Hz::new(4_000.0), Gain::UNITY),
            RemezBand::new(Hz::new(8_000.0), Hz::new(24_000.0), Gain::SILENT)
                .with_weight(RemezWeight::new(10.0).unwrap()),
        ],
    )
}

#[test]
fn a_remez_recipe_round_trips_and_designs_the_same_filter() {
    let recipe = remez().with_iterations(NonZeroUsize::new(40).unwrap());
    let back = round_trip(&recipe);
    assert_eq!(back, recipe);
    let rate = SampleRate::HZ_48000;
    assert_eq!(back.design(rate).unwrap(), recipe.design(rate).unwrap());
    let band = RemezBand::new(Hz::new(1.0), Hz::new(2.0), Gain::UNITY);
    assert_eq!(round_trip(&band), band);
}

#[test]
fn a_remez_recipe_refuses_a_count_of_exchanges_outside_its_range() {
    let json = serde_json::to_string(&remez()).unwrap();
    assert!(json.contains(&format!("\"iterations\":{MAX_ITERATIONS}")));
    let with = |n: usize| {
        json.replace(
            &format!("\"iterations\":{MAX_ITERATIONS}"),
            &format!("\"iterations\":{n}"),
        )
    };
    assert!(serde_json::from_str::<RemezDesign>(&with(1)).is_ok());
    assert!(serde_json::from_str::<RemezDesign>(&with(MAX_ITERATIONS)).is_ok());
    assert!(serde_json::from_str::<RemezDesign>(&with(0)).is_err());
    assert!(serde_json::from_str::<RemezDesign>(&with(MAX_ITERATIONS + 1)).is_err());
    // An even length of taps is not a `RemezLength`.
    assert!(
        serde_json::from_str::<RemezDesign>(&json.replace("\"len\":31", "\"len\":30")).is_err()
    );
}

fn low_pass() -> Fir {
    FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(4_000.0),
        },
        Hz::new(1_000.0),
    )
    .design(SampleRate::HZ_48000)
    .unwrap()
}

#[test]
fn a_fir_round_trips_with_its_taps_and_rate() {
    let fir = low_pass();
    let back = round_trip(&fir);
    assert_eq!(back.sample_rate(), fir.sample_rate());
    assert_eq!(back.taps(), fir.taps());
    assert_eq!(back, fir);
}

#[test]
fn a_fir_refuses_taps_that_no_design_returns() {
    let read =
        |taps: &str| serde_json::from_str::<Fir>(&format!(r#"{{"taps":{taps},"rate":48000.0}}"#));
    assert!(read("[0.25,0.5,0.25]").is_ok());
    assert!(read("[1.0]").is_ok());
    // Not symmetric.
    assert!(read("[0.25,0.5,0.5]").is_err());
    assert!(read("[0.5,0.25,0.5,0.25,0.5,0.1,0.5]").is_err());
    // Even length, and none.
    assert!(read("[0.5,0.5]").is_err());
    assert!(read("[]").is_err());
    // A text where a tap is, and a rate that is not a sample rate.
    assert!(read(r#"[0.5,"x",0.5]"#).is_err());
    assert!(serde_json::from_str::<Fir>(r#"{"taps":[0.5],"rate":0.0}"#).is_err());
    assert!(serde_json::from_str::<Fir>(r#"{"taps":[0.5]}"#).is_err());
}

#[test]
fn a_fir_refuses_a_tap_that_is_not_finite_from_any_format() {
    let read = |taps: [f64; 3]| {
        let fields = [
            (
                "taps",
                Field::Taps(SeqDeserializer::<_, ValueError>::new(taps.into_iter())),
            ),
            ("rate", Field::Rate(48_000.0)),
        ];
        Fir::deserialize(MapDeserializer::<_, ValueError>::new(fields.into_iter()))
    };
    assert!(read([0.25, 0.5, 0.25]).is_ok());
    // A NaN breaks the symmetry too, so an infinity is the test of the finite rule.
    assert!(read([f64::NAN, 0.5, f64::NAN]).is_err());
    assert!(read([f64::INFINITY, 0.5, f64::INFINITY]).is_err());
    assert!(read([f64::NEG_INFINITY, 0.5, f64::NEG_INFINITY]).is_err());
    assert!(read([0.25, f64::NAN, 0.25]).is_err());
}

/// A value of one field of a filter's saved form, so a test can hand the deserializer a NaN or an
/// infinity, which JSON cannot carry.
enum Field<I> {
    Taps(SeqDeserializer<I, ValueError>),
    Rate(f64),
}

impl<'de, I: Iterator<Item = f64>> serde::de::IntoDeserializer<'de, ValueError> for Field<I> {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}

impl<'de, I: Iterator<Item = f64>> serde::Deserializer<'de> for Field<I> {
    type Error = ValueError;
    fn deserialize_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, ValueError> {
        match self {
            Self::Taps(seq) => seq.deserialize_any(visitor),
            Self::Rate(rate) => visitor.visit_f64(rate),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum
        identifier ignored_any
    }
}

#[cfg(feature = "fft")]
mod fft {
    use super::{low_pass, round_trip};
    use crate::MinimumPhaseFir;
    use crate::{LinearPhaseDesign, Stopband};
    use tutti_dsp_lti::Lti;
    use tutti_units::{Db, Hz};

    #[test]
    fn the_linear_phase_design_round_trips() {
        let design = LinearPhaseDesign::new(Hz::new(500.0))
            .with_attenuation(Stopband::new(Db::new(75.0)).unwrap());
        assert_eq!(round_trip(&design), design);
    }

    #[test]
    fn a_minimum_phase_filter_round_trips() {
        let minimum = low_pass().to_minimum_phase().unwrap();
        let back = round_trip(&minimum);
        assert_eq!(back, minimum);
        assert_eq!(back.tail(Db::new(-60.0)), minimum.tail(Db::new(-60.0)));
    }

    #[test]
    fn a_minimum_phase_filter_is_not_symmetric_and_refuses_the_rest() {
        let read = |taps: &str| {
            serde_json::from_str::<MinimumPhaseFir>(&format!(r#"{{"taps":{taps},"rate":48000.0}}"#))
        };
        assert!(read("[1.0,0.5,0.25]").is_ok());
        assert!(read("[1.0,0.5]").is_err());
        assert!(read("[]").is_err());
        assert!(read(r#"[1.0,"x",0.25]"#).is_err());
    }
}
