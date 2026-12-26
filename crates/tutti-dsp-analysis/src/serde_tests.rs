//! The `serde` feature: each saved setting comes back equal, and each invalid value is refused.

use core::num::NonZeroUsize;

use serde::Deserialize;
use tutti_spectrum::{Band, Bin, ColumnCount};
#[cfg(feature = "fft")]
use tutti_units::NonNegativeHz;
use tutti_units::{Bpm, FiniteDb, Hz, PositiveHz, Samples};

#[cfg(feature = "fft")]
use crate::{AlignConfig, CepstrumSize};
use crate::{
    CqtConfig, LpcOrder, MelConfig, MelNorm, MelScale, PriorSpread, Sigmas, SilenceConfig,
    TempoConfig, Waveform,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn the_range_types_round_trip() {
    for order in [1, 16, LpcOrder::MAX.get()] {
        let order = LpcOrder::new(order).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    let sigmas = Sigmas::new(1.5).unwrap();
    assert_eq!(round_trip(&sigmas), sigmas);
    let spread = PriorSpread::new(0.5).unwrap();
    assert_eq!(round_trip(&spread), spread);
}

#[test]
fn the_range_types_refuse_a_value_outside_their_range() {
    assert!(serde_json::from_str::<LpcOrder>("0").is_err());
    assert!(serde_json::from_str::<LpcOrder>("65").is_err());
    assert!(serde_json::from_str::<LpcOrder>("-1").is_err());
    assert!(serde_json::from_str::<Sigmas>("-0.5").is_err());
    assert!(serde_json::from_str::<PriorSpread>("0.0").is_err());
    assert!(serde_json::from_str::<PriorSpread>("-1.0").is_err());
}

#[test]
fn a_float_range_type_refuses_a_nan_and_an_infinity() {
    use serde::de::IntoDeserializer;
    use serde::de::value::{Error as ValueError, F64Deserializer};

    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let from = || -> F64Deserializer<ValueError> { x.into_deserializer() };
        assert!(Sigmas::deserialize(from()).is_err());
        assert!(PriorSpread::deserialize(from()).is_err());
    }
}

#[test]
fn the_mel_choices_round_trip() {
    for scale in [MelScale::Htk, MelScale::Slaney] {
        assert_eq!(round_trip(&scale), scale);
    }
    for norm in [MelNorm::Peak, MelNorm::Area, MelNorm::Sum] {
        assert_eq!(round_trip(&norm), norm);
    }
    assert!(serde_json::from_str::<MelScale>("\"Bark\"").is_err());
    assert!(serde_json::from_str::<MelNorm>("\"Max\"").is_err());
}

#[test]
fn the_configs_round_trip() {
    let tempo = TempoConfig {
        min: Bpm::new(70.0).unwrap(),
        max: Bpm::new(180.0).unwrap(),
        centre: Bpm::new(100.0).unwrap(),
        spread: PriorSpread::new(0.75).unwrap(),
        alternatives: 4,
    };
    assert_eq!(round_trip(&tempo), tempo);
    assert_eq!(round_trip(&TempoConfig::new()), TempoConfig::new());

    let mut silence = SilenceConfig::new(
        FiniteDb::new(-60.0).unwrap(),
        NonZeroUsize::new(64).unwrap(),
    );
    silence.pre_padding = Samples::new(8);
    silence.post_padding = Samples::new(16);
    assert_eq!(round_trip(&silence), silence);

    let mut mel = MelConfig::new(
        ColumnCount::<Band>::new(26),
        ColumnCount::<Bin>::new(513),
        Hz::new(15.625),
    );
    mel.scale = MelScale::Slaney;
    mel.norm = MelNorm::Area;
    mel.low = Hz::new(60.0);
    assert_eq!(round_trip(&mel), mel);

    let mut cqt = CqtConfig::new(
        ColumnCount::<Band>::new(84),
        NonZeroUsize::new(12).unwrap(),
        PositiveHz::new(55.0).unwrap(),
        ColumnCount::<Bin>::new(4097),
        PositiveHz::new(44_100.0 / 8192.0).unwrap(),
    );
    cqt.threshold = tutti_units::Normalized::new(0.01).unwrap();
    assert_eq!(round_trip(&cqt), cqt);
}

#[test]
fn a_config_refuses_a_field_that_is_not_valid() {
    let tempo = |json: &str| serde_json::from_str::<TempoConfig>(json);
    let good = r#"{"min":60.0,"max":200.0,"centre":120.0,"spread":1.0,"alternatives":2}"#;
    assert!(tempo(good).is_ok());
    assert!(tempo(&good.replace("\"spread\":1.0", "\"spread\":0.0")).is_err());
    assert!(tempo(&good.replace("\"min\":60.0", "\"min\":-60.0")).is_err());
    assert!(tempo(&good.replace(",\"alternatives\":2", "")).is_err());
    assert!(tempo(&good.replace("\"alternatives\":2", "\"alternatives\":-1")).is_err());

    let silence = |json: &str| serde_json::from_str::<SilenceConfig>(json);
    let good = r#"{"threshold":-60.0,"min_silence":64,"pre_padding":0,"post_padding":0}"#;
    assert!(silence(good).is_ok());
    assert!(silence(&good.replace("\"min_silence\":64", "\"min_silence\":0")).is_err());
    assert!(silence(&good.replace("\"pre_padding\":0", "\"pre_padding\":-1")).is_err());

    let cqt = |json: &str| serde_json::from_str::<CqtConfig>(json);
    let good = r#"{"bands":84,"bins_per_octave":12,"lowest":55.0,"bins":4097,"bin_width":5.0,"threshold":0.0001}"#;
    assert!(cqt(good).is_ok());
    assert!(cqt(&good.replace("\"bins_per_octave\":12", "\"bins_per_octave\":0")).is_err());
    assert!(cqt(&good.replace("\"lowest\":55.0", "\"lowest\":0.0")).is_err());
    assert!(cqt(&good.replace("\"threshold\":0.0001", "\"threshold\":2.0")).is_err());
}

#[cfg(feature = "fft")]
#[test]
fn the_cepstrum_size_round_trips_and_refuses_an_odd_or_short_size() {
    for size in [2, 512, 1 << 20] {
        let size = CepstrumSize::new(size).unwrap();
        assert_eq!(round_trip(&size), size);
    }
    for json in ["0", "1", "511", "-2", "\"512\""] {
        assert!(
            serde_json::from_str::<CepstrumSize>(json).is_err(),
            "{json}"
        );
    }
}

#[cfg(feature = "fft")]
#[test]
fn the_align_config_round_trips_with_and_without_a_band() {
    let whole = AlignConfig::new(Samples::new(480));
    assert_eq!(round_trip(&whole), whole);
    let mut band = AlignConfig::new(Samples::new(480));
    band.band = Some(NonNegativeHz::new(200.0).unwrap()..=NonNegativeHz::new(4000.0).unwrap());
    assert_eq!(round_trip(&band), band);

    let read = |json: &str| serde_json::from_str::<AlignConfig>(json);
    assert!(read(r#"{"max_lag":480,"band":{"start":200.0,"end":4000.0}}"#).is_ok());
    // A negative edge is not a frequency; an inverted band reads, and `align` refuses it.
    assert!(read(r#"{"max_lag":480,"band":{"start":-1.0,"end":200.0}}"#).is_err());
}

#[test]
fn a_waveform_round_trips_and_a_wrong_one_is_refused() {
    let waveform = Waveform::new(&[0.1f32, -0.7, 0.3], NonZeroUsize::new(2).unwrap());
    assert_eq!(round_trip(&waveform), waveform);
    let loudest = Waveform::new(&[f32::MAX, f32::MIN], NonZeroUsize::new(2).unwrap());
    assert_eq!(round_trip(&loudest), loudest);
    let stored = |len: usize, block: &str| {
        let text = format!(r#"{{"samples_per_block":2,"len":{len},"blocks":[{block}]}}"#);
        serde_json::from_str::<Waveform>(&text)
    };
    let block = r#"{"min":-0.5,"max":0.5,"rms":0.2}"#;
    assert!(stored(2, block).is_ok());
    // Two samples have one block, and three have two.
    assert!(stored(3, block).is_err());
    assert!(stored(2, r#"{"min":0.5,"max":-0.5,"rms":0.2}"#).is_err());
    assert!(stored(2, r#"{"min":-0.5,"max":0.5,"rms":-0.2}"#).is_err());
}
