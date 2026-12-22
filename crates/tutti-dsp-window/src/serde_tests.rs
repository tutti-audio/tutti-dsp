//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use serde::de::IntoDeserializer;
use serde::de::value::{Error as ValueError, F64Deserializer};
use tutti_units::Normalized;

use crate::{
    CosineWindow, GaussianSigma, GaussianWindow, KaiserBeta, KaiserWindow, TimeHalfBandwidth,
    TukeyWindow, Window,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

fn nan() -> F64Deserializer<ValueError> {
    f64::NAN.into_deserializer()
}

#[test]
fn the_range_types_round_trip() {
    let sigma = GaussianSigma::new(0.1).unwrap();
    assert_eq!(round_trip(&sigma), sigma);
    let beta = KaiserBeta::new(700.0).unwrap();
    assert_eq!(round_trip(&beta), beta);
    let nw = TimeHalfBandwidth::new(4.0).unwrap();
    assert_eq!(round_trip(&nw), nw);
}

#[test]
fn a_range_type_refuses_a_value_outside_its_range() {
    assert!(serde_json::from_str::<GaussianSigma>("0.0").is_err());
    assert!(serde_json::from_str::<GaussianSigma>("-1.0").is_err());
    assert!(serde_json::from_str::<KaiserBeta>("700.5").is_err());
    assert!(serde_json::from_str::<KaiserBeta>("-0.1").is_err());
    assert!(serde_json::from_str::<TimeHalfBandwidth>("0.0").is_err());
}

#[test]
fn a_range_type_refuses_a_nan() {
    assert!(GaussianSigma::deserialize(nan()).is_err());
    assert!(KaiserBeta::deserialize(nan()).is_err());
    assert!(TimeHalfBandwidth::deserialize(nan()).is_err());
    assert!(Normalized::deserialize(nan()).is_err());
}

#[test]
fn the_designs_round_trip() {
    let gaussian = GaussianWindow::new(GaussianSigma::new(0.2).unwrap());
    assert_eq!(round_trip(&gaussian), gaussian);
    let tukey = TukeyWindow::new(Normalized::new(0.5).unwrap());
    assert_eq!(round_trip(&tukey), tukey);
    let kaiser = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
    assert_eq!(round_trip(&kaiser), kaiser);
}

/// The normalisation `I0(beta)` is computed on read: the saved form is the shape alone.
#[test]
fn a_kaiser_window_saves_its_shape_only() {
    let kaiser = KaiserWindow::new(KaiserBeta::new(5.0).unwrap());
    assert_eq!(serde_json::to_string(&kaiser).unwrap(), r#"{"beta":5.0}"#);
    assert_eq!(kaiser.value_at(0.0), round_trip(&kaiser).value_at(0.0));
}

#[test]
fn a_design_refuses_an_invalid_field() {
    assert!(serde_json::from_str::<GaussianWindow>(r#"{"sigma":0.0}"#).is_err());
    assert!(serde_json::from_str::<TukeyWindow>(r#"{"alpha":1.5}"#).is_err());
    assert!(serde_json::from_str::<KaiserWindow>(r#"{"beta":-1.0}"#).is_err());
    assert!(serde_json::from_str::<KaiserWindow>("{}").is_err());
}

#[test]
fn a_named_cosine_window_saves_by_its_name() {
    for (window, name) in [
        (CosineWindow::RECTANGULAR, "Rectangular"),
        (CosineWindow::HANN, "Hann"),
        (CosineWindow::HAMMING, "Hamming"),
        (CosineWindow::BLACKMAN, "Blackman"),
        (CosineWindow::BLACKMAN_HARRIS, "BlackmanHarris"),
        (
            CosineWindow::BLACKMAN_HARRIS_SQUARED,
            "BlackmanHarrisSquared",
        ),
        (CosineWindow::NUTTALL, "Nuttall"),
        (CosineWindow::FLAT_TOP, "FlatTop"),
    ] {
        assert_eq!(
            serde_json::to_string(&window).unwrap(),
            format!("\"{name}\"")
        );
        assert_eq!(round_trip(&window), window);
    }
}

#[test]
fn a_cosine_window_with_no_name_is_refused() {
    let custom = CosineWindow::new(&[0.6, 0.4]);
    assert!(serde_json::to_string(&custom).is_err());
    assert!(serde_json::from_str::<CosineWindow>("\"Welch\"").is_err());
    assert!(serde_json::from_str::<CosineWindow>("[0.5, 0.5]").is_err());
}
