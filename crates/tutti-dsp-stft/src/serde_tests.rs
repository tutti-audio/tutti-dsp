//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_dsp_window::{CosineWindow, KaiserBeta, KaiserWindow};
use tutti_units::{Normalized, SampleRate, Samples};

use crate::{ColaGeometry, HopSize, StftGeometry, StftWindow, WindowLength};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

fn geometry(length: usize, hop: usize) -> StftGeometry {
    StftGeometry::new(
        SampleRate::new(48_000.0).unwrap(),
        WindowLength::new(Samples::new(length)).unwrap(),
        HopSize::new(Samples::new(hop)).unwrap(),
    )
}

fn kaiser() -> KaiserWindow {
    KaiserWindow::new(KaiserBeta::new(8.0).unwrap())
}

#[test]
fn the_length_and_the_hop_round_trip_and_refuse_zero() {
    let length = WindowLength::new(Samples::new(1_024)).unwrap();
    assert_eq!(round_trip(&length), length);
    let hop = HopSize::new(Samples::new(1)).unwrap();
    assert_eq!(round_trip(&hop), hop);
    for json in ["0", "-1", "1.5", "\"1\""] {
        assert!(
            serde_json::from_str::<WindowLength>(json).is_err(),
            "{json}"
        );
        assert!(serde_json::from_str::<HopSize>(json).is_err(), "{json}");
    }
}

#[cfg(feature = "fft")]
#[test]
fn the_pitch_shift_round_trips_and_refuses_a_value_outside_its_range() {
    use crate::PitchShift;
    for cents in [-2_400.0, -0.5, 0.0, 1_200.0, 2_400.0] {
        let shift = PitchShift::new(cents).unwrap();
        assert_eq!(round_trip(&shift), shift);
    }
    for json in ["2400.5", "-2401.0", "\"0\""] {
        assert!(serde_json::from_str::<PitchShift>(json).is_err(), "{json}");
    }
}

#[test]
fn a_window_round_trips_by_its_name_or_its_beta() {
    for window in [
        StftWindow::from(CosineWindow::HANN),
        StftWindow::from(CosineWindow::BLACKMAN_HARRIS),
        StftWindow::from(kaiser()),
    ] {
        assert_eq!(round_trip(&window), window);
    }
    let json = serde_json::to_string(&StftWindow::from(CosineWindow::HAMMING)).unwrap();
    assert!(json.contains("Hamming"), "{json}");
    // An unknown cosine window, an unknown variant and a Kaiser beta outside its range.
    for json in [
        r#"{"Cosine":"Triangle"}"#,
        r#""Hann""#,
        r#"{"Kaiser":{"beta":-1.0}}"#,
    ] {
        assert!(serde_json::from_str::<StftWindow>(json).is_err(), "{json}");
    }
    // A cosine window of terms no constant names has no saved form.
    static TERMS: [f64; 2] = [0.6, 0.4];
    let unnamed = StftWindow::from(CosineWindow::new(&TERMS));
    assert!(serde_json::to_string(&unnamed).is_err());
}

#[test]
fn a_geometry_round_trips_with_each_window() {
    let hann = geometry(1_024, 256);
    assert_eq!(round_trip(&hann), hann);
    let kaiser = geometry(2_048, 512).with_window(kaiser());
    assert_eq!(round_trip(&kaiser), kaiser);
    // A hop wider than the window is a geometry that analyses.
    let wide = geometry(256, 1_024).with_window(CosineWindow::BLACKMAN);
    assert_eq!(round_trip(&wide), wide);
}

#[test]
fn a_geometry_refuses_a_broken_field() {
    let read = |length: &str, hop: &str, rate: &str| {
        serde_json::from_str::<StftGeometry>(&format!(
            r#"{{"length":{length},"hop":{hop},"rate":{rate},"window":{{"Cosine":"Hann"}}}}"#
        ))
    };
    assert!(read("1024", "256", "48000.0").is_ok());
    assert!(read("0", "256", "48000.0").is_err());
    assert!(read("1024", "0", "48000.0").is_err());
    assert!(read("1024", "256", "0.0").is_err());
    assert!(read("1024", "256", "-48000.0").is_err());
}

#[test]
fn an_exact_cola_geometry_round_trips() {
    let exact = ColaGeometry::try_from(geometry(1_024, 256)).unwrap();
    let back = round_trip(&exact);
    assert_eq!(back, exact);
    assert_eq!(back.hop(), Samples::new(256));
    // An exact overlap saves the width of an exact overlap, not the rounding it happens to leave.
    let saved = serde_json::to_value(exact).unwrap();
    assert_eq!(saved["ripple_bound"].as_f64(), Some(1e-9));
}

#[test]
fn a_kaiser_cola_geometry_round_trips_with_its_ripple() {
    let bound = Normalized::new(1e-3).unwrap();
    let wide = geometry(1_024, 1_024).with_window(kaiser());
    let hop = wide.hop_within(bound).unwrap();
    let flat = StftGeometry::new(
        wide.sample_rate(),
        WindowLength::new(wide.length()).unwrap(),
        hop,
    )
    .with_window(kaiser());
    let cola = ColaGeometry::within(flat, bound).unwrap();
    assert_eq!(round_trip(&cola), cola);
    // The saved bound is the ripple the geometry has, not the looser bound it was built with.
    let json = serde_json::to_string(&cola).unwrap();
    let saved = serde_json::from_str::<serde_json::Value>(&json).unwrap();
    let ripple = saved["ripple_bound"].as_f64().unwrap();
    assert!(
        ripple <= bound.get() && ripple >= flat.ripple().get(),
        "{json}"
    );
}

#[test]
fn a_cola_geometry_refuses_what_within_refuses() {
    let form = |geometry: &StftGeometry, bound: f64| {
        let mut saved = serde_json::to_value(geometry).unwrap();
        saved = serde_json::json!({ "geometry": saved, "ripple_bound": bound });
        serde_json::from_value::<ColaGeometry>(saved)
    };
    // A Hann window at a quarter hop is exact; at a half hop it ripples past the exact bound.
    assert!(form(&geometry(1_024, 256), 1e-9).is_ok());
    assert!(form(&geometry(1_024, 512), 1e-9).is_err());
    assert!(form(&geometry(1_024, 512), 1.0).is_ok());
    // A Kaiser window is never exact: a bound of zero refuses it.
    let kaiser = geometry(1_024, 256).with_window(kaiser());
    assert!(form(&kaiser, 0.0).is_err());
    assert!(form(&kaiser, 1.0).is_ok());
    // A hop that does not divide the length, or exceeds it, whatever the bound.
    assert!(form(&geometry(1_000, 300), 1.0).is_err());
    assert!(form(&geometry(256, 1_024), 1.0).is_err());
    // A bound outside `0..=1`.
    assert!(form(&geometry(1_024, 256), 1.5).is_err());
    assert!(form(&geometry(1_024, 256), -0.1).is_err());
}

#[cfg(feature = "fft")]
#[test]
fn the_transients_setting_saves_under_its_name() {
    use crate::Transients;
    for (value, json) in [
        (Transients::Preserve, r#""Preserve""#),
        (Transients::Off, r#""Off""#),
    ] {
        assert_eq!(serde_json::to_string(&value).unwrap(), json);
        assert_eq!(serde_json::from_str::<Transients>(json).unwrap(), value);
    }
    assert!(serde_json::from_str::<Transients>(r#""On""#).is_err());
}
