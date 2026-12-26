//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use serde::de::value::{Error as ValueError, SeqDeserializer};
use tutti_spectrum::{Bin, ColumnCount, Spectrum};

use crate::{
    GainRule, HpssConfig, KernelLength, LogSpectralAmplitude, Margin, MaskRule, NoiseProfile,
    OverSubtraction, Power, SearchWindow, Smoothing, SpectralFloor, SpectralSubtraction, Wiener,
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

fn bins(count: usize) -> ColumnCount<Bin> {
    ColumnCount::new(count)
}

#[test]
fn a_kernel_length_round_trips_and_refuses_an_even_or_a_negative_one() {
    for length in [1, 3, 17, 4_095] {
        let length = KernelLength::new(length).unwrap();
        assert_eq!(round_trip(&length), length);
    }
    assert_eq!(serde_json::to_string(&KernelLength::ONE).unwrap(), "1");
    for json in ["0", "2", "16", "-3", "\"17\"", "17.5"] {
        assert!(refused::<KernelLength>(json), "{json}");
    }
}

#[test]
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    let margin = Margin::new(2.5).unwrap();
    assert_eq!(round_trip(&margin), margin);
    for json in ["0.5", "1001.0", "\"2.0\""] {
        assert!(refused::<Margin>(json), "{json}");
    }
    let power = Power::new(0.1).unwrap();
    assert_eq!(round_trip(&power), power);
    for json in ["0.05", "16.5"] {
        assert!(refused::<Power>(json), "{json}");
    }
    let over = OverSubtraction::new(20.0).unwrap();
    assert_eq!(round_trip(&over), over);
    for json in ["0.9", "20.5"] {
        assert!(refused::<OverSubtraction>(json), "{json}");
    }
    let floor = SpectralFloor::new(0.25).unwrap();
    assert_eq!(round_trip(&floor), floor);
    for json in ["-0.1", "1.5"] {
        assert!(refused::<SpectralFloor>(json), "{json}");
    }
    let smoothing = Smoothing::new(0.999).unwrap();
    assert_eq!(round_trip(&smoothing), smoothing);
    for json in ["-0.1", "1.0"] {
        assert!(refused::<Smoothing>(json), "{json}");
    }
}

#[test]
fn the_mask_settings_round_trip_and_refuse_an_even_window_or_a_value_out_of_range() {
    let config = HpssConfig::new(
        KernelLength::new(31).unwrap(),
        KernelLength::new(5).unwrap(),
        MaskRule::Binary(Margin::new(3.0).unwrap()),
    );
    assert_eq!(round_trip(&config), config);
    assert_eq!(round_trip(&HpssConfig::default()), HpssConfig::default());
    for rule in [
        MaskRule::Soft(Power::new(1.0).unwrap()),
        MaskRule::Binary(Margin::NONE),
    ] {
        assert_eq!(round_trip(&rule), rule);
    }
    assert!(refused::<MaskRule>(r#"{"Soft":0.0}"#));
    assert!(refused::<MaskRule>(r#"{"Hard":2.0}"#));
    assert!(refused::<HpssConfig>(
        r#"{"time":16,"frequency":17,"rule":{"Soft":2.0}}"#
    ));
    assert!(refused::<HpssConfig>(
        r#"{"time":17,"frequency":17,"rule":{"Binary":0.5}}"#
    ));
}

#[test]
fn the_gain_rules_round_trip_without_their_state() {
    let subtraction = SpectralSubtraction::new(
        OverSubtraction::new(2.0).unwrap(),
        SpectralFloor::new(0.1).unwrap(),
    );
    assert_eq!(round_trip(&subtraction), subtraction);
    assert_eq!(
        round_trip(&SpectralSubtraction::default()),
        SpectralSubtraction::default()
    );

    let smoothing = Smoothing::new(0.9).unwrap();
    let floor = SpectralFloor::new(0.05).unwrap();
    let mut wiener = Wiener::new(bins(3), smoothing, floor);
    assert_eq!(round_trip(&wiener), wiener);
    let mut log_spectral = LogSpectralAmplitude::new(bins(3), smoothing, floor);
    assert_eq!(round_trip(&log_spectral), log_spectral);

    // A rule that has run saves its settings only: it is read back as after a reset, which is the
    // rule it was before it ran.
    let fresh = wiener.clone();
    let mut gains = [0.0f64; 3];
    wiener
        .gains(
            Spectrum::new(&[4.0, 2.0, 1.0]),
            Spectrum::new(&[1.0; 3]),
            tutti_spectrum::SpectrumMut::new(&mut gains),
        )
        .unwrap();
    assert_ne!(wiener, fresh);
    assert_eq!(round_trip(&wiener), fresh);
    log_spectral
        .gains(
            Spectrum::new(&[4.0, 2.0, 1.0]),
            Spectrum::new(&[1.0; 3]),
            tutti_spectrum::SpectrumMut::new(&mut gains),
        )
        .unwrap();
    assert_ne!(log_spectral, fresh_log(smoothing, floor));
    assert_eq!(round_trip(&log_spectral), fresh_log(smoothing, floor));

    // Bins past what a read allocates for, and a value out of its range.
    assert!(refused::<Wiener>(
        r#"{"bins":1048577,"smoothing":0.5,"floor":0.0}"#
    ));
    assert!(refused::<LogSpectralAmplitude>(
        r#"{"bins":18446744073709551615,"smoothing":0.5,"floor":0.0}"#
    ));
    let edge = Wiener::new(bins(1 << 20), smoothing, floor);
    assert_eq!(round_trip(&edge), edge);
    assert!(refused::<Wiener>(
        r#"{"bins":4,"smoothing":1.0,"floor":0.0}"#
    ));
    assert!(refused::<LogSpectralAmplitude>(
        r#"{"bins":4,"smoothing":0.5,"floor":2.0}"#
    ));
}

fn fresh_log(smoothing: Smoothing, floor: SpectralFloor) -> LogSpectralAmplitude {
    LogSpectralAmplitude::new(bins(3), smoothing, floor)
}

#[test]
fn a_noise_profile_round_trips_and_refuses_a_value_that_is_not_a_magnitude() {
    let profile = NoiseProfile::<f64>::from_magnitudes(Spectrum::new(&[0.0, 0.5, 2.0])).unwrap();
    assert_eq!(round_trip(&profile), profile);
    assert_eq!(serde_json::to_string(&profile).unwrap(), "[0.0,0.5,2.0]");
    let profile32 = NoiseProfile::<f32>::from_magnitudes(Spectrum::new(&[0.25, 4.0])).unwrap();
    assert_eq!(round_trip(&profile32), profile32);
    let silent = NoiseProfile::<f64>::silent(bins(4));
    assert_eq!(round_trip(&silent), silent);

    assert!(refused::<NoiseProfile<f64>>("[0.5,-0.25]"));
    assert!(refused::<NoiseProfile<f64>>(r#"{"magnitudes":[0.5]}"#));
    // JSON has no NaN or infinity, so the values come from a sequence of floats.
    let read64 = |values: [f64; 3]| {
        NoiseProfile::<f64>::deserialize(SeqDeserializer::<_, ValueError>::new(values.into_iter()))
    };
    let read32 = |values: [f32; 3]| {
        NoiseProfile::<f32>::deserialize(SeqDeserializer::<_, ValueError>::new(values.into_iter()))
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(read64([0.5, bad, 0.5]).is_err(), "{bad}");
        assert!(read32([0.5, bad as f32, 0.5]).is_err(), "{bad} as f32");
    }
    assert!(read64([0.5, 1.0, 0.0]).is_ok());
    assert!(read32([0.5, 1.0, 0.0]).is_ok());
}

#[test]
fn a_search_window_round_trips_and_refuses_what_its_constructor_refuses() {
    for window in [
        SearchWindow::default(),
        SearchWindow::new(2, 1).unwrap(),
        SearchWindow::new(4, 250).unwrap(),
    ] {
        assert_eq!(round_trip(&window), window);
    }
    assert!(refused::<SearchWindow>(
        r#"{"sub_windows":1,"sub_window_frames":12}"#
    ));
    assert!(refused::<SearchWindow>(
        r#"{"sub_windows":8,"sub_window_frames":0}"#
    ));
    // The product of the two counts does not fit a `usize`, or passes the longest search.
    assert!(refused::<SearchWindow>(
        r#"{"sub_windows":2,"sub_window_frames":32769}"#
    ));
    assert!(refused::<SearchWindow>(
        r#"{"sub_windows":4294967296,"sub_window_frames":4294967296}"#
    ));
    assert!(refused::<SearchWindow>(r#"{"sub_windows":8}"#));
}

#[cfg(feature = "stft")]
#[test]
fn a_lifter_round_trips_and_refuses_zero() {
    use crate::Lifter;

    for cutoff in [1, 40, 4_000] {
        let lifter = Lifter::new(cutoff).unwrap();
        assert_eq!(round_trip(&lifter), lifter);
    }
    assert_eq!(
        serde_json::to_string(&Lifter::new(30).unwrap()).unwrap(),
        "30"
    );
    for json in ["0", "-1", "\"30\"", "2.5"] {
        assert!(refused::<Lifter>(json), "{json}");
    }
}

#[cfg(feature = "stft")]
#[test]
fn the_part_an_hpss_writes_saves_under_its_name() {
    use crate::Part;
    for (value, json) in [
        (Part::Harmonic, r#""Harmonic""#),
        (Part::Percussive, r#""Percussive""#),
        (Part::Residual, r#""Residual""#),
        (Part::HarmonicAndPercussive, r#""HarmonicAndPercussive""#),
    ] {
        assert_eq!(serde_json::to_string(&value).unwrap(), json);
        assert_eq!(serde_json::from_str::<Part>(json).unwrap(), value);
    }
    assert!(serde_json::from_str::<Part>(r#""Both""#).is_err());
}
