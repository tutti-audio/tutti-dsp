//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_dsp_recursive_design::CrossoverDesign;
use tutti_units::{
    Amplitude, Ballistics, CompressionRatio, Db, Hz, Q, SampleRate, Seconds, Semitones,
};

use crate::{
    BandControls, BrickwallControls, ChannelWeight, ChannelWeights, CompressorCurve,
    DynamicEqControls, DynamicMode, DynamicsControls, EnvelopeFilterControls, FilterResponse,
    GateControls, KWeighting, KeyFilter, LevellerControls, LimiterControls, LimiterCurve,
    Lookahead, MultibandControls, TransientControls, TransientDetectorDesign, TransientThreshold,
    TransientTime, TransientTimes, UpwardCompressorCurve, UpwardExpanderCurve,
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

fn ratio(x: f64) -> CompressionRatio {
    CompressionRatio::new(x).unwrap()
}

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

#[test]
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    let lookahead = Lookahead::new(Seconds::new(0.0125)).unwrap();
    assert_eq!(round_trip(&lookahead), lookahead);
    assert_eq!(round_trip(&Lookahead::DEFAULT), Lookahead::DEFAULT);
    for json in ["0.0", "1.5", "-0.1", "\"0.01\""] {
        assert!(refused::<Lookahead>(json), "{json}");
    }
    let threshold = TransientThreshold::new(Amplitude::new(0.125).unwrap()).unwrap();
    assert_eq!(round_trip(&threshold), threshold);
    for json in ["0.0", "-0.5"] {
        assert!(refused::<TransientThreshold>(json), "{json}");
    }
    let time = TransientTime::new(Seconds::new(0.0025)).unwrap();
    assert_eq!(round_trip(&time), time);
    for json in ["0.00001", "1.5"] {
        assert!(refused::<TransientTime>(json), "{json}");
    }
}

#[test]
fn the_compressor_curves_round_trip_through_their_constructors() {
    let compressor = CompressorCurve::new(Db::new(-18.0), Some(ratio(4.0)), Db::new(6.0)).unwrap();
    assert_eq!(round_trip(&compressor), compressor);
    assert_eq!(
        round_trip(&CompressorCurve::default()),
        CompressorCurve::default()
    );
    // A ratio of `None` is a hard limit, and is saved as `null`.
    let hard = CompressorCurve::new(Db::new(-6.0), None, Db::new(0.0)).unwrap();
    assert_eq!(round_trip(&hard), hard);
    assert!(serde_json::to_value(hard).unwrap()["ratio"].is_null());
    let upward = UpwardCompressorCurve::new(
        Db::new(-50.0),
        Some(ratio(3.0)),
        Db::new(4.0),
        Db::new(12.0),
    )
    .unwrap();
    assert_eq!(round_trip(&upward), upward);
    let expander =
        UpwardExpanderCurve::new(Db::new(-30.0), ratio(2.0), Db::new(0.0), Db::new(18.0)).unwrap();
    assert_eq!(round_trip(&expander), expander);
    // The curve read back computes the same.
    let input = Db::new(-10.0);
    assert_eq!(
        round_trip(&compressor).output(input),
        compressor.output(input)
    );
    assert_eq!(round_trip(&upward).lift(input), upward.lift(input));
}

#[test]
fn the_compressor_curves_refuse_what_their_constructors_refuse() {
    // A ratio under 1, a knee past 400 dB and a negative one.
    assert!(refused::<CompressorCurve>(
        r#"{"threshold":-6.0,"ratio":0.5,"knee":0.0}"#
    ));
    assert!(refused::<CompressorCurve>(
        r#"{"threshold":-6.0,"ratio":2.0,"knee":401.0}"#
    ));
    assert!(refused::<CompressorCurve>(
        r#"{"threshold":-6.0,"ratio":2.0,"knee":-1.0}"#
    ));
    assert!(refused::<CompressorCurve>(
        r#"{"threshold":-6.0,"ratio":2.0}"#
    ));
    // A range outside 0 to 400 dB.
    let upward =
        |range: &str| format!(r#"{{"threshold":-6.0,"ratio":2.0,"knee":0.0,"range":{range}}}"#);
    assert!(refused::<UpwardCompressorCurve>(&upward("-1.0")));
    assert!(refused::<UpwardCompressorCurve>(&upward("500.0")));
    assert!(!refused::<UpwardCompressorCurve>(&upward("12.0")));
    assert!(refused::<UpwardExpanderCurve>(&upward("500.0")));
    // An expander has a ratio, not an `Option`: `null` (no limit) is refused.
    let infinite = r#"{"threshold":-6.0,"ratio":null,"knee":0.0,"range":12.0}"#;
    assert!(refused::<UpwardExpanderCurve>(infinite));
    assert!(!refused::<UpwardCompressorCurve>(infinite));
}

#[test]
fn a_limiter_curve_round_trips_and_refuses_amplitudes_its_constructor_cannot_make() {
    for (threshold, ceiling) in [(-6.0, -0.3), (-20.0, -1.0), (0.0, 0.0), (-3.0, 6.0)] {
        let curve = LimiterCurve::new(Db::new(threshold), Db::new(ceiling)).unwrap();
        assert_eq!(round_trip(&curve), curve);
    }
    // A gap past the clamp, and a ceiling far above the threshold.
    let wide = LimiterCurve::new(Db::new(-300.0), Db::new(300.0)).unwrap();
    assert_eq!(round_trip(&wide), wide);
    let peak = Amplitude::new(2.0).unwrap();
    let curve = LimiterCurve::new(Db::new(-6.0), Db::new(-0.3)).unwrap();
    assert_eq!(round_trip(&curve).gain(peak), curve.gain(peak));

    let form = |threshold: &str, over: &str, below: &str| {
        format!(r#"{{"threshold":{threshold},"over":{over},"below":{below}}}"#)
    };
    assert!(!refused::<LimiterCurve>(&form("0.5", "1.0", "1.0")));
    // A threshold under the smallest normal f32, zero and negative.
    assert!(refused::<LimiterCurve>(&form("1e-39", "1.0", "1.0")));
    assert!(refused::<LimiterCurve>(&form("0.0", "1.0", "1.0")));
    assert!(refused::<LimiterCurve>(&form("-0.5", "1.0", "1.0")));
    // A level over the threshold that no f32 gain holds, past 1e37, or negative.
    assert!(refused::<LimiterCurve>(&form("1e-30", "1e10", "0.0")));
    assert!(refused::<LimiterCurve>(&form("1e5", "2e37", "1.0")));
    assert!(refused::<LimiterCurve>(&form("0.5", "-1.0", "0.0")));
    // A bound is met to within a relative 1e-9, which a text format's rounding can move it by.
    assert!(!refused::<LimiterCurve>(&form(
        "1e30",
        "1.0000000001e37",
        "0.0"
    )));
    assert!(refused::<LimiterCurve>(&form(
        "1e30",
        "1.00000001e37",
        "0.0"
    )));
    // A gain below the threshold above the level over it, and a negative one.
    assert!(refused::<LimiterCurve>(&form("0.5", "1.0", "2.5")));
    assert!(refused::<LimiterCurve>(&form("0.5", "1.0", "-0.5")));
    assert!(refused::<LimiterCurve>(r#"{"threshold":0.5,"over":1.0}"#));
}

#[test]
fn the_processor_controls_round_trip() {
    let gate = GateControls {
        threshold: Db::new(-50.0),
        times: times(0.005, 0.25),
        hold: Seconds::new(0.05),
        range: Db::new(40.0),
        ratio: Some(ratio(3.0)),
        key_filter: KeyFilter::HighPass {
            cutoff: Hz::new(120.0),
            q: Q::new(0.75).unwrap(),
        },
    };
    assert_eq!(round_trip(&gate), gate);
    // The default gate's ratio is `None`, saved as `null`.
    assert_eq!(
        round_trip(&GateControls::default()),
        GateControls::default()
    );
    assert!(serde_json::to_value(GateControls::default()).unwrap()["ratio"].is_null());
    assert!(refused::<GateControls>(
        r#"{"threshold":-40.0,"times":[0.0,0.0],"hold":0.0,"range":0.0,"ratio":null,"key_filter":"Loud"}"#
    ));
    // The times are read through `Ballistics`: a negative one is refused.
    assert!(refused::<GateControls>(
        r#"{"threshold":-40.0,"times":[-1.0,0.0],"hold":0.0,"range":0.0,"ratio":null,"key_filter":"Off"}"#
    ));

    let limiter = LimiterControls {
        threshold: Db::new(-9.0),
        ceiling: Db::new(-1.0),
        release: Seconds::new(0.25),
    };
    assert_eq!(round_trip(&limiter), limiter);
    assert_eq!(
        round_trip(&LimiterControls::DEFAULT),
        LimiterControls::DEFAULT
    );
    let brickwall = BrickwallControls {
        ceiling: Db::new(-2.0),
    };
    assert_eq!(round_trip(&brickwall), brickwall);
    let leveller = LevellerControls {
        target: Db::new(-16.0),
        max_boost: Db::new(9.0),
        max_cut: Db::new(6.0),
        gate: Db::new(-60.0),
        times: times(0.25, 1.5),
    };
    assert_eq!(round_trip(&leveller), leveller);
    assert_eq!(
        round_trip(&LevellerControls::default()),
        LevellerControls::default()
    );
    let transient = TransientControls {
        attack: Db::new(6.0),
        sustain: Db::new(-3.0),
    };
    assert_eq!(round_trip(&transient), transient);
    assert_eq!(
        round_trip(&TransientControls::DEFAULT),
        TransientControls::DEFAULT
    );
    let envelope = EnvelopeFilterControls {
        base: Hz::new(400.0),
        depth: Semitones::new(36.0),
        q: Q::new(2.0).unwrap(),
        times: times(0.02, 0.2),
    };
    assert_eq!(round_trip(&envelope), envelope);
    for response in [
        FilterResponse::LowPass,
        FilterResponse::BandPass,
        FilterResponse::HighPass,
    ] {
        assert_eq!(round_trip(&response), response);
    }
    assert!(refused::<FilterResponse>(r#""Notch""#));
    assert!(refused::<EnvelopeFilterControls>(
        r#"{"base":400.0,"depth":12.0,"q":-1.0,"times":[0.0,0.0]}"#
    ));
}

#[test]
fn the_key_filter_and_the_curve_generic_controls_round_trip() {
    for filter in [
        KeyFilter::Off,
        KeyFilter::HighPass {
            cutoff: Hz::new(80.0),
            q: Q::BUTTERWORTH,
        },
        KeyFilter::BandPass {
            cutoff: Hz::new(2_000.0),
            q: Q::new(1.5).unwrap(),
        },
    ] {
        assert_eq!(round_trip(&filter), filter);
    }
    assert!(refused::<KeyFilter>(
        r#"{"LowPass":{"cutoff":80.0,"q":0.7}}"#
    ));
    let curve = CompressorCurve::new(Db::new(-12.0), Some(ratio(2.5)), Db::new(3.0)).unwrap();
    let controls = DynamicsControls {
        curve,
        times: times(0.01, 0.125),
        makeup: Db::new(3.0),
        key_filter: KeyFilter::Off,
    };
    assert_eq!(round_trip(&controls), controls);
    assert_eq!(
        round_trip(&DynamicsControls::<CompressorCurve>::default()),
        DynamicsControls::<CompressorCurve>::default()
    );
    // The curve inside is read through its constructor.
    let json = serde_json::to_string(&controls)
        .unwrap()
        .replace("2.5", "0.5");
    assert!(refused::<DynamicsControls<CompressorCurve>>(&json));
}

#[test]
fn the_dynamic_equalizer_and_multiband_designs_round_trip() {
    let eq = DynamicEqControls {
        centre: Hz::new(3_000.0),
        q: Q::new(2.0).unwrap(),
        mode: DynamicMode::Upward,
        threshold: Db::new(-30.0),
        knee: Db::new(6.0),
        ratio: Some(ratio(3.0)),
        times: times(0.002, 0.125),
        range: Db::new(9.0),
    };
    assert_eq!(round_trip(&eq), eq);
    assert_eq!(
        round_trip(&DynamicEqControls::default()),
        DynamicEqControls::default()
    );
    assert!(refused::<DynamicMode>(r#""Sideways""#));

    let crossover =
        CrossoverDesign::new(&[Hz::new(200.0), Hz::new(2_000.0)], SampleRate::HZ_48000).unwrap();
    let mut multiband = MultibandControls::new(crossover);
    multiband.bands[1] = BandControls {
        compressor: DynamicsControls::new(
            CompressorCurve::new(Db::new(-20.0), Some(ratio(3.0)), Db::new(2.0)).unwrap(),
        ),
        bypass: true,
        solo: false,
    };
    multiband.bands[2].solo = true;
    assert_eq!(round_trip(&multiband), multiband);
    // The crossover is read through its constructor: a split at Nyquist is refused.
    let value = serde_json::to_value(multiband).unwrap();
    let mut broken = value.clone();
    broken["crossover"]["frequencies"] = serde_json::json!([200.0, 30_000.0]);
    assert!(serde_json::from_value::<MultibandControls>(broken).is_err());
    let mut short = value;
    short["bands"] = serde_json::json!([]);
    assert!(serde_json::from_value::<MultibandControls>(short).is_err());
}

#[test]
fn the_transient_detector_design_round_trips_and_refuses_times_out_of_order() {
    let times = TransientTimes::new(
        TransientTime::new(Seconds::new(0.002)).unwrap(),
        TransientTime::new(Seconds::new(0.05)).unwrap(),
    )
    .unwrap();
    assert_eq!(round_trip(&times), times);
    assert_eq!(
        round_trip(&TransientTimes::default()),
        TransientTimes::default()
    );
    assert!(refused::<TransientTimes>(r#"{"fast":0.05,"slow":0.002}"#));
    assert!(refused::<TransientTimes>(r#"{"fast":0.01,"slow":0.01}"#));
    assert!(refused::<TransientTimes>(r#"{"fast":0.00001,"slow":0.01}"#));
    let design = TransientDetectorDesign {
        threshold: TransientThreshold::new(Amplitude::new(0.2).unwrap()).unwrap(),
        times,
        min_gap: Seconds::new(0.125),
    };
    assert_eq!(round_trip(&design), design);
    assert_eq!(
        round_trip(&TransientDetectorDesign::default()),
        TransientDetectorDesign::default()
    );
}

#[test]
fn the_k_weighting_is_saved_as_its_rate_and_designed_again_on_read() {
    for rate in [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ] {
        let weighting = KWeighting::new(rate).unwrap();
        let back = round_trip(&weighting);
        assert_eq!(back, weighting);
        assert_eq!(
            back.gain(Hz::new(1_000.0)),
            weighting.gain(Hz::new(1_000.0))
        );
    }
    assert_eq!(
        serde_json::to_value(KWeighting::new(SampleRate::HZ_48000).unwrap()).unwrap(),
        serde_json::json!({ "rate": 48_000.0 })
    );
    // A rate at which the filters cannot be designed is the design's refusal.
    assert!(refused::<KWeighting>(r#"{"rate":100.0}"#));
    assert!(refused::<KWeighting>(r#"{"rate":0.0}"#));
}

#[test]
fn the_channel_weights_round_trip_and_refuse_an_empty_list() {
    for weight in [
        ChannelWeight::Silent,
        ChannelWeight::Unity,
        ChannelWeight::Surround,
    ] {
        assert_eq!(round_trip(&weight), weight);
    }
    assert!(refused::<ChannelWeight>(r#""Loud""#));
    let weights = ChannelWeights::new([
        ChannelWeight::Unity,
        ChannelWeight::Unity,
        ChannelWeight::Unity,
        ChannelWeight::Silent,
        ChannelWeight::Surround,
        ChannelWeight::Surround,
    ])
    .unwrap();
    assert_eq!(round_trip(&weights), weights);
    assert_eq!(
        serde_json::to_string(&weights).unwrap(),
        r#"["Unity","Unity","Unity","Silent","Surround","Surround"]"#
    );
    assert!(refused::<ChannelWeights>("[]"));
    assert!(refused::<ChannelWeights>(r#"["Unity","Heavy"]"#));
}
