//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use tutti_dsp_interpolation::{Curvature, Exponent, Law};
use tutti_units::{
    Amplitude, Cents, Db, FrequencyRatio, Gain, Hz, ModulationIndex, Normalized, Phase, Seconds,
};

use crate::{
    AdditiveControls, Algorithm, ClickControls, ClickKind, EnvelopeCurve, EnvelopePace,
    EnvelopeStages, FmControls, FmPatch, FofControls, Formant, Formants, GrainSettings,
    HarmonicSeries, MaxGrains, ModalControls, Mode, ModeCount, Modes, Operator, OperatorCount,
    OperatorFrequency, OperatorSpec, Partial, PartialCount, Partials, PulseCount, Route, Voice,
    VosimControls, Vowel,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

fn operator(k: u8) -> Operator {
    Operator::new(k).unwrap()
}

fn count(n: u8) -> OperatorCount {
    OperatorCount::new(n).unwrap()
}

#[test]
fn the_range_types_round_trip_at_their_ends_and_refuse_a_value_outside() {
    for n in [1, 256] {
        assert_eq!(round_trip(&PartialCount::new(n).unwrap()).get(), n);
    }
    for n in [1, 6] {
        assert_eq!(round_trip(&count(n)).get(), n);
    }
    for k in [0, 5] {
        assert_eq!(round_trip(&operator(k)).get(), k);
    }
    for n in [1, 64] {
        assert_eq!(round_trip(&ModeCount::new(n).unwrap()).get(), n);
        assert_eq!(round_trip(&PulseCount::new(n).unwrap()).get(), n);
    }
    for n in [1, 1_024] {
        assert_eq!(round_trip(&MaxGrains::new(n).unwrap()).get(), n);
    }
    let refused = |what: &str, ok: bool| assert!(!ok, "{what}");
    refused(
        "partials 0",
        serde_json::from_str::<PartialCount>("0").is_ok(),
    );
    refused(
        "partials 257",
        serde_json::from_str::<PartialCount>("257").is_ok(),
    );
    refused(
        "operators 0",
        serde_json::from_str::<OperatorCount>("0").is_ok(),
    );
    refused(
        "operators 7",
        serde_json::from_str::<OperatorCount>("7").is_ok(),
    );
    refused("operator 6", serde_json::from_str::<Operator>("6").is_ok());
    refused(
        "operator -1",
        serde_json::from_str::<Operator>("-1").is_ok(),
    );
    refused("modes 0", serde_json::from_str::<ModeCount>("0").is_ok());
    refused("modes 65", serde_json::from_str::<ModeCount>("65").is_ok());
    refused("pulses 0", serde_json::from_str::<PulseCount>("0").is_ok());
    refused(
        "pulses 65",
        serde_json::from_str::<PulseCount>("65").is_ok(),
    );
    refused("grains 0", serde_json::from_str::<MaxGrains>("0").is_ok());
    refused(
        "grains 1025",
        serde_json::from_str::<MaxGrains>("1025").is_ok(),
    );
}

#[cfg(feature = "fft")]
#[test]
fn the_table_size_is_a_power_of_two_from_16_to_65536() {
    use crate::TableSize;
    for n in [16, 2_048, 65_536] {
        assert_eq!(round_trip(&TableSize::new(n).unwrap()).get(), n);
    }
    for json in ["0", "8", "24", "2047", "131072"] {
        assert!(serde_json::from_str::<TableSize>(json).is_err(), "{json}");
    }
}

#[test]
fn partials_round_trip_and_refuse_a_count_outside_their_range() {
    let partial = Partial::new(
        FrequencyRatio::new(3.0).unwrap(),
        Amplitude::new(0.25).unwrap(),
    )
    .with_phase(Phase::new(0.5).unwrap());
    assert_eq!(round_trip(&partial), partial);
    for series in [
        HarmonicSeries::Sawtooth,
        HarmonicSeries::Square,
        HarmonicSeries::Triangle,
    ] {
        assert_eq!(round_trip(&series), series);
        let partials = Partials::harmonics(series, PartialCount::new(16).unwrap());
        assert_eq!(round_trip(&partials), partials);
    }
    let one = Partials::try_from(&[partial][..]).unwrap();
    assert_eq!(round_trip(&one), one);

    let list = |n: usize| {
        let one = serde_json::to_string(&partial).unwrap();
        format!("[{}]", vec![one; n].join(","))
    };
    assert!(serde_json::from_str::<Partials>(&list(256)).is_ok());
    assert!(serde_json::from_str::<Partials>(&list(257)).is_err());
    assert!(serde_json::from_str::<Partials>("[]").is_err());
    // A partial inside is read through its own types: a ratio of zero, a negative amplitude and a
    // phase of one whole cycle.
    for bad in [
        r#"{"ratio":0.0,"amplitude":1.0,"phase":0.0}"#,
        r#"{"ratio":1.0,"amplitude":-1.0,"phase":0.0}"#,
        r#"{"ratio":1.0,"amplitude":1.0,"phase":1.0}"#,
    ] {
        assert!(serde_json::from_str::<Partial>(bad).is_err(), "{bad}");
        assert!(
            serde_json::from_str::<Partials>(&format!("[{bad}]")).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn an_algorithm_round_trips_through_its_routes_and_carriers() {
    for algorithm in [
        Algorithm::chain(count(1)),
        Algorithm::chain(count(4)),
        Algorithm::chain(count(6)),
        Algorithm::parallel(count(3)),
        Algorithm::parallel(count(6)),
    ] {
        assert_eq!(round_trip(&algorithm), algorithm);
    }
    // Two stacks with a feedback, and a modulator that reaches two carriers.
    let routes = [
        Route {
            modulator: operator(0),
            target: operator(0),
        },
        Route {
            modulator: operator(0),
            target: operator(1),
        },
        Route {
            modulator: operator(0),
            target: operator(2),
        },
        Route {
            modulator: operator(3),
            target: operator(4),
        },
    ];
    let built = Algorithm::try_from((
        count(5),
        &routes[..],
        &[operator(1), operator(2), operator(4)][..],
    ))
    .unwrap();
    let back = round_trip(&built);
    assert_eq!(back, built);
    assert!(back.has_route(operator(0), operator(0)) && back.has_route(operator(3), operator(4)));
    assert!(
        !back.has_route(operator(1), operator(2))
            && back.is_carrier(operator(4))
            && !back.is_carrier(operator(0))
    );
}

#[test]
fn an_algorithm_refuses_what_try_from_refuses() {
    let read = |json: &str| serde_json::from_str::<Algorithm>(json);
    let ok = r#"{"count":3,"routes":[{"modulator":0,"target":1}],"carriers":[1,2]}"#;
    assert!(read(ok).is_ok());
    // A route running backwards, a route and a carrier past the count, and no carrier.
    assert!(read(r#"{"count":3,"routes":[{"modulator":2,"target":1}],"carriers":[1]}"#).is_err());
    assert!(read(r#"{"count":3,"routes":[{"modulator":0,"target":3}],"carriers":[1]}"#).is_err());
    assert!(read(r#"{"count":3,"routes":[],"carriers":[3]}"#).is_err());
    assert!(read(r#"{"count":3,"routes":[],"carriers":[]}"#).is_err());
    // A count outside its range and an operator outside `0..=5`.
    assert!(read(r#"{"count":7,"routes":[],"carriers":[0]}"#).is_err());
    assert!(read(r#"{"count":3,"routes":[],"carriers":[6]}"#).is_err());
}

#[test]
fn an_fm_patch_round_trips_with_one_spec_per_operator() {
    let specs = [
        OperatorSpec::new(OperatorFrequency::Ratio(FrequencyRatio::new(2.0).unwrap())),
        OperatorSpec {
            frequency: OperatorFrequency::Fixed(Hz::new(100.0)),
            level: Amplitude::new(0.5).unwrap(),
        },
        OperatorSpec::new(OperatorFrequency::Ratio(FrequencyRatio::UNISON)),
    ];
    let patch = FmPatch::new(Algorithm::chain(count(3))).with_operators(&specs);
    let back = round_trip(&patch);
    assert_eq!(back, patch);
    assert_eq!(back.algorithm(), Algorithm::chain(count(3)));
    // The default patch of every width is a patch.
    for n in 1..=6 {
        let patch = FmPatch::new(Algorithm::parallel(count(n)));
        assert_eq!(round_trip(&patch), patch);
    }
}

#[test]
fn an_fm_patch_refuses_a_number_of_specs_that_is_not_the_operator_count() {
    let spec = r#"{"frequency":{"Ratio":1.0},"level":1.0}"#;
    let json = |specs: usize| {
        format!(
            r#"{{"algorithm":{{"count":2,"routes":[],"carriers":[0,1]}},"operators":[{}]}}"#,
            vec![spec; specs].join(",")
        )
    };
    assert!(serde_json::from_str::<FmPatch>(&json(2)).is_ok());
    assert!(serde_json::from_str::<FmPatch>(&json(1)).is_err());
    assert!(serde_json::from_str::<FmPatch>(&json(3)).is_err());
    assert!(serde_json::from_str::<FmPatch>(&json(0)).is_err());
}

#[test]
fn the_modes_round_trip_and_refuse_a_count_outside_their_range() {
    let mode = Mode::new(Hz::new(220.0), Seconds::new(1.5), Gain::new(-0.5));
    assert_eq!(round_trip(&mode), mode);
    let drum = Modes::circular_membrane(
        Hz::new(100.0),
        Seconds::new(1.0),
        ModeCount::new(8).unwrap(),
        Normalized::new(0.5).unwrap(),
    );
    assert_eq!(round_trip(&drum), drum);
    let plate = Modes::rectangular_membrane(
        Hz::new(120.0),
        FrequencyRatio::new(1.5).unwrap(),
        Seconds::new(0.8),
        ModeCount::new(64).unwrap(),
        Normalized::new(0.1).unwrap(),
    );
    assert_eq!(round_trip(&plate), plate);

    let list = |n: usize| {
        format!(
            "[{}]",
            vec![serde_json::to_string(&mode).unwrap(); n].join(",")
        )
    };
    assert!(serde_json::from_str::<Modes>(&list(64)).is_ok());
    assert!(serde_json::from_str::<Modes>(&list(65)).is_err());
    assert!(serde_json::from_str::<Modes>("[]").is_err());
}

#[test]
fn the_controls_round_trip() {
    let additive = AdditiveControls {
        frequency: Hz::new(261.6),
        level: Amplitude::new(0.4).unwrap(),
    };
    assert_eq!(round_trip(&additive), additive);
    assert_eq!(round_trip(&FmControls::DEFAULT), FmControls::DEFAULT);
    let fm = FmControls {
        frequency: Hz::new(110.0),
        level: Amplitude::new(0.8).unwrap(),
        index: ModulationIndex::new(3.5).unwrap(),
        feedback: ModulationIndex::new(0.7).unwrap(),
    };
    assert_eq!(round_trip(&fm), fm);
    let modal = ModalControls {
        frequency: Hz::new(180.0),
        decay: Seconds::new(2.0),
    };
    assert_eq!(round_trip(&modal), modal);
    let vosim = VosimControls {
        formant: Hz::new(800.0),
        pulses: PulseCount::new(5).unwrap(),
        decay: Normalized::new(0.9).unwrap(),
    };
    assert_eq!(round_trip(&vosim), vosim);
    let fof = FofControls {
        formant: Hz::new(650.0),
        bandwidth: Hz::new(80.0),
        rise: Seconds::new(0.003),
        duration: Seconds::new(0.02),
    };
    assert_eq!(round_trip(&fof), fof);
    let grains = GrainSettings {
        position: Normalized::new(0.3).unwrap(),
        pitch: Cents::new(700.0),
        position_jitter: Normalized::new(0.05).unwrap(),
        timing_jitter: Normalized::new(0.25).unwrap(),
        ..GrainSettings::new(Hz::new(20.0), Seconds::new(0.08))
    };
    assert_eq!(round_trip(&grains), grains);
}

#[test]
fn the_controls_refuse_a_field_outside_its_range() {
    let vosim = |pulses: &str, decay: &str| {
        serde_json::from_str::<VosimControls>(&format!(
            r#"{{"formant":800.0,"pulses":{pulses},"decay":{decay}}}"#
        ))
    };
    assert!(vosim("5", "0.9").is_ok());
    assert!(vosim("0", "0.9").is_err());
    assert!(vosim("65", "0.9").is_err());
    assert!(vosim("5", "1.5").is_err());
    assert!(vosim("5", "-0.1").is_err());
    assert!(serde_json::from_str::<VosimControls>(r#"{"formant":800.0}"#).is_err());
    let grains = |position: &str| {
        serde_json::from_str::<GrainSettings>(&format!(
            r#"{{"density":20.0,"length":0.08,"position":{position},"pitch":0.0,"position_jitter":0.0,"timing_jitter":0.0}}"#
        ))
    };
    assert!(grains("0.5").is_ok());
    assert!(grains("1.5").is_err());
}

#[test]
fn an_envelope_round_trips_with_its_curves_and_pace() {
    for pace in [EnvelopePace::FullScale, EnvelopePace::Stage] {
        assert_eq!(round_trip(&pace), pace);
    }
    let curves = [
        EnvelopeCurve::LINEAR,
        EnvelopeCurve::shaped(Law::Smootherstep),
        EnvelopeCurve::shaped(Law::PowerOut(Exponent::new(2.0).unwrap())),
        EnvelopeCurve::shaped(Law::Exp(Curvature::new(-4.0).unwrap())),
        EnvelopeCurve::db_linear(Db::new(60.0)).unwrap(),
    ];
    for curve in curves {
        assert_eq!(round_trip(&curve), curve);
    }
    let stages = EnvelopeStages::new(
        Seconds::new(0.01),
        Seconds::new(0.3),
        Normalized::new(0.6).unwrap(),
        Seconds::new(0.5),
    )
    .with_delay(Seconds::new(0.02))
    .with_hold(Seconds::new(0.05))
    .with_attack_curve(Law::PowerIn(Exponent::new(3.0).unwrap()))
    .with_decay_curve(curves[3])
    .with_release_curve(curves[4])
    .with_decay_pace(EnvelopePace::Stage)
    .with_release_pace(EnvelopePace::Stage);
    assert_eq!(round_trip(&stages), stages);
}

#[test]
fn an_envelope_curve_refuses_a_depth_that_is_no_fall() {
    let read = |json: &str| serde_json::from_str::<EnvelopeCurve>(json);
    assert!(read(r#"{"Db":60.0}"#).is_ok());
    assert!(read(r#"{"Db":0.0}"#).is_err());
    assert!(read(r#"{"Db":-12.0}"#).is_err());
    assert!(read(r#"{"Amplitude":"Linear"}"#).is_ok());
    assert!(read(r#"{"Amplitude":"Exponential"}"#).is_err());
    assert!(read(r#"{"Other":1.0}"#).is_err());
    // A law inside is read through its own types: an exponent of zero.
    assert!(read(r#"{"Amplitude":{"PowerIn":0.0}}"#).is_err());
    let stages = r#"{"delay":0.0,"attack":0.01,"hold":0.0,"decay":0.3,"sustain":SUSTAIN,"release":0.5,"attack_curve":"Linear","decay_curve":{"Amplitude":"Linear"},"release_curve":{"Db":DEPTH},"start":0.0,"decay_pace":"FullScale","release_pace":"Stage"}"#;
    let with = |sustain: &str, depth: &str| {
        serde_json::from_str::<EnvelopeStages>(
            &stages.replace("SUSTAIN", sustain).replace("DEPTH", depth),
        )
    };
    assert!(with("0.5", "48.0").is_ok());
    assert!(with("1.5", "48.0").is_err());
    assert!(with("0.5", "0.0").is_err());
}

#[test]
fn a_clicks_controls_round_trip() {
    let mut controls = ClickControls::DEFAULT;
    controls.accent.frequency = Hz::new(2_500.0);
    controls.normal.level = Gain::new(0.25);
    controls.attack = Seconds::new(0.002);
    controls.release = Seconds::new(0.004);
    controls.length = Seconds::new(0.05);
    assert_eq!(round_trip(&controls), controls);
    for kind in [ClickKind::Accent, ClickKind::Normal] {
        assert_eq!(round_trip(&kind), kind);
    }
}

#[test]
fn the_formants_round_trip() {
    let formant = Formant::new(Hz::new(600.0), Hz::new(60.0), Db::new(-7.0));
    assert_eq!(round_trip(&formant), formant);
    for voice in [
        Voice::Bass,
        Voice::Tenor,
        Voice::Countertenor,
        Voice::Alto,
        Voice::Soprano,
    ] {
        assert_eq!(round_trip(&voice), voice);
        for vowel in [Vowel::A, Vowel::E, Vowel::I, Vowel::O, Vowel::U] {
            assert_eq!(round_trip(&vowel), vowel);
            let formants = Formants::csound(voice, vowel);
            assert_eq!(round_trip(&formants), formants);
        }
    }
    assert!(serde_json::from_str::<Voice>(r#""Baritone""#).is_err());
    // Five formants, no more and no fewer.
    let five = serde_json::to_value(Formants::csound(Voice::Alto, Vowel::A)).unwrap();
    assert_eq!(five.as_array().map(Vec::len), Some(5));
    let mut four = five.clone();
    four.as_array_mut().unwrap().pop();
    assert!(serde_json::from_value::<Formants>(four).is_err());
    let mut six = five;
    let extra = six[0].clone();
    six.as_array_mut().unwrap().push(extra);
    assert!(serde_json::from_value::<Formants>(six).is_err());
}

/// A point envelope's points and repeat save under their field names; the app keeps the list.
#[test]
fn the_points_of_a_point_envelope_save_under_their_names() {
    let point = crate::EnvelopePoint {
        time: Seconds::new(0.5),
        level: tutti_units::Bipolar::new(-0.25).unwrap(),
        shape: Law::Linear,
    };
    let json = r#"{"time":0.5,"level":-0.25,"shape":"Linear"}"#;
    assert_eq!(serde_json::to_string(&point).unwrap(), json);
    assert_eq!(round_trip(&point), point);
    let repeat = crate::PointRepeat {
        from: 1,
        times: core::num::NonZeroU32::new(3),
    };
    assert_eq!(
        serde_json::to_string(&repeat).unwrap(),
        r#"{"from":1,"times":3}"#
    );
    assert_eq!(round_trip(&repeat), repeat);
    for json in [
        r#"{"time":0.5,"level":1.5,"shape":"Linear"}"#,
        r#"{"time":0.5,"level":0.0}"#,
    ] {
        assert!(
            serde_json::from_str::<crate::EnvelopePoint>(json).is_err(),
            "{json}"
        );
    }
    assert!(serde_json::from_str::<crate::PointRepeat>(r#"{"from":1,"times":0}"#).is_err());
}
