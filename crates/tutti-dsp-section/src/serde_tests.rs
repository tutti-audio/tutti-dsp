//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use serde::Deserialize;
use serde::de::value::{Error as ValueError, MapDeserializer};
use tutti_units::{Hz, Q, SampleRate};

use crate::{
    FirstOrder, IntegratorGain, OnePole, OrthogonalAllPass, Parallel, Pole, SecondOrder, Series,
    Svf, SvfCoefficients, SvfControls, SvfParts, SvfShape,
};

fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + for<'de> Deserialize<'de>,
{
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

/// Reads a struct of `f64` fields, so a test can hand the deserializer a NaN or an infinity, which
/// JSON cannot carry.
fn read_floats<T: for<'de> Deserialize<'de>>(
    fields: &[(&'static str, f64)],
) -> Result<T, ValueError> {
    T::deserialize(MapDeserializer::<_, ValueError>::new(
        fields.iter().copied(),
    ))
}

const RATE: SampleRate = SampleRate::HZ_48000;

#[test]
fn the_coefficient_sets_round_trip() {
    let first = FirstOrder::<f64>::lowpass(Hz::new(1_000.0), RATE).unwrap();
    assert_eq!(round_trip(&first), first);
    let first32 = FirstOrder::<f32>::highpass(Hz::new(120.0), RATE).unwrap();
    assert_eq!(round_trip(&first32), first32);
    let second = SecondOrder::<f64>::lowpass(Hz::new(2_000.0), Q::BUTTERWORTH, RATE).unwrap();
    assert_eq!(round_trip(&second), second);
    let second32 = SecondOrder::<f32>::resonator(Hz::new(220.0), 0.999, RATE).unwrap();
    assert_eq!(round_trip(&second32), second32);
    let svf = Svf::<f64>::lowpass(Hz::new(80.0), Q::BUTTERWORTH, RATE).unwrap();
    let coefficients = SvfCoefficients::from(svf);
    assert_eq!(round_trip(&coefficients), coefficients);
    let parts = SvfParts {
        g: 0.5,
        k: 1.5,
        m0: 0.0,
        m1: -1.0,
        m2: 2.0,
    };
    assert_eq!(round_trip(&parts), parts);
}

#[test]
fn the_state_variable_controls_round_trip() {
    for shape in [
        SvfShape::Notch,
        SvfShape::Peaking {
            gain: tutti_units::Db::new(-6.0),
        },
    ] {
        let controls = SvfControls {
            shape,
            cutoff: Hz::new(440.0),
            q: Q::BUTTERWORTH,
        };
        assert_eq!(round_trip(&controls), controls);
    }
}

#[test]
fn a_pole_and_an_integrator_gain_round_trip_and_refuse_a_value_outside_their_range() {
    for x in [0.0, 0.5, 0.999] {
        let pole = Pole::new(x).unwrap();
        assert_eq!(round_trip(&pole), pole);
    }
    for json in ["1.0", "-0.1", "2.0", "\"0.5\""] {
        assert!(serde_json::from_str::<Pole>(json).is_err(), "{json}");
    }
    let gain = IntegratorGain::from_cutoff(Hz::new(1_000.0), RATE).unwrap();
    assert_eq!(round_trip(&gain), gain);
    for json in ["0.0", "-1.0", "\"1.0\""] {
        assert!(
            serde_json::from_str::<IntegratorGain>(json).is_err(),
            "{json}"
        );
    }
}

#[test]
fn a_one_pole_round_trips_in_both_variants() {
    // A short time constant is stored as the coefficient, a long one as the decay.
    let by_coefficient = OnePole::<f64>::from_coefficient(0.25);
    assert!(matches!(by_coefficient, OnePole::Coefficient(_)));
    assert_eq!(round_trip(&by_coefficient), by_coefficient);
    let by_decay = OnePole::<f32>::from_coefficient(0.999);
    assert!(matches!(by_decay, OnePole::Decay(_)));
    assert_eq!(round_trip(&by_decay), by_decay);
    for pole in [OnePole::<f64>::HOLD, OnePole::INSTANT] {
        assert_eq!(round_trip(&pole), pole);
    }
    // The ends of the stored range are poles a constructor returns.
    for json in [r#"{"Coefficient":0.5}"#, r#"{"Decay":0.5}"#] {
        assert!(serde_json::from_str::<OnePole<f64>>(json).is_ok(), "{json}");
    }
}

#[test]
fn a_one_pole_refuses_a_value_outside_its_range() {
    for json in [
        r#"{"Coefficient":0.6}"#,
        r#"{"Coefficient":-0.1}"#,
        r#"{"Decay":0.6}"#,
        r#"{"Decay":-0.1}"#,
        r#"{"Decay":1.0}"#,
        r#"{"Coefficient":null}"#,
        r#"{"Other":0.1}"#,
    ] {
        assert!(
            serde_json::from_str::<OnePole<f64>>(json).is_err(),
            "{json}"
        );
    }
}

#[test]
fn an_orthogonal_all_pass_round_trips() {
    let stage = OrthogonalAllPass::<f64>::new(Hz::new(1_000.0), RATE).unwrap();
    assert_eq!(round_trip(&stage), stage);
    // The `f32` pair is on the circle to within its precision.
    let stage32 = OrthogonalAllPass::<f32>::new(Hz::new(15.0), RATE).unwrap();
    assert_eq!(round_trip(&stage32), stage32);
    assert_eq!(
        round_trip(&OrthogonalAllPass::<f64>::IDENTITY),
        OrthogonalAllPass::<f64>::IDENTITY
    );
}

#[test]
fn an_orthogonal_all_pass_refuses_a_pair_off_the_unit_circle() {
    let read = |c: f64, r: f64| read_floats::<OrthogonalAllPass<f64>>(&[("c", c), ("r", r)]);
    assert!(read(0.6, 0.8).is_ok());
    assert!(read(-0.6, 0.8).is_ok());
    // Off the circle, in either coordinate.
    assert!(read(0.6, 0.9).is_err());
    assert!(read(0.5, 0.8).is_err());
    assert!(read(0.0, 0.0).is_err());
    // On the circle but with a negative `r` or `|c| > 1`.
    assert!(read(0.6, -0.8).is_err());
    assert!(read(1.2, 0.0).is_err());
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(read(x, 0.8).is_err());
        assert!(read(0.6, x).is_err());
    }
}

#[test]
fn a_state_variable_filter_round_trips_through_its_parts() {
    let svf = Svf::<f64>::peaking(
        Hz::new(1_000.0),
        Q::BUTTERWORTH,
        tutti_units::Db::new(6.0),
        RATE,
    )
    .unwrap();
    assert_eq!(round_trip(&svf), svf);
    let svf32 = Svf::<f32>::lowpass(Hz::new(80.0), Q::BUTTERWORTH, RATE).unwrap();
    assert_eq!(round_trip(&svf32), svf32);
}

#[test]
fn a_state_variable_filter_refuses_the_parts_from_parts_refuses() {
    let read = |g: f64, k: f64, m: f64| {
        read_floats::<Svf<f64>>(&[("g", g), ("k", k), ("m0", m), ("m1", m), ("m2", m)])
    };
    assert!(read(0.5, 1.0, 0.0).is_ok());
    assert!(read(0.0, 1.0, 0.0).is_err());
    assert!(read(-0.5, 1.0, 0.0).is_err());
    assert!(read(0.5, 0.0, 0.0).is_err());
    assert!(read(0.5, -1.0, 0.0).is_err());
    for x in [f64::NAN, f64::INFINITY] {
        assert!(read(x, 1.0, 0.0).is_err());
        assert!(read(0.5, x, 0.0).is_err());
        assert!(read(0.5, 1.0, x).is_err());
    }
}

#[test]
fn a_series_and_a_parallel_round_trip_as_their_sections() {
    let mut series = Series::<FirstOrder<f64>>::with_capacity(4);
    series
        .push(FirstOrder::highpass(Hz::new(200.0), RATE).unwrap())
        .unwrap();
    series
        .push(FirstOrder::lowpass(Hz::new(2_000.0), RATE).unwrap())
        .unwrap();
    let back = round_trip(&series);
    assert_eq!(back, series);
    assert_eq!((back.len(), back.capacity()), (2, 2));
    assert_eq!(
        round_trip(&Series::<FirstOrder<f64>>::with_capacity(4)).len(),
        0
    );

    let mut parallel = Parallel::<SecondOrder<f32>, 3>::new();
    for hz in [220.0, 331.0, 440.0] {
        parallel
            .push(SecondOrder::resonator(Hz::new(hz), 0.998, RATE).unwrap())
            .unwrap();
    }
    assert_eq!(round_trip(&parallel), parallel);
    // A series of one kind of section saves as the sequence of that section's saved form.
    let json = serde_json::to_string(&series).unwrap();
    let sections: Vec<FirstOrder<f64>> = serde_json::from_str(&json).unwrap();
    assert_eq!(sections.as_slice(), series.as_slice());
}

#[test]
fn a_parallel_refuses_more_sections_than_it_holds_and_a_series_checks_each() {
    let section = r#"{"b0":1.0,"b1":0.0,"a1":0.0}"#;
    let json = |n: usize| format!("[{}]", vec![section; n].join(","));
    assert!(serde_json::from_str::<Parallel<FirstOrder<f64>, 2>>(&json(2)).is_ok());
    assert!(serde_json::from_str::<Parallel<FirstOrder<f64>, 2>>(&json(3)).is_err());
    let read = serde_json::from_str::<Series<FirstOrder<f64>>>(&json(3)).unwrap();
    assert_eq!((read.len(), read.capacity()), (3, 3));
    // A section inside is read through its own checks.
    let bad = r#"[{"c":0.6,"r":0.9}]"#;
    assert!(serde_json::from_str::<Series<OrthogonalAllPass<f64>>>(bad).is_err());
}

#[test]
fn a_series_built_from_saved_sections_runs_as_the_original() {
    let mut series = Series::<SecondOrder<f64>>::with_capacity(2);
    series
        .push(SecondOrder::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, RATE).unwrap())
        .unwrap();
    let back = round_trip(&series);
    let mut a = [Default::default(); 1];
    let mut b = [Default::default(); 1];
    for n in 0..64 {
        let x = f64::from(n % 7) - 3.0;
        assert_eq!(series.tick(&mut a, x), back.tick(&mut b, x));
    }
}
