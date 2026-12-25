//! The `serde` feature: each saved type comes back equal, and each invalid value is refused.

use num_complex::Complex64;
use serde::Deserialize;
use tutti_dsp_section::{SecondOrder, SvfParts};
use tutti_units::{Db, Hz, Q, SampleRate};

use crate::analog_filter::AnalogFilterForm;
use crate::sos::{SectionForm, SosForm};
use crate::{
    AnalogFilter, BellGain, Bessel, BesselOrder, Butterworth, ChebyshevI, ChebyshevII,
    CrossoverDesign, CutAlignment, CutDesign, Elliptic, EllipticTolerances, FilterType,
    GraphicBands, HalfBandOrder, IirOversampling, IirOversamplingFactor, IirPassband,
    InfiniteZeros, LinkwitzRiley, LinkwitzRileyOrder, MAX_SECTIONS, MatchAt, MatchedBell,
    NormalizedBy, Order, PassbandRipple, PolyphaseHalfBand, Sos, StopbandAttenuation, Tilt,
    TransitionWidth,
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

const RATE: SampleRate = SampleRate::HZ_48000;

fn order(n: u8) -> Order {
    Order::new(n).unwrap()
}

fn ripple(db: f64) -> PassbandRipple {
    PassbandRipple::new(Db::new(db)).unwrap()
}

fn attenuation(db: f64) -> StopbandAttenuation {
    StopbandAttenuation::new(Db::new(db)).unwrap()
}

#[test]
fn the_range_checked_values_round_trip_and_refuse_a_value_outside_their_range() {
    for n in [1, 8, 16] {
        assert_eq!(round_trip(&order(n)), order(n));
    }
    for json in ["0", "17", "-1", "\"4\""] {
        assert!(refused::<Order>(json), "{json}");
    }
    for n in [2, 16, 32] {
        let order = LinkwitzRileyOrder::new(n).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    for json in ["0", "3", "34", "-2"] {
        assert!(refused::<LinkwitzRileyOrder>(json), "{json}");
    }
    for n in [1, 12] {
        let order = BesselOrder::new(n).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    for json in ["0", "13"] {
        assert!(refused::<BesselOrder>(json), "{json}");
    }
    for n in [1, 7, 15] {
        let order = HalfBandOrder::new(n).unwrap();
        assert_eq!(round_trip(&order), order);
    }
    for json in ["0", "4", "17"] {
        assert!(refused::<HalfBandOrder>(json), "{json}");
    }
    let width = TransitionWidth::new(0.1).unwrap();
    assert_eq!(round_trip(&width), width);
    for json in ["0.0", "0.5", "-0.1"] {
        assert!(refused::<TransitionWidth>(json), "{json}");
    }
    assert_eq!(round_trip(&ripple(1.0)), ripple(1.0));
    for json in ["0.0", "20.5", "-1.0"] {
        assert!(refused::<PassbandRipple>(json), "{json}");
    }
    assert_eq!(round_trip(&attenuation(60.0)), attenuation(60.0));
    for json in ["0.0", "150.5"] {
        assert!(refused::<StopbandAttenuation>(json), "{json}");
    }
    let gain = BellGain::new(-120.0).unwrap();
    assert_eq!(round_trip(&gain), gain);
    for json in ["120.5", "-121.0"] {
        assert!(refused::<BellGain>(json), "{json}");
    }
    let passband = IirPassband::new(0.5).unwrap();
    assert_eq!(round_trip(&passband), passband);
    for json in ["0.0", "1.0", "1.5"] {
        assert!(refused::<IirPassband>(json), "{json}");
    }
}

#[test]
fn the_vocabularies_round_trip_and_refuse_an_unknown_name() {
    for filter_type in [FilterType::LowPass, FilterType::HighPass] {
        assert_eq!(round_trip(&filter_type), filter_type);
    }
    assert!(refused::<FilterType>(r#""BandPass""#));
    for bands in [GraphicBands::Octave, GraphicBands::ThirdOctave] {
        assert_eq!(round_trip(&bands), bands);
    }
    assert!(refused::<GraphicBands>(r#""HalfOctave""#));
    for normalized in [NormalizedBy::Delay, NormalizedBy::Magnitude3Db] {
        assert_eq!(round_trip(&normalized), normalized);
    }
    for zeros in [InfiniteZeros::Nyquist, InfiniteZeros::Origin] {
        assert_eq!(round_trip(&zeros), zeros);
    }
    for at in [MatchAt::Dc, MatchAt::Frequency(Hz::new(1_000.0))] {
        assert_eq!(round_trip(&at), at);
    }
    for factor in [
        IirOversamplingFactor::X2,
        IirOversamplingFactor::X4,
        IirOversamplingFactor::X8,
    ] {
        assert_eq!(round_trip(&factor), factor);
    }
    assert!(refused::<IirOversamplingFactor>(r#""X16""#));
}

#[test]
fn the_designs_made_of_ranged_values_round_trip() {
    for filter_type in [FilterType::LowPass, FilterType::HighPass] {
        let butterworth = Butterworth::new(filter_type, order(5));
        assert_eq!(round_trip(&butterworth), butterworth);
        let linkwitz = LinkwitzRiley::new(filter_type, LinkwitzRileyOrder::new(4).unwrap());
        assert_eq!(round_trip(&linkwitz), linkwitz);
        let chebyshev = ChebyshevI::new(filter_type, order(6), ripple(0.5));
        assert_eq!(round_trip(&chebyshev), chebyshev);
        let inverse = ChebyshevII::new(filter_type, order(6), attenuation(72.0));
        assert_eq!(round_trip(&inverse), inverse);
        let bessel = Bessel::new(
            filter_type,
            BesselOrder::new(7).unwrap(),
            NormalizedBy::Delay,
        );
        assert_eq!(round_trip(&bessel), bessel);
    }
    let bell = MatchedBell::new(Q::new(2.5).unwrap(), BellGain::new(-9.0).unwrap());
    assert_eq!(round_trip(&bell), bell);
    let tilt = Tilt::new(Db::new(-4.5));
    assert_eq!(round_trip(&tilt), tilt);
    let oversampling = IirOversampling::new(IirOversamplingFactor::X4)
        .with_attenuation(attenuation(90.0))
        .with_passband(IirPassband::new(0.8).unwrap());
    assert_eq!(round_trip(&oversampling), oversampling);
    assert_eq!(
        round_trip(&IirOversampling::new(IirOversamplingFactor::X2)),
        IirOversampling::new(IirOversamplingFactor::X2)
    );
    // The plan an oversampling makes is not saved: the saved design makes the same plan.
    let plan = oversampling.plan(RATE).unwrap();
    let again = round_trip(&oversampling).plan(RATE).unwrap();
    assert_eq!(plan.latency(), again.latency());
    assert_eq!(plan.stage(1), again.stage(1));
    // A field outside its range is the range type's refusal.
    assert!(refused::<Butterworth>(
        r#"{"filter_type":"LowPass","order":17}"#
    ));
    assert!(refused::<ChebyshevI>(
        r#"{"filter_type":"LowPass","order":4,"ripple":0.0}"#
    ));
}

#[test]
fn the_elliptic_design_is_remade_on_read_and_refuses_what_its_constructor_refuses() {
    let tolerances = EllipticTolerances::new(ripple(1.0), attenuation(60.0)).unwrap();
    assert_eq!(round_trip(&tolerances), tolerances);
    // An attenuation that is not above the ripple.
    assert!(refused::<EllipticTolerances>(
        r#"{"ripple":3.0,"attenuation":2.0}"#
    ));
    assert!(refused::<EllipticTolerances>(
        r#"{"ripple":3.0,"attenuation":3.0}"#
    ));
    for (n, filter_type) in [(3, FilterType::LowPass), (7, FilterType::HighPass)] {
        let filter = Elliptic::new(filter_type, order(n), tolerances).unwrap();
        assert_eq!(round_trip(&filter), filter);
        let design = |f: &Elliptic| f.design(Hz::new(2_000.0), RATE).unwrap();
        assert_eq!(design(&round_trip(&filter)), design(&filter));
    }
    // A pair of tolerances the order cannot place: the saved form of the arguments is refused
    // where `new` refuses them.
    let close = EllipticTolerances::new(ripple(20.0), attenuation(20.5)).unwrap();
    assert!(Elliptic::new(FilterType::LowPass, order(16), close).is_err());
    assert!(refused::<Elliptic>(
        r#"{"filter_type":"LowPass","order":16,"tolerances":{"ripple":20.0,"attenuation":20.5}}"#
    ));
}

#[test]
fn a_cut_design_round_trips_in_every_alignment_and_refuses_an_alignment_it_cannot_place() {
    let tolerances = EllipticTolerances::new(ripple(1.0), attenuation(60.0)).unwrap();
    for alignment in [
        CutAlignment::Butterworth(order(4)),
        CutAlignment::LinkwitzRiley(LinkwitzRileyOrder::new(8).unwrap()),
        CutAlignment::ChebyshevI {
            order: order(5),
            ripple: ripple(0.1),
        },
        CutAlignment::ChebyshevII {
            order: order(5),
            attenuation: attenuation(80.0),
        },
        CutAlignment::Elliptic {
            order: order(4),
            tolerances,
        },
    ] {
        for filter_type in [FilterType::LowPass, FilterType::HighPass] {
            let design = CutDesign::new(filter_type, alignment).unwrap();
            assert_eq!(round_trip(&design), design);
        }
    }
    assert!(refused::<CutDesign>(
        r#"{"filter_type":"LowPass","alignment":{"Elliptic":{"order":16,"tolerances":{"ripple":20.0,"attenuation":20.5}}}}"#
    ));
    assert!(refused::<CutDesign>(
        r#"{"filter_type":"LowPass","alignment":{"Butterworth":0}}"#
    ));
}

#[test]
fn a_crossover_design_is_remade_from_its_frequencies() {
    let frequencies = [Hz::new(120.0), Hz::new(1_800.0), Hz::new(9_000.0)];
    let design = CrossoverDesign::new(&frequencies, RATE).unwrap();
    let read = round_trip(&design);
    assert_eq!(read.bands(), 4);
    assert_eq!(read.sample_rate(), RATE);
    for (index, &frequency) in frequencies.iter().enumerate() {
        let got = read.frequency(index).unwrap().get();
        assert!(
            (got - frequency.get()).abs() <= 1e-9 * frequency.get(),
            "{got}"
        );
    }
    // A second round trip changes nothing.
    assert_eq!(round_trip(&read), read);
    for band in 0..4 {
        let (a, b) = (design.band(band).unwrap(), read.band(band).unwrap());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.sections().zip(b.sections()) {
            for (x, y) in [
                (x.b0, y.b0),
                (x.b1, y.b1),
                (x.b2, y.b2),
                (x.a1, y.a1),
                (x.a2, y.a2),
            ] {
                assert!((x - y).abs() <= 1e-12 * (1.0 + x.abs()), "{x} {y}");
            }
        }
    }
    let two = CrossoverDesign::new(&[Hz::new(500.0)], SampleRate::HZ_44100).unwrap();
    assert_eq!(round_trip(&two).bands(), 2);

    let json = |frequencies: &str| format!(r#"{{"rate":48000.0,"frequencies":[{frequencies}]}}"#);
    // No split, a split past Nyquist, splits out of order or equal, and too many splits.
    assert!(refused::<CrossoverDesign>(&json("")));
    assert!(refused::<CrossoverDesign>(&json("30000.0")));
    assert!(refused::<CrossoverDesign>(&json("0.0")));
    assert!(refused::<CrossoverDesign>(&json("2000.0,1000.0")));
    assert!(refused::<CrossoverDesign>(&json("1000.0,1000.0")));
    assert!(refused::<CrossoverDesign>(&json(
        "100.0,200.0,300.0,400.0,500.0,600.0"
    )));
    assert!(!refused::<CrossoverDesign>(&json(
        "100.0,200.0,300.0,400.0,500.0"
    )));
}

#[test]
fn a_half_band_filter_is_remade_from_its_order_and_width() {
    for (n, width) in [(3, 0.1), (7, 0.05), (15, 0.02)] {
        let filter = PolyphaseHalfBand::new(
            HalfBandOrder::new(n).unwrap(),
            TransitionWidth::new(width).unwrap(),
        )
        .unwrap();
        let read = round_trip(&filter);
        assert_eq!(read, filter);
        assert_eq!(read.coefficients(), filter.coefficients());
    }
    // A width too narrow for the design.
    let narrow = TransitionWidth::new(1e-12).unwrap();
    assert!(PolyphaseHalfBand::new(HalfBandOrder::new(3).unwrap(), narrow).is_err());
    assert!(refused::<PolyphaseHalfBand>(r#"{"order":3,"width":1e-12}"#));
    assert!(refused::<PolyphaseHalfBand>(r#"{"order":4,"width":0.1}"#));
}

#[test]
fn an_analog_filter_round_trips_and_refuses_what_its_constructor_refuses() {
    for n in 1..=12 {
        for normalized in [NormalizedBy::Delay, NormalizedBy::Magnitude3Db] {
            let analog = Bessel::new(
                FilterType::LowPass,
                BesselOrder::new(n).unwrap(),
                normalized,
            )
            .analog();
            assert_eq!(round_trip(&analog), analog, "order {n}");
        }
    }
    let poles = [
        Complex64::new(-1.0, 0.0),
        Complex64::new(-0.5, 2.0),
        Complex64::new(-0.5, -2.0),
    ];
    let zeros = [Complex64::new(0.0, 3.0), Complex64::new(0.0, -3.0)];
    let filter = AnalogFilter::new(&poles, &zeros, 2.5).unwrap();
    assert_eq!(round_trip(&filter), filter);

    let read = |poles: &str, zeros: &str, gain: &str| {
        serde_json::from_str::<AnalogFilter>(&format!(
            r#"{{"poles":[{poles}],"zeros":[{zeros}],"gain":{gain}}}"#
        ))
    };
    assert!(read("[-1.0,0.0]", "", "1.0").is_ok());
    // A pole with no conjugate, a pole in the right half plane, more zeros than poles.
    assert!(read("[-0.5,2.0]", "", "1.0").is_err());
    assert!(read("[0.5,0.0]", "", "1.0").is_err());
    assert!(read("[-1.0,0.0]", "[0.0,1.0],[0.0,-1.0]", "1.0").is_err());
    // More than `MAX_POLES` poles.
    let many = vec!["[-1.0,0.0]"; 17].join(",");
    assert!(read(&many, "", "1.0").is_err());
    // A value that JSON cannot carry, as the form a format that does carry it would give.
    let form = |poles: Vec<[f64; 2]>, gain: f64| AnalogFilterForm {
        poles,
        zeros: Vec::new(),
        gain,
    };
    assert!(AnalogFilter::try_from(form(vec![[-1.0, 0.0]], 1.0)).is_ok());
    assert!(AnalogFilter::try_from(form(vec![[-1.0, 0.0]], f64::NAN)).is_err());
    assert!(AnalogFilter::try_from(form(vec![[-1.0, 0.0]], f64::INFINITY)).is_err());
    assert!(AnalogFilter::try_from(form(vec![[f64::NAN, 0.0]], 1.0)).is_err());
    assert!(AnalogFilter::try_from(form(vec![[-1.0, f64::INFINITY]], 1.0)).is_err());
}

#[test]
fn a_cascade_round_trips_for_every_design() {
    let low = Hz::new(1.0);
    let high = Hz::new(19_000.0);
    let tolerances = EllipticTolerances::new(ripple(0.5), attenuation(70.0)).unwrap();
    for rate in [SampleRate::HZ_22050, RATE, SampleRate::HZ_192000] {
        for cutoff in [low, Hz::new(1_000.0), high.min(Hz::new(rate.get() * 0.45))] {
            for filter_type in [FilterType::LowPass, FilterType::HighPass] {
                let cascades = [
                    Butterworth::new(filter_type, order(1))
                        .design(cutoff, rate)
                        .unwrap(),
                    Butterworth::new(filter_type, order(7))
                        .design(cutoff, rate)
                        .unwrap(),
                    Butterworth::new(filter_type, order(16))
                        .design(cutoff, rate)
                        .unwrap(),
                    LinkwitzRiley::new(filter_type, LinkwitzRileyOrder::new(32).unwrap())
                        .design(cutoff, rate)
                        .unwrap(),
                    ChebyshevI::new(filter_type, order(8), ripple(1.0))
                        .design(cutoff, rate)
                        .unwrap(),
                    ChebyshevII::new(filter_type, order(8), attenuation(60.0))
                        .design(cutoff, rate)
                        .unwrap(),
                    Elliptic::new(filter_type, order(9), tolerances)
                        .unwrap()
                        .design(cutoff, rate)
                        .unwrap(),
                    Bessel::new(
                        filter_type,
                        BesselOrder::new(10).unwrap(),
                        NormalizedBy::Delay,
                    )
                    .design(cutoff, rate)
                    .unwrap(),
                ];
                for sos in cascades {
                    assert_eq!(round_trip(&sos), sos, "{rate:?} {cutoff:?} {filter_type:?}");
                }
            }
            // The matched bell refuses a centre this low at this rate, which is its own limit.
            if let Ok(bell) = MatchedBell::new(Q::new(8.0).unwrap(), BellGain::new(18.0).unwrap())
                .design(cutoff, rate)
            {
                assert_eq!(round_trip(&bell), bell);
            }
            let tilt = Tilt::new(Db::new(6.0)).design(cutoff, rate).unwrap();
            assert_eq!(round_trip(&tilt), tilt);
        }
    }
    let gains = [Db::new(3.0); 31];
    let graphic = GraphicBands::ThirdOctave.design(&gains, RATE).unwrap();
    assert_eq!(graphic.len(), 31);
    assert_eq!(round_trip(&graphic), graphic);
    let crossover = CrossoverDesign::new(&[Hz::new(200.0), Hz::new(3_000.0)], RATE).unwrap();
    for band in 0..3 {
        let sos = crossover.band(band).unwrap();
        assert_eq!(round_trip(&sos), sos);
    }
    let empty = Sos::new(RATE);
    assert_eq!(round_trip(&empty), empty);
}

fn section_of(sos: &Sos, index: usize) -> SectionForm {
    let form = SosForm::from(*sos);
    form.sections.into_iter().nth(index).unwrap()
}

#[test]
fn a_cascade_is_refused_when_a_section_is_not_valid_or_its_two_forms_disagree() {
    let sos = Butterworth::new(FilterType::LowPass, order(4))
        .design(Hz::new(2_000.0), RATE)
        .unwrap();
    let ok = SosForm::from(sos);
    assert!(Sos::try_from(ok).is_ok());
    let form = |sections: Vec<SectionForm>| SosForm {
        rate: RATE,
        sections,
    };

    // More sections than a cascade holds.
    let one = section_of(&sos, 0);
    let copies = |n: usize| {
        (0..n)
            .map(|_| SectionForm {
                direct: one.direct,
                state_variable: one.state_variable,
            })
            .collect::<Vec<_>>()
    };
    assert!(Sos::try_from(form(copies(MAX_SECTIONS))).is_ok());
    assert!(Sos::try_from(form(copies(MAX_SECTIONS + 1))).is_err());

    // A coefficient that is not finite, in either form.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut section = section_of(&sos, 0);
        section.direct.b1 = bad;
        assert!(Sos::try_from(form(vec![section])).is_err(), "direct {bad}");
        let mut section = section_of(&sos, 0);
        section.state_variable.m1 = bad;
        assert!(Sos::try_from(form(vec![section])).is_err(), "mix {bad}");
        let mut section = section_of(&sos, 0);
        section.state_variable.g = bad;
        assert!(Sos::try_from(form(vec![section])).is_err(), "g {bad}");
    }
    // State-variable parameters its constructor refuses.
    for (g, k) in [(0.0, 1.0), (-0.1, 1.0), (0.1, 0.0), (0.1, -1.0)] {
        let mut section = section_of(&sos, 0);
        section.state_variable = SvfParts {
            g,
            k,
            ..section.state_variable
        };
        assert!(Sos::try_from(form(vec![section])).is_err(), "{g} {k}");
    }
    // Two valid forms of two different filters.
    let other = Butterworth::new(FilterType::HighPass, order(4))
        .design(Hz::new(500.0), RATE)
        .unwrap();
    let mixed = SectionForm {
        direct: section_of(&sos, 0).direct,
        state_variable: section_of(&other, 0).state_variable,
    };
    assert!(Sos::try_from(form(vec![mixed])).is_err());
    // A direct form that moved by a part in a thousand from its state-variable form.
    let mut moved = section_of(&sos, 1);
    moved.direct = SecondOrder {
        b0: moved.direct.b0 * 1.001,
        ..moved.direct
    };
    assert!(Sos::try_from(form(vec![moved])).is_err());
    // And one that moved by a part in 1e9, which rounding in a text format can do.
    let mut nudged = section_of(&sos, 1);
    nudged.direct.b0 *= 1.0 + 1e-9;
    assert!(Sos::try_from(form(vec![nudged])).is_ok());

    // Through JSON: a saved cascade with a section dropped is a shorter cascade, and a changed
    // number is a refused one.
    let json = serde_json::to_value(sos).unwrap();
    let mut changed = json.clone();
    changed["sections"][0]["state_variable"]["g"] = serde_json::json!(-1.0);
    assert!(serde_json::from_value::<Sos>(changed).is_err());
    let mut shorter = json;
    shorter["sections"].as_array_mut().unwrap().pop();
    assert_eq!(serde_json::from_value::<Sos>(shorter).unwrap().len(), 1);
}
