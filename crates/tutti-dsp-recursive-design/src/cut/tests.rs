use super::*;
use crate::testing::db;
use tutti_dsp_lti::Lti;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

fn order(n: u8) -> Order {
    Order::new(n).unwrap()
}

fn tolerances() -> EllipticTolerances {
    EllipticTolerances::new(
        PassbandRipple::new(Db::new(1.0)).unwrap(),
        StopbandAttenuation::new(Db::new(60.0)).unwrap(),
    )
    .unwrap()
}

/// A cut design is the design of its family and response at the cutoff, section for section, and
/// the cutoff of each family sits where its alignment puts it: `-3.01 dB` for a Butterworth filter,
/// `-6.02 dB` for a Linkwitz-Riley one, `-ripple` for a Chebyshev I and an elliptic one and
/// `-attenuation` for a Chebyshev II.
#[test]
fn each_alignment_is_its_family_at_its_cutoff_gain() {
    let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
    let attenuation = StopbandAttenuation::new(Db::new(50.0)).unwrap();
    let cases: [(CutAlignment, f64); 5] = [
        (CutAlignment::Butterworth(order(4)), 10.0 * 0.5_f64.log10()),
        (
            CutAlignment::LinkwitzRiley(LinkwitzRileyOrder::new(4).unwrap()),
            20.0 * 0.5_f64.log10(),
        ),
        (
            CutAlignment::ChebyshevI {
                order: order(5),
                ripple,
            },
            -1.0,
        ),
        (
            CutAlignment::ChebyshevII {
                order: order(5),
                attenuation,
            },
            -50.0,
        ),
        (
            CutAlignment::Elliptic {
                order: order(5),
                tolerances: tolerances(),
            },
            -1.0,
        ),
    ];
    for response in [FilterType::LowPass, FilterType::HighPass] {
        for (alignment, want) in cases {
            let cut = CutDesign::new(response, alignment).unwrap();
            let sos = cut.design(Hz::new(1_000.0), RATE).unwrap();
            assert!(
                (db(&sos, 1_000.0) - want).abs() < 1e-8,
                "{response:?} {alignment:?}"
            );
            assert!(sos.is_stable());
        }
    }
    let by_hand = Butterworth::new(FilterType::HighPass, order(4))
        .design(Hz::new(80.0), RATE)
        .unwrap();
    let cut = CutDesign::new(FilterType::HighPass, CutAlignment::Butterworth(order(4))).unwrap();
    assert_eq!(cut.design(Hz::new(80.0), RATE).unwrap(), by_hand);
}

/// A cutoff the rate refuses is refused by the design, and an elliptic alignment whose transition
/// no `f64` design can place is not a cut design.
#[test]
fn a_cut_design_refuses_what_its_family_refuses() {
    let cut = CutDesign::new(FilterType::LowPass, CutAlignment::Butterworth(order(2))).unwrap();
    for cutoff in [0.0, 24_000.0, f64::NAN] {
        assert!(matches!(
            cut.design(Hz::new(cutoff), RATE),
            Err(DesignError::Cutoff { .. })
        ));
    }
    let narrow = EllipticTolerances::new(
        PassbandRipple::new(Db::new(20.0)).unwrap(),
        StopbandAttenuation::new(Db::new(20.5)).unwrap(),
    )
    .unwrap();
    let refused = CutDesign::new(
        FilterType::LowPass,
        CutAlignment::Elliptic {
            order: order(16),
            tolerances: narrow,
        },
    );
    assert!(
        matches!(refused, Err(DesignError::Selectivity { max, .. }) if max == Elliptic::MAX_SELECTIVITY),
        "{refused:?}"
    );
}

/// The getters return what the constructor took.
#[test]
fn the_getters_return_the_constructors_arguments() {
    for alignment in [
        CutAlignment::Butterworth(order(3)),
        CutAlignment::Elliptic {
            order: order(5),
            tolerances: tolerances(),
        },
    ] {
        let cut = CutDesign::new(FilterType::HighPass, alignment).unwrap();
        assert_eq!(
            (cut.filter_type(), cut.alignment()),
            (FilterType::HighPass, alignment)
        );
    }
}
