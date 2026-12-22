use super::*;
use crate::testing::gain_db;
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
                (gain_db(&sos, 1_000.0) - want).abs() < 1e-8,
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

/// Every alignment of every order and both types: the family, ripple and attenuation extremes each
/// family takes.
fn every_cut_design() -> Vec<CutDesign> {
    let ripple = |db: f64| PassbandRipple::new(Db::new(db)).unwrap();
    let attenuation = |db: f64| StopbandAttenuation::new(Db::new(db)).unwrap();
    let mut out = Vec::new();
    for filter_type in [FilterType::LowPass, FilterType::HighPass] {
        for n in 1..=16u8 {
            let o = order(n);
            let mut alignments = vec![CutAlignment::Butterworth(o)];
            if n % 2 == 0 {
                alignments.push(CutAlignment::LinkwitzRiley(
                    LinkwitzRileyOrder::new(2 * n).unwrap(),
                ));
            }
            for db in [0.01, 1.0, 20.0] {
                alignments.push(CutAlignment::ChebyshevI {
                    order: o,
                    ripple: ripple(db),
                });
            }
            for db in [1.0, 40.0, 150.0] {
                alignments.push(CutAlignment::ChebyshevII {
                    order: o,
                    attenuation: attenuation(db),
                });
            }
            for (r, a) in [(0.01, 150.0), (1.0, 60.0), (20.0, 150.0), (0.5, 1.0)] {
                if let Ok(tolerances) = EllipticTolerances::new(ripple(r), attenuation(a)) {
                    alignments.push(CutAlignment::Elliptic {
                        order: o,
                        tolerances,
                    });
                }
            }
            out.extend(
                alignments
                    .into_iter()
                    .filter_map(|a| CutDesign::new(filter_type, a).ok()),
            );
        }
    }
    out
}

const SWEEP_RATES: [f64; 6] = [4_000.0, 22_050.0, 48_000.0, 192_000.0, 384_000.0, 768_000.0];

/// Inside the cutoff range the clamped design is the fallible design, section for section, at every
/// alignment, order, type and rate: a sweep of the band's edges and eight points inside it, which is
/// also the proof that no stage of the band is dropped.
#[test]
fn a_clamped_cut_design_inside_the_band_is_the_fallible_design() {
    let designs = every_cut_design();
    assert_eq!(designs.len(), 352);
    for rate in SWEEP_RATES {
        let rate = SampleRate::new(rate).unwrap();
        let band = tutti_dsp_section::cutoff_range(rate);
        let (low, high) = (band.start().get(), band.end().get());
        let mut cutoffs = vec![*band.start(), *band.end()];
        cutoffs.extend((1..8).map(|i| Hz::new(low * (high / low).powf(f64::from(i) / 8.0))));
        for design in &designs {
            for &cutoff in &cutoffs {
                let exact = design.design(cutoff, rate).unwrap();
                assert!(!exact.is_empty());
                assert_eq!(design.design_clamped(cutoff, rate), exact);
            }
        }
    }
}

/// Outside the band the clamped design is the one at the nearest edge, which the fallible design
/// refuses where the cutoff is not inside `(0, Nyquist)`.
#[test]
fn a_clamped_cut_design_outside_the_band_is_the_design_at_the_nearest_edge() {
    for design in every_cut_design().iter().step_by(7) {
        for rate in [SampleRate::HZ_44100, SampleRate::HZ_192000] {
            let band = tutti_dsp_section::cutoff_range(rate);
            for (asked, edge) in [
                (Hz::new(0.0), *band.start()),
                (Hz::new(-100.0), *band.start()),
                (Hz::new(f64::NAN), *band.start()),
                (Hz::new(rate.get() / 2.0), *band.end()),
                (Hz::new(1e12), *band.end()),
                (Hz::new(f64::INFINITY), *band.end()),
            ] {
                assert_eq!(
                    design.design_clamped(asked, rate),
                    design.design(edge, rate).unwrap()
                );
                assert!(design.design(asked, rate).is_err());
            }
        }
    }
}
