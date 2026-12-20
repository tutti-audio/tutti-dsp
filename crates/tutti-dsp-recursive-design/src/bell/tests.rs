use super::*;
use crate::testing::{db as gain_db, direct_response, response};
use num_complex::Complex64;
use tutti_dsp_lti::Lti;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::Tail;

const RATE: SampleRate = SampleRate::HZ_48000;
const CENTRES: [f64; 7] = [60.0, 250.0, 1000.0, 5000.0, 12000.0, 19200.0, 22000.0];
const QS: [f64; 5] = [0.3, 0.707, 2.0, 8.0, 25.0];
const GAINS: [f64; 6] = [-24.0, -12.0, -3.0, 3.0, 12.0, 24.0];

fn q(value: f64) -> Q {
    Q::new(value).unwrap()
}

/// The analog bell `(s^2 + s A/Q + 1) / (s^2 + s / (A Q) + 1)` at `s = j f / fc`, in dB.
fn analog_bell_db(fc: f64, q: f64, db: f64, f: f64) -> f64 {
    let a = 10.0_f64.powf(db / 40.0);
    let x = f / fc;
    let off = 1.0 - x * x;
    let num = off * off + (a * x / q).powi(2);
    let den = off * off + (x / (a * q)).powi(2);
    10.0 * (num / den).log10()
}

fn gain(db: f64) -> BellGain {
    BellGain::new(db).unwrap()
}

fn bell(fc: f64, qv: f64, db: f64) -> Sos {
    MatchedBell::new(q(qv), gain(db))
        .design(Hz::new(fc), RATE)
        .unwrap()
}

/// The matched bell is the analog one at DC, at the centre and at Nyquist, in dB: to 1e-9 at DC and
/// Nyquist and to 1e-5 at the centre (where the rounding of the `f64` coefficients of a pole this
/// near `z = 1` at 60 Hz sets the floor), for centres up to 22 kHz, Q 0.3 to 25 and gains of 3 to
/// 24 dB either way.
#[test]
fn the_matched_bell_equals_the_analog_magnitude_at_dc_the_centre_and_nyquist() {
    for fc in CENTRES {
        for qv in QS {
            for db in GAINS {
                let b = bell(fc, qv, db);
                let at = |f: f64| gain_db(&b, f) - analog_bell_db(fc, qv, db, f);
                let tag = format!("fc {fc} q {qv} gain {db}");
                assert!(at(0.0).abs() < 1e-9, "{tag} DC: {}", at(0.0));
                assert!(at(fc).abs() < 1e-5, "{tag} centre: {}", at(fc));
                assert!(
                    at(RATE.get() / 2.0).abs() < 1e-9,
                    "{tag} Nyquist: {}",
                    at(RATE.get() / 2.0)
                );
            }
        }
    }
}

/// The most the dB magnitude of `b` is from the analog bell's, over 100 Hz steps up to 0.9 Nyquist.
fn worst_deviation(b: &Sos, fc: f64, qv: f64, db: f64) -> f64 {
    (1..)
        .map(|i| f64::from(i) * 100.0)
        .take_while(|f| *f <= 0.9 * RATE.get() / 2.0)
        .map(|f| (gain_db(b, f) - analog_bell_db(fc, qv, db, f)).abs())
        .fold(0.0, f64::max)
}

/// The stated bound in dB of each centre's grid, in Hz.
const BOUNDS: [(f64, f64); 5] = [
    (250.0, 0.05),
    (1000.0, 0.4),
    (5000.0, 1.0),
    (12000.0, 1.1),
    (19200.0, 2.8),
];

/// Between the three matched points the bell follows the analog one to within a bound that grows
/// with the centre (the analog bell reaches past Nyquist and a second-order section cannot follow
/// it): in dB up to 0.9 Nyquist, over Q 0.3 to 25 and gains of 3 to 24 dB. The bounds are stated
/// limits, measured with about 10% slack; the exact property is the match at the three points above.
#[test]
fn the_matched_bell_stays_within_a_stated_bound_of_the_analog_one_to_0_9_nyquist() {
    for (fc, bound) in BOUNDS {
        for qv in QS {
            for db in GAINS {
                let worst = worst_deviation(&bell(fc, qv, db), fc, qv, db);
                assert!(
                    worst <= bound,
                    "fc {fc} q {qv} gain {db}: {worst} dB > {bound}"
                );
            }
        }
    }
}

/// The Audio EQ Cookbook's bilinear bell (`SecondOrder::peaking`), cramped near Nyquist, leaves
/// every row's bound of the test above somewhere in its grid while the matched bell holds it: the
/// bound can fail, and the matched bell is not the cookbook's.
#[test]
fn the_bilinear_bell_leaves_every_bound_the_matched_bell_holds() {
    for (fc, bound) in BOUNDS {
        let cookbook = QS
            .iter()
            .flat_map(|q| GAINS.iter().map(move |db| (*q, *db)))
            .map(|(qv, db)| {
                let section =
                    SecondOrder::<f64>::peaking(Hz::new(fc), q(qv), Db::new(db), RATE).unwrap();
                (1..)
                    .map(|i| f64::from(i) * 100.0)
                    .take_while(|f| *f <= 0.9 * RATE.get() / 2.0)
                    .map(|f| {
                        let got =
                            20.0 * (section.response(Hz::new(f), RATE).norm_sqr().sqrt()).log10();
                        (got - analog_bell_db(fc, qv, db, f)).abs()
                    })
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        assert!(
            cookbook > bound,
            "fc {fc}: the cookbook bell's {cookbook} dB is within {bound}"
        );
    }
}

/// A bell of 0 dB is the identity: its numerator is its denominator to 1e-12 (the closed form reaches it
/// through a square root).
#[test]
fn a_bell_of_zero_gain_is_the_identity() {
    for fc in CENTRES {
        for qv in QS {
            let b = bell(fc, qv, 0.0).sections().next().unwrap();
            let diffs = [b.b0 - 1.0, b.b1 - b.a1, b.b2 - b.a2];
            assert!(
                diffs.iter().all(|d| d.abs() < 1e-12),
                "fc {fc} q {qv}: {b:?}"
            );
        }
    }
}

/// Every pole and zero is inside the unit circle: the filter is stable and its inverse is. Both
/// forms of the section have the poles.
#[test]
fn the_bell_poles_and_zeros_are_inside_the_unit_circle() {
    for fc in CENTRES {
        for qv in QS {
            for db in GAINS {
                let sos = bell(fc, qv, db);
                let b = sos.sections().next().unwrap();
                assert!(b.spectral_radius() < 1.0, "fc {fc} q {qv} gain {db}: {b:?}");
                assert!(sos.is_stable(), "fc {fc} q {qv} gain {db}");
                let zeros = SecondOrder {
                    a1: b.b1 / b.b0,
                    a2: b.b2 / b.b0,
                    ..b
                };
                assert!(
                    zeros.spectral_radius() < 1.0,
                    "fc {fc} q {qv} gain {db}: zeros"
                );
            }
        }
    }
}

/// The direct and state-variable forms of the bell are one transfer function.
#[test]
fn the_two_forms_of_the_bell_have_one_response() {
    for fc in CENTRES {
        for qv in QS {
            for db in GAINS {
                let sos = bell(fc, qv, db);
                for f in [30.0, 200.0, 1500.0, 9000.0, 17000.0, 23500.0] {
                    let (a, b) = (response(&sos, f), direct_response(&sos, f));
                    assert!(
                        (a - b).norm_sqr().sqrt() <= 1e-8 * (1.0 + a.norm_sqr().sqrt()),
                        "fc {fc} q {qv} gain {db} at {f}: {a} against {b}"
                    );
                }
            }
        }
    }
}

/// A boost and the cut of the same gain multiply to unity at every frequency (the analog cut is the
/// reciprocal of the analog boost), in magnitude and in phase.
#[test]
fn a_boost_and_the_cut_of_the_same_gain_cancel() {
    for fc in CENTRES {
        for qv in QS {
            for db in [3.0f64, 12.0, 24.0] {
                let (up, down) = (bell(fc, qv, db), bell(fc, qv, -db));
                for f in [200.0, 1500.0, 9000.0, 17000.0, 23500.0] {
                    let product = response(&up, f) * response(&down, f);
                    assert!(
                        (product - Complex64::new(1.0, 0.0)).norm_sqr().sqrt() < 1e-9,
                        "fc {fc} q {qv} gain {db} at {f}: {product}"
                    );
                }
            }
        }
    }
}

/// Every gain up to the limit of `BellGain` is designed stable and has the stated decibels at the
/// centre to 0.1%, either way, at Q 0.1 to 30 and centres from 30 Hz to 20 kHz, wherever the poles
/// decay by `MatchedBell::MIN_DECAY` or more.
#[test]
fn a_bell_up_to_the_limit_of_the_gain_is_stable_and_has_its_gain() {
    let limit = BellGain::MAX.get();
    let mut designed = 0;
    for fc in [30.0, 1_000.0, 20_000.0] {
        for db in [-limit, -60.0, 60.0, limit] {
            for qv in [0.1, 1.0, 30.0] {
                let Ok(sos) = MatchedBell::new(q(qv), gain(db)).design(Hz::new(fc), RATE) else {
                    continue;
                };
                designed += 1;
                assert!(sos.is_stable(), "fc {fc} gain {db} q {qv}");
                let at = gain_db(&sos, fc);
                assert!(
                    (at - db).abs() < 1e-3 * db.abs(),
                    "fc {fc} q {qv}: {at} dB against {db}"
                );
            }
        }
    }
    assert!(designed >= 30, "{designed}");
}

/// A centre at or past Nyquist, at or below 0 or not a number is refused by name.
#[test]
fn the_design_refuses_a_centre_the_rate_cannot_take() {
    for centre in [24000.0f64, 30000.0, 0.0, -10.0, f64::NAN] {
        let err = MatchedBell::new(q(1.0), gain(6.0)).design(Hz::new(centre), RATE);
        assert!(
            matches!(
                err,
                Err(BellError::Design(DesignError::Cutoff { nyquist, .. })) if nyquist == Hz::new(24000.0)
            ),
            "bell {centre}: {err:?}"
        );
    }
}

/// The gain is a range-checked value: `-120..=120` dB build, the rest and NaN are refused and
/// nothing clamps.
#[test]
fn a_bell_gain_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: BellGain::new,
        get: BellGain::get,
        valid: &[-120.0, -24.0, 0.0, 3.0, 120.0],
        invalid: &[
            120.0 + 1e-9,
            -120.0 - 1e-9,
            200.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
    assert_eq!(BellGain::new(6.0).unwrap().db(), Db::new(6.0));
}

/// The poles' decay per frame of a design: `w0 / (2 A Q)`.
fn decay(fc: f64, qv: f64, db: f64) -> f64 {
    let a = 10.0f64.powf(db.abs() / 40.0);
    2.0 * core::f64::consts::PI * fc / RATE.get() / (2.0 * a * qv)
}

/// A centre too low for its Q and gain is refused as `Narrow`, with the decay it would have, and
/// the same design just above the limit is made and places its centre gain to 1e-3 of the
/// decibels: the limit is the one the doc states (`MIN_DECAY`), found where `decay` crosses it.
#[test]
fn a_centre_too_low_for_the_q_and_gain_is_refused_as_narrow() {
    for (qv, db) in [(1.0, 24.0), (30.0, 60.0), (1000.0, 12.0), (0.5, -120.0)] {
        // The centre where the decay is `factor` times the limit.
        let at = |factor: f64| {
            let fc = factor
                * MatchedBell::MIN_DECAY
                * RATE.get()
                * (2.0 * 10.0f64.powf(db.abs() / 40.0) * qv)
                / (2.0 * core::f64::consts::PI);
            (
                fc,
                MatchedBell::new(q(qv), gain(db)).design(Hz::new(fc), RATE),
            )
        };
        let (fc, below) = at(0.9);
        match below {
            Err(BellError::Narrow { decay: d, min }) => {
                assert!((d - decay(fc, qv, db)).abs() < 1e-12 * d, "{d}");
                assert_eq!(min, MatchedBell::MIN_DECAY);
            }
            other => panic!("q {qv} gain {db} fc {fc}: {other:?}"),
        }
        let (fc, above) = at(1.1);
        let sos = above.unwrap_or_else(|e| panic!("q {qv} gain {db} fc {fc}: {e}"));
        let centre = gain_db(&sos, fc);
        assert!(
            (centre - db).abs() < 1e-3 * db.abs(),
            "q {qv} gain {db} fc {fc}: {centre} dB"
        );
    }
}

/// The grid of centres, Qs and gains the other tests visit is designed without a refusal.
#[test]
fn a_bell_designs_across_the_valid_range_unchanged() {
    for fc in CENTRES {
        for qv in QS {
            for db in GAINS {
                let result = MatchedBell::new(q(qv), gain(db)).design(Hz::new(fc), RATE);
                assert!(result.is_ok(), "fc {fc} q {qv} gain {db}: {result:?}");
            }
        }
    }
}

/// The getters return what the constructor took.
#[test]
fn the_getters_return_the_constructors_arguments() {
    let bell = MatchedBell::new(q(2.5), gain(-7.0));
    assert_eq!((bell.q(), bell.gain()), (q(2.5), gain(-7.0)));
}

/// The bell rings no longer than its tail says: the declared tail covers the last frame of an `f64`
/// impulse response above the floor, for centres 90 Hz to 15 kHz, Q 0.1 to 30 and gains of 6 to 24
/// dB either way.
#[test]
fn the_bell_tail_covers_the_impulse_response() {
    for fc in [90.0f64, 700.0, 4_000.0, 15_000.0] {
        for qv in [0.1f64, 0.7, 4.0, 30.0] {
            for db in [-24.0f64, -6.0, 6.0, 24.0] {
                let sos = bell(fc, qv, db);
                let Tail::Finite(declared) = sos.tail(Db::new(-60.0)) else {
                    panic!("fc {fc} q {qv} gain {db}");
                };
                let b = sos.sections().next().unwrap();
                let (mut z, mut h) = ([0.0f64; 2], vec![]);
                for n in 0..declared.get() * 3 + 500 {
                    let x = if n == 0 { 1.0 } else { 0.0 };
                    let y = b.b0 * x + z[0];
                    z[0] = b.b1 * x - b.a1 * y + z[1];
                    z[1] = b.b2 * x - b.a2 * y;
                    h.push(y);
                }
                let peak = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let last = h.iter().rposition(|v| v.abs() >= 1e-3 * peak).unwrap() + 1;
                assert!(
                    declared.get() >= last,
                    "fc {fc} q {qv} gain {db}: {} under {last}",
                    declared.get()
                );
            }
        }
    }
}

/// The narrowest boost the bell is asked for (Q 30, +24 dB, 20 Hz, the slowest ring of the range):
/// the impulse response is a direct term and a ring `h[m] = A1 p1^(m-1) + A2 p2^(m-1)` for `m >= 1`,
/// `A_k = (c1 p_k + c0) / (p_k - p_other)`, `c1 = b1 - b0 a1`, `c0 = b2 - b0 a2`, so `|h[m]| <=
/// (|A1| + |A2|) r^(m-1)` for the pole radius `r`, and the ring is under the floor of the response's
/// peak from the frame `1 + ceil(ln(floor peak / c) / ln r)`. The declared tail covers the last
/// frame measured above that floor, is no more than that analytic frame plus the quarter period of
/// the ring that `Lti::tail` adds (the most a sample can fall short of the envelope), and the
/// response is under the floor from the declared tail on. The tail is measured to the peak of the
/// impulse response, as `Lti::tail` states: here the direct term, which the ring is under the floor
/// of from its first frame.
#[test]
fn the_narrowest_boost_has_a_tail_as_long_as_its_ring() {
    let sos = bell(20.0, 30.0, 24.0);
    let Tail::Finite(declared) = sos.tail(Db::new(-60.0)) else {
        panic!("a finite tail");
    };
    let b = sos.sections().next().unwrap();
    let mut z = [0.0f64; 2];
    let h: Vec<f64> = (0..4 * declared.get())
        .map(|n| {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let y = b.b0 * x + z[0];
            z[0] = b.b1 * x - b.a1 * y + z[1];
            z[1] = b.b2 * x - b.a2 * y;
            y
        })
        .collect();
    let peak = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let last = h.iter().rposition(|v| v.abs() >= 1e-3 * peak).unwrap() + 1;
    assert!(declared.get() >= last, "{} under {last}", declared.get());
    let [p1, p2] = b.poles();
    let r = p1.norm_sqr().sqrt();
    let (c1, c0) = (b.b1 - b.b0 * b.a1, b.b2 - b.b0 * b.a2);
    let residues = ((p1 * c1 + c0).norm_sqr().sqrt() + (p2 * c1 + c0).norm_sqr().sqrt())
        / (p1 - p2).norm_sqr().sqrt();
    let analytic = 1.0 + ((1e-3 * peak / residues).ln() / r.ln()).ceil().max(0.0);
    let quarter_period = (core::f64::consts::TAU / (p1.im.atan2(p1.re)).abs() / 4.0).ceil();
    assert!(
        last as f64 <= analytic,
        "the ring {last} is past its bound {analytic}"
    );
    assert!(
        declared.get() as f64 <= analytic + quarter_period + 2.0,
        "{} over the analytic {analytic} + {quarter_period}",
        declared.get()
    );
    assert!(h[declared.get()..].iter().all(|v| v.abs() < 1e-3 * peak));
}

const SWEEP_RATES: [f64; 5] = [4_000.0, 22_050.0, 48_000.0, 192_000.0, 768_000.0];
const SWEEP_QS: [f64; 7] = [0.001, 0.01, 0.5, 4.0, 100.0, 1_000.0, 1e6];
const SWEEP_GAINS: [f64; 9] = [-120.0, -60.0, -12.0, -1e-3, 0.0, 1e-3, 12.0, 60.0, 120.0];

/// The centres a sweep takes at `rate`: the band's edges and eight points inside it.
fn sweep_centres(rate: SampleRate) -> Vec<Hz> {
    let band = tutti_dsp_section::cutoff_range(rate);
    let (low, high) = (band.start().get(), band.end().get());
    let mut out = vec![*band.start(), *band.end()];
    out.extend((1..8).map(|i| Hz::new(low * (high / low).powf(f64::from(i) / 8.0))));
    out
}

/// Where the fallible design takes the bell the clamped design is the same cascade, bit for bit;
/// where it refuses the bell as too narrow the clamped one is one stable section whose gain at the
/// centre is the gain the decay leaves room for (0 dB where there is none), a cut staying a cut;
/// and it is never a stage swapped for the identity.
#[test]
fn a_clamped_bell_is_the_bell_or_the_widest_one_the_decay_allows() {
    let (mut taken, mut narrowed) = (0, 0);
    for rate in SWEEP_RATES {
        let rate = SampleRate::new(rate).unwrap();
        for centre in sweep_centres(rate) {
            for qv in SWEEP_QS {
                for g in SWEEP_GAINS {
                    let bell = MatchedBell::new(q(qv), gain(g));
                    let clamped = bell.design_clamped(centre, rate);
                    assert_eq!(clamped.len(), 1);
                    assert!(clamped.is_stable(), "{centre:?} Q {qv} {g} dB at {rate:?}");
                    let in_range = (tutti_dsp_section::MIN_Q.get()
                        ..=tutti_dsp_section::MAX_Q.get())
                        .contains(&qv);
                    match bell.design(centre, rate) {
                        Ok(exact) if in_range => {
                            taken += 1;
                            assert_eq!(clamped, exact);
                        }
                        Err(BellError::Narrow { .. }) if in_range => {
                            narrowed += 1;
                            let w0 = centre.to_radians_per_frame(rate).get();
                            let room = (40.0 * (w0 / (2.0 * qv * MatchedBell::MIN_DECAY)).log10())
                                .max(0.0);
                            let want = g.signum() * room.min(g.abs());
                            let at = gain_db(&clamped, centre.get());
                            assert!(
                                (at - want).abs() < 0.05,
                                "{centre:?} Q {qv} {g} dB at {rate:?}: {at} against {want}"
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    assert!(taken > 500 && narrowed > 100, "{taken} {narrowed}");
}

/// A quality factor outside `MIN_Q..=MAX_Q` is the one at the nearest bound, and a centre outside
/// the band the one at its nearest edge.
#[test]
fn a_clamped_bell_outside_the_ranges_is_the_bell_at_the_nearest_bound() {
    let rate = SampleRate::HZ_48000;
    let band = tutti_dsp_section::cutoff_range(rate);
    let at = |qv: f64, centre: Hz| MatchedBell::new(q(qv), gain(9.0)).design_clamped(centre, rate);
    let exact = |qv: f64, centre: Hz| {
        MatchedBell::new(q(qv), gain(9.0))
            .design(centre, rate)
            .unwrap()
    };
    let c = Hz::new(2_000.0);
    assert_eq!(at(1e-9, c), exact(tutti_dsp_section::MIN_Q.get(), c));
    assert_eq!(
        at(1e12, Hz::new(10_000.0)),
        exact(tutti_dsp_section::MAX_Q.get(), Hz::new(10_000.0))
    );
    assert_eq!(at(1.0, Hz::new(1e9)), exact(1.0, *band.end()));
    assert_eq!(at(1.0, Hz::new(f64::NAN)), exact(1.0, *band.start()));
    assert!(
        MatchedBell::new(q(1.0), gain(9.0))
            .design(Hz::new(1e9), rate)
            .is_err()
    );
}
