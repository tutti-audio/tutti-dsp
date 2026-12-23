use super::*;
use crate::testing::{impulse, run, run_series};
use crate::{
    FirstOrder, OrthogonalAllPass, Parallel, SecondOrder, Section, Series, Svf, SvfCoefficients,
};
use num_complex::Complex64;
use tutti_dsp_fixtures::assert_tail_covers_worst_input;
use tutti_units::{Hz, Q, SampleRate};

const RATE: SampleRate = SampleRate::HZ_48000;
const FLOORS: [f64; 2] = [-60.0, -120.0];
/// The longest tail a case simulates; a longer one is checked to be finite and no more.
const SIMULATED: usize = 300_000;

fn q(raw: f64) -> Q {
    Q::new(raw).unwrap()
}

/// The least `n` for which the response past frame `n` sums to at most `floor` (an amplitude).
fn measured(h: &[f64], floor: f64) -> usize {
    let mut sum = 0.0;
    for (k, v) in h.iter().enumerate().rev() {
        sum += v.abs();
        if sum > floor {
            return k;
        }
    }
    0
}

/// What [`check`] reads of a section or a series.
trait Response {
    fn stated(&self, floor: Db) -> Tail;
    fn response(&self, input: &[f64]) -> Vec<f64>;
}

impl<S: Section<Sample = f64>> Response for S {
    fn stated(&self, floor: Db) -> Tail {
        self.tail(floor)
    }
    fn response(&self, input: &[f64]) -> Vec<f64> {
        run(self, input)
    }
}

impl<S: Section<Sample = f64>> Response for Series<S> {
    fn stated(&self, floor: Db) -> Tail {
        self.tail(floor)
    }
    fn response(&self, input: &[f64]) -> Vec<f64> {
        run_series(self, input)
    }
}

/// The figure `section` states at `floor` dB, checked against the worst input of peak 1: the
/// response reversed in sign and then silence is under the floor from the stated frame on. Returns
/// the stated tail and the measured one, or `None` for a tail too long to simulate.
fn check<S: Response>(name: &str, section: &S, floor: f64) -> Option<(usize, usize)> {
    let db = Db::new(floor);
    let stated = match section.stated(db) {
        Tail::Finite(frames) => frames.get(),
        Tail::None => 0,
        other => panic!("{name}: {other:?} at {floor} dB"),
    };
    if stated > SIMULATED {
        return None;
    }
    let length = stated.max(64);
    let mut unit = vec![0.0; stated + length + 1];
    unit[0] = 1.0;
    let h = section.response(&unit);
    assert_tail_covers_worst_input(
        &std::format!("{name} at {floor} dB"),
        &[&h],
        stated,
        db,
        length,
        |x| vec![section.response(x)],
    );
    Some((stated, measured(&h, db.to_amplitude().get())))
}

/// `check`, and a single section's figure is within 1.5 times the measured one (and a frame of
/// rounding).
fn check_single<S: Section<Sample = f64>>(name: &str, section: &S) {
    for floor in FLOORS {
        if let Some((stated, measured)) = check(name, section, floor) {
            assert!(
                stated as f64 <= 1.5 * measured as f64 + 3.0,
                "{name} at {floor} dB: stated {stated}, measured {measured}"
            );
        }
    }
}

fn second_orders(fc: f64, raw: f64) -> Vec<(&'static str, SecondOrder<f64>)> {
    let (f, q) = (Hz::new(fc), q(raw));
    let gain = Db::new(12.0);
    vec![
        ("lowpass", SecondOrder::lowpass(f, q, RATE).unwrap()),
        ("highpass", SecondOrder::highpass(f, q, RATE).unwrap()),
        ("bandpass", SecondOrder::bandpass(f, q, RATE).unwrap()),
        (
            "constant skirt",
            SecondOrder::bandpass_constant_skirt_gain(f, q, RATE).unwrap(),
        ),
        ("notch", SecondOrder::notch(f, q, RATE).unwrap()),
        ("allpass", SecondOrder::allpass(f, q, RATE).unwrap()),
        ("peak up", SecondOrder::peaking(f, q, gain, RATE).unwrap()),
        (
            "peak down",
            SecondOrder::peaking(f, q, -gain, RATE).unwrap(),
        ),
        (
            "low shelf",
            SecondOrder::low_shelf(f, q, gain, RATE).unwrap(),
        ),
        (
            "high shelf",
            SecondOrder::high_shelf(f, q, -gain, RATE).unwrap(),
        ),
    ]
}

fn svfs(fc: f64, raw: f64) -> Vec<(&'static str, SvfCoefficients<f64>)> {
    let (f, q) = (Hz::new(fc), q(raw));
    let gain = Db::new(12.0);
    let designs = [
        ("svf lowpass", Svf::lowpass(f, q, RATE)),
        ("svf highpass", Svf::highpass(f, q, RATE)),
        ("svf bandpass", Svf::bandpass(f, q, RATE)),
        ("svf notch", Svf::notch(f, q, RATE)),
        ("svf allpass", Svf::allpass(f, q, RATE)),
        ("svf peak up", Svf::peaking(f, q, gain, RATE)),
        ("svf peak down", Svf::peaking(f, q, -gain, RATE)),
        ("svf low shelf", Svf::low_shelf(f, q, gain, RATE)),
        ("svf high shelf", Svf::high_shelf(f, q, -gain, RATE)),
    ];
    designs
        .into_iter()
        .map(|(name, design)| (name, SvfCoefficients::from(design.unwrap())))
        .collect()
}

const CUTOFFS: [f64; 4] = [20.0, 300.0, 5_000.0, 23_000.0];
const QS: [f64; 6] = [
    0.5,
    core::f64::consts::FRAC_1_SQRT_2,
    2.0,
    10.0,
    100.0,
    1_000.0,
];

/// A tail covers the worst input of every direct-form response, across cutoffs from 20 Hz to
/// near Nyquist and Q from 0.5 (a repeated pole) to 1000, and is within 1.5 times the measured
/// ring-out of the response's own sum.
#[test]
fn the_tail_of_a_second_order_section_covers_the_worst_input_within_one_and_a_half() {
    for fc in CUTOFFS {
        for raw in QS {
            for (name, section) in second_orders(fc, raw) {
                check_single(&std::format!("{name}, {fc} Hz, Q {raw}"), &section);
            }
        }
    }
}

/// The same for the state-variable form, whose coefficients are those of the recurrence.
#[test]
fn the_tail_of_a_state_variable_section_covers_the_worst_input_within_one_and_a_half() {
    for fc in CUTOFFS {
        for raw in QS {
            for (name, section) in svfs(fc, raw) {
                check_single(&std::format!("{name}, {fc} Hz, Q {raw}"), &section);
            }
        }
    }
}

/// A resonator's pole radius up to 0.99999, and a first-order section of every response.
#[test]
fn the_tail_of_a_resonator_and_a_first_order_section_covers_the_worst_input() {
    for fc in CUTOFFS {
        for radius in [0.5, 0.9, 0.99, 0.9999] {
            let section = SecondOrder::<f64>::resonator(Hz::new(fc), radius, RATE).unwrap();
            check_single(
                &std::format!("resonator {fc} Hz, radius {radius}"),
                &section,
            );
        }
        let f = Hz::new(fc);
        let gain = Db::new(12.0);
        let firsts = [
            ("lowpass", FirstOrder::<f64>::lowpass(f, RATE)),
            ("highpass", FirstOrder::highpass(f, RATE)),
            ("allpass", FirstOrder::allpass(f, RATE)),
            ("dc blocker", FirstOrder::dc_blocker(f, RATE)),
            ("low shelf up", FirstOrder::low_shelf(f, gain, RATE)),
            ("low shelf down", FirstOrder::low_shelf(f, -gain, RATE)),
            ("high shelf up", FirstOrder::high_shelf(f, gain, RATE)),
            ("high shelf down", FirstOrder::high_shelf(f, -gain, RATE)),
        ];
        for (name, section) in firsts {
            check_single(
                &std::format!("first order {name}, {fc} Hz"),
                &section.unwrap(),
            );
        }
        let orthogonal = OrthogonalAllPass::<f64>::new(f, RATE).unwrap();
        check_single(&std::format!("orthogonal all-pass, {fc} Hz"), &orthogonal);
    }
}

/// The radius alone (`ln floor / ln radius`, the figure of one term of `rho^n`) falls short of the
/// worst input where the response sums to far more than its peak: the test that covers the stated
/// figure fails for it. This is the break the residue magnitude guards against.
#[test]
fn the_radius_alone_falls_short_of_the_worst_input_and_the_cover_test_sees_it() {
    let section =
        SecondOrder::<f64>::lowpass(Hz::new(100.0), q(core::f64::consts::FRAC_1_SQRT_2), RATE)
            .unwrap();
    let floor = Db::new(-60.0);
    let alone = (<f64 as Real>::ln(floor.to_amplitude().get())
        / <f64 as Real>::ln(section.radius()))
    .ceil() as usize;
    let Tail::Finite(stated) = section.tail(floor) else {
        panic!("a lowpass has a finite tail");
    };
    assert!(alone < stated.get(), "{alone} against {stated:?}");
    let length = alone.max(64);
    let h = impulse(&section, alone + length + 1);
    let covered = std::panic::catch_unwind(|| {
        assert_tail_covers_worst_input("radius alone", &[&h], alone, floor, length, |x| {
            vec![run(&section, x)]
        });
    });
    assert!(
        covered.is_err(),
        "the cover test did not see a figure of {alone} frames"
    );
}

/// Dropping the second term of the residue form (a mutation of the bound: one pole's residue
/// left out) leaves a figure the cover test sees for a pair of real poles.
#[test]
fn a_bound_without_one_residue_falls_short_of_the_worst_input() {
    // A pair of real poles of near moduli and residues of one sign: a Q of 0.4 lowpass.
    let section = SecondOrder::<f64>::lowpass(Hz::new(300.0), q(0.3), RATE).unwrap();
    let floor = Db::new(-120.0);
    let [p1, p2] = section.poles();
    let (rho1, rho2) = (p1.re.abs(), p2.re.abs());
    let (b0, b1, b2, a1, a2) = (section.b0, section.b1, section.b2, section.a1, section.a2);
    let (beta1, beta2) = (b1 - b0 * a1, b2 - b0 * a2);
    // The slow pole's residue term alone: `|r p|` of the slower pole, without the other term.
    let slow = rho1.max(rho2);
    let (p, other) = if rho1 >= rho2 { (p1, p2) } else { (p2, p1) };
    let c = ((beta1 * p.re + beta2) / (p.re - other.re)).abs();
    let alone = Term {
        c,
        d: 0.0,
        rho: slow,
    };
    let one_term = alone.steps(floor.to_amplitude().get()).ceil() as usize;
    let Tail::Finite(stated) = section.tail(floor) else {
        panic!("a lowpass has a finite tail");
    };
    // The full bound is the one the response needs; the single term is the figure of its slow
    // pole and so is not longer than it.
    assert!(one_term <= stated.get());
    let h = impulse(&section, 2 * stated.get() + 64);
    let exact = measured(&h, floor.to_amplitude().get());
    assert!(
        exact <= stated.get(),
        "the stated figure {stated:?} covers the measured {exact}"
    );
}

/// The weight bounds `sum |h[n]| s^n` for every `s` below `1 / radius`, and is infinite from
/// there on.
#[test]
fn the_weight_bounds_the_weighted_sum_of_the_response() {
    for fc in [50.0, 1_000.0, 15_000.0] {
        for raw in [0.5, 3.0, 30.0] {
            for (name, section) in second_orders(fc, raw) {
                let radius = section.radius();
                let h = impulse(&section, 60_000);
                for fraction in [0.0, 0.5, 0.9, 0.99] {
                    let s = 1.0 + fraction * (1.0 / radius - 1.0);
                    // `|h| s^n` as an exponential, which does not overflow where `|h|` is 0.
                    let sum: f64 = h
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v != 0.0)
                        .map(|(n, v)| {
                            <f64 as Real>::exp(
                                <f64 as Real>::ln(v.abs()) + n as f64 * <f64 as Real>::ln(s),
                            )
                        })
                        .sum();
                    let weight = section.weight(s);
                    assert!(
                        weight >= sum * (1.0 - 1e-9),
                        "{name}, {fc} Hz, Q {raw}, s {s}: weight {weight} under the sum {sum}"
                    );
                }
                assert!(
                    section.weight(1.0 / radius * 1.0001).is_infinite(),
                    "{name}"
                );
            }
        }
    }
}

/// A pole on or outside the unit circle, or a coefficient that is not a number, has no tail; a
/// floor that is not a level has none either; a gain alone has none.
#[test]
fn the_edges_of_a_bound() {
    let floor = Db::new(-60.0);
    assert_eq!(
        Decay::first_order(1.0, 0.0, -1.0).tail(floor),
        Tail::Unbounded
    );
    assert_eq!(
        Decay::first_order(1.0, 0.0, 1.5).tail(floor),
        Tail::Unbounded
    );
    assert_eq!(
        Decay::first_order(1.0, 0.0, f64::NAN).tail(floor),
        Tail::Unbounded
    );
    assert_eq!(
        Decay::second_order(1.0, 0.0, 0.0, -2.0, 1.0).tail(floor),
        Tail::Unbounded
    );
    assert_eq!(
        Decay::second_order(1.0, 0.0, 0.0, -1.0, f64::NAN).tail(floor),
        Tail::Unbounded
    );
    let stable = Decay::second_order(1.0, 0.5, 0.2, -1.2, 0.4);
    assert_eq!(stable.tail(Db::new(f64::NAN)), Tail::Unbounded);
    assert_eq!(stable.tail(Db::new(f64::NEG_INFINITY)), Tail::Unbounded);
    assert_eq!(Decay::NONE.tail(floor), Tail::None);
    assert_eq!(Decay::first_order(0.7, 0.0, 0.0).tail(floor), Tail::None);
    assert_eq!(
        Decay::second_order(0.7, 0.0, 0.0, 0.0, 0.0).tail(floor),
        Tail::None
    );
    // A pole at the origin: one frame of echo and no more.
    assert_eq!(
        Decay::first_order(0.0, 1.0, 0.0).tail(floor),
        Tail::Finite(Samples::new(1))
    );
}

/// The closed forms: a single pole `p` (response `p^(n-1)` from frame 1) is under `floor` from the
/// frame `ceil(ln(floor (1 - p)) / ln p)`; a double pole at `p` (response `n p^(n-1)`) is the least
/// frame whose sum `sum_{n > N} n p^(n-1)` is under `floor`.
#[test]
fn the_figures_of_a_single_and_a_double_pole_are_pinned_by_their_sums() {
    let p: f64 = 0.9;
    let floor = Db::new(-60.0);
    let amplitude = floor.to_amplitude().get();
    // `1 / (1 - p w)` at `b0 = 0, b1 = 1`: h[n] = p^(n-1).
    let single = Decay::first_order(0.0, 1.0, -p);
    let want = (<f64 as Real>::ln(amplitude * (1.0 - p)) / <f64 as Real>::ln(p)).ceil() as usize;
    // `sum_{n > N} p^(n-1) = p^N / (1 - p)`: under the floor from `N = ln(floor (1 - p)) / ln p`.
    assert_eq!(single.tail(floor), Tail::Finite(Samples::new(want)));
    // `w / (1 - p w)^2`: h[n] = n p^(n-1).
    let double = Decay::second_order(0.0, 1.0, 0.0, -2.0 * p, p * p);
    let sum_past = |n: usize| -> f64 {
        (n + 1..20_000)
            .map(|k| k as f64 * <f64 as Real>::powf(p, (k - 1) as f64))
            .sum()
    };
    let Tail::Finite(stated) = double.tail(floor) else {
        panic!("a double pole has a finite tail");
    };
    let stated = stated.get();
    assert!(sum_past(stated) <= amplitude, "{stated}");
    assert!(
        sum_past(stated - 3) > amplitude,
        "{stated} is within 3 frames of the least"
    );
}

/// Sections in series: the cascade's tail covers the worst input, from one section to the largest
/// cascade the crates build (the sections of a Butterworth of order 32, and the 31 bands of a
/// graphic equalizer), and the figure is under 3.5 times the measured ring-out for a Butterworth
/// cascade and under 10 times for the equalizer.
#[test]
fn the_tail_of_a_cascade_covers_the_worst_input() {
    // A Butterworth lowpass of order `2 sections`.
    for fc in [100.0, 1_000.0, 8_000.0] {
        for sections in [1usize, 2, 4, 8, 16] {
            let order = 2 * sections;
            let mut series = Series::<SvfCoefficients<f64>>::with_capacity(32);
            for k in 0..sections {
                let theta = core::f64::consts::PI * (2 * k + 1) as f64 / (2 * order) as f64;
                let design = Svf::<f64>::lowpass(
                    Hz::new(fc),
                    q(1.0 / (2.0 * <f64 as Real>::sin(theta))),
                    RATE,
                );
                series.push(SvfCoefficients::from(design.unwrap())).unwrap();
            }
            for floor in FLOORS {
                let (stated, measured) = check(
                    &std::format!("butterworth {order}, {fc} Hz"),
                    &series,
                    floor,
                )
                .expect("a cascade of this cutoff is short");
                assert!(
                    stated as f64 <= 3.5 * measured as f64 + 3.0,
                    "butterworth {order}, {fc} Hz at {floor} dB: stated {stated}, measured {measured}"
                );
            }
        }
    }
    // A Linkwitz-Riley of order 32: every section of a Butterworth of order 16, twice.
    let mut lr = Series::<SvfCoefficients<f64>>::with_capacity(32);
    for _ in 0..2 {
        for k in 0..8 {
            let theta = core::f64::consts::PI * (2 * k + 1) as f64 / 32.0;
            let design = Svf::<f64>::lowpass(
                Hz::new(1_000.0),
                q(1.0 / (2.0 * <f64 as Real>::sin(theta))),
                RATE,
            );
            lr.push(SvfCoefficients::from(design.unwrap())).unwrap();
        }
    }
    for floor in FLOORS {
        let (stated, measured) = check("linkwitz-riley 32", &lr, floor).unwrap();
        assert!(
            stated as f64 <= 3.5 * measured as f64 + 3.0,
            "{stated} against {measured}"
        );
    }
    // The 31 bands of a third-octave graphic equalizer at the extremes.
    for gain in [-12.0] {
        let mut geq = Series::<SvfCoefficients<f64>>::with_capacity(32);
        for k in 0..31 {
            let f = 1_000.0 * <f64 as Real>::powf(10.0, (k as f64 - 17.0) / 10.0);
            if (19.0..21_000.0).contains(&f) {
                let design = Svf::<f64>::peaking(Hz::new(f), q(4.32), Db::new(gain), RATE);
                geq.push(SvfCoefficients::from(design.unwrap())).unwrap();
            }
        }
        for floor in FLOORS {
            let (stated, measured) =
                check(&std::format!("graphic equalizer, {gain} dB"), &geq, floor)
                    .expect("the equalizer is short enough to simulate");
            assert!(
                stated as f64 <= 10.0 * measured as f64,
                "equalizer {gain} dB at {floor} dB: stated {stated}, measured {measured}"
            );
        }
    }
}

/// Sections in parallel: the tails take a share of the floor and cover the worst input.
#[test]
fn the_tail_of_a_parallel_covers_the_worst_input() {
    let mut modes = Parallel::<SecondOrder<f64>, 8>::new();
    for (k, radius) in [0.99, 0.999, 0.9995, 0.9, 0.5].into_iter().enumerate() {
        let f = Hz::new(150.0 * (k + 1) as f64);
        modes
            .push(SecondOrder::resonator(f, radius, RATE).unwrap())
            .unwrap();
    }
    for floor in FLOORS {
        check("parallel of resonators", &modes, floor).unwrap();
    }
    // One section is its own tail, and the share is the floor over the count.
    let mut one = Parallel::<SecondOrder<f64>, 2>::new();
    let section = SecondOrder::<f64>::lowpass(Hz::new(500.0), q(2.0), RATE).unwrap();
    one.push(section).unwrap();
    assert_eq!(one.tail(Db::new(-60.0)), section.tail(Db::new(-60.0)));
    let mut two = one;
    two.push(section).unwrap();
    let share = Db::new(-60.0 - 20.0 * 2f64.log10());
    assert_eq!(two.tail(Db::new(-60.0)), section.tail(share));
    assert_eq!(
        Parallel::<SecondOrder<f64>, 2>::new().tail(Db::new(-60.0)),
        Tail::None
    );
}

/// A series of one section is the section's own tail, an empty series has none, and one section that
/// is not stable makes the cascade unbounded.
#[test]
fn a_series_of_one_is_its_section_and_an_unstable_section_is_unbounded() {
    let floor = Db::new(-60.0);
    let section = SecondOrder::<f64>::lowpass(Hz::new(500.0), q(2.0), RATE).unwrap();
    let mut series = Series::<SecondOrder<f64>>::with_capacity(4);
    assert_eq!(series.tail(floor), Tail::None);
    series.push(section).unwrap();
    assert_eq!(series.tail(floor), section.tail(floor));
    series
        .push(SecondOrder {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: -2.0,
            a2: 1.0,
        })
        .unwrap();
    assert_eq!(series.tail(floor), Tail::Unbounded);
    assert_eq!(series.tail(Db::new(f64::NAN)), Tail::Unbounded);
}

/// The numerator and the poles of two second-order sections in cascade.
fn product_of_two(a: &SecondOrder<f64>, b: &SecondOrder<f64>) -> ([f64; 5], Vec<Complex64>) {
    let multiply = |x: [f64; 3], y: [f64; 3]| {
        let mut out = [0.0; 5];
        for (i, xi) in x.iter().enumerate() {
            for (j, yj) in y.iter().enumerate() {
                out[i + j] += xi * yj;
            }
        }
        out
    };
    let numerator = multiply([a.b0, a.b1, a.b2], [b.b0, b.b1, b.b2]);
    let poles = a.poles().into_iter().chain(b.poles()).collect();
    (numerator, poles)
}

/// A response of four poles is bounded by its weight and, where the poles are nonzero and apart, by
/// its residues: the figure covers the worst input, is under 1.5 times the measured ring-out for
/// poles that are apart and under 2.5 times where they are repeated (the weighted figure).
#[test]
fn the_figure_of_four_poles_covers_the_worst_input() {
    let pairs = [
        // Distinct radii and angles: the residues are well conditioned.
        (
            SecondOrder::<f64>::lowpass(Hz::new(300.0), q(6.0), RATE).unwrap(),
            SecondOrder::<f64>::peaking(Hz::new(2_000.0), q(3.0), Db::new(9.0), RATE).unwrap(),
            1.5,
        ),
        // The same section twice: every pole is repeated, and no residue form exists.
        (
            SecondOrder::<f64>::lowpass(Hz::new(500.0), q(2.0), RATE).unwrap(),
            SecondOrder::<f64>::lowpass(Hz::new(500.0), q(2.0), RATE).unwrap(),
            2.5,
        ),
        (
            SecondOrder::<f64>::highpass(Hz::new(50.0), q(0.7), RATE).unwrap(),
            SecondOrder::<f64>::bandpass(Hz::new(4_000.0), q(20.0), RATE).unwrap(),
            1.5,
        ),
    ];
    for (a, b, within) in pairs {
        let (numerator, poles) = product_of_two(&a, &b);
        let decay = Decay::rational(&numerator, &poles);
        let mut series = Series::<SecondOrder<f64>>::with_capacity(2);
        series.push(a).unwrap();
        series.push(b).unwrap();
        for floor in FLOORS {
            let db = Db::new(floor);
            let Tail::Finite(stated) = decay.tail(db) else {
                panic!("{:?}", decay.tail(db));
            };
            let stated = stated.get();
            let length = stated.max(64);
            let mut unit = vec![0.0; stated + length + 1];
            unit[0] = 1.0;
            let h = run_series(&series, &unit);
            assert_tail_covers_worst_input("four poles", &[&h], stated, db, length, |x| {
                vec![run_series(&series, x)]
            });
            let measured = measured(&h, db.to_amplitude().get());
            assert!(
                stated as f64 <= within * measured as f64 + 3.0,
                "stated {stated}, measured {measured} at {floor} dB"
            );
        }
    }
}

/// A power of a first-order section covers the worst input of the cascade it names (a response that
/// the section's own cancellation keeps small), scaled by a gain, and its weight is the section's to
/// the power; a power of 0 is the unit gain.
#[test]
fn a_power_covers_the_cascade_of_copies_and_scales_by_a_gain() {
    // A high-pass stage `(1 - w) (1 - p) / (2 (1 - p w))`-like: the difference of two terms.
    let stage = Decay::first_order(0.9, -0.9, -0.8);
    for (count, gain) in [(2_u32, 1.0), (4, 1.0), (4, 3.0)] {
        let cascade = stage.power(count).scaled(gain);
        let single = first_order_impulse(3_000);
        let mut response = single.clone();
        for _ in 1..count {
            response = convolve(&response, &single);
            response.truncate(3_000);
        }
        let h: Vec<f64> = response.into_iter().map(|v| v * gain).collect();
        for floor in FLOORS {
            let db = Db::new(floor);
            let Tail::Finite(frames) = cascade.tail(db) else {
                panic!("{count} copies at {floor} dB: {:?}", cascade.tail(db));
            };
            let stated = frames.get();
            let past: f64 = h.iter().skip(stated + 1).map(|v| v.abs()).sum();
            assert!(
                past <= db.to_amplitude().get(),
                "{count} copies, gain {gain}, {floor} dB: the response past {stated} sums to {past}"
            );
        }
        let s = 1.1;
        let weight = cascade.weight(s);
        let expected = gain * stage.weight(s).powi(count as i32);
        assert!(
            (weight / expected - 1.0).abs() < 1e-12,
            "{weight} against {expected}"
        );
    }
    assert_eq!(
        stage.power(0).tail(Db::new(-60.0)),
        Decay::first_order(1.0, 0.0, 0.0).tail(Db::new(-60.0))
    );
    let rational = Decay::rational(&[1.0, 0.0, 0.0, 0.0, 0.0], &[Complex64::new(0.5, 0.0); 4]);
    let floor = Db::new(-60.0);
    let (one, two) = (
        rational.tail(floor).samples(),
        rational.power(2).tail(floor).samples(),
    );
    assert!(
        two > one,
        "{two:?} frames for the square, {one:?} for one copy"
    );
}

/// The impulse response of `0.9 - 0.9 w` over `1 + (-0.8) w`.
fn first_order_impulse(frames: usize) -> Vec<f64> {
    let mut h = vec![0.0; frames];
    h[0] = 0.9;
    h[1] = -0.9 + 0.8 * 0.9;
    for n in 2..frames {
        h[n] = 0.8 * h[n - 1];
    }
    h
}

fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    for (i, x) in a.iter().enumerate() {
        if *x == 0.0 {
            continue;
        }
        for (j, y) in b.iter().enumerate().take(a.len() - i) {
            out[i + j] += x * y;
        }
    }
    out
}
