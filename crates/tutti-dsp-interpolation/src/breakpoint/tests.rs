//! A curve against the figures of its laws, written out here.

use tutti_units::Beat;

use crate::{Breakpoint, BreakpointCurve, BreakpointError, Curvature, Decades, Exponent, Law};

fn point(at: f64, value: f64, to_next: Law) -> Breakpoint {
    Breakpoint {
        at: Beat::new(at),
        value,
        to_next,
    }
}

fn curve(points: &[Breakpoint]) -> BreakpointCurve {
    BreakpointCurve::try_from(points.to_vec()).unwrap()
}

/// The value at `beat` from a cold hint.
fn read(curve: &BreakpointCurve, beat: f64) -> f64 {
    curve.value_at(Beat::new(beat), &mut 0)
}

/// SplitMix64, mapped to `[0, 1)`.
fn unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// A segment from 2 at beat 4 to 10 at beat 8, read a quarter and three quarters along.
#[test]
fn each_law_shapes_its_segment() {
    let two = Exponent::new(2.0).unwrap();
    let k = Curvature::new(3.0).unwrap();
    let exp = |t: f64| ((3.0 * t).exp() - 1.0) / (3.0_f64.exp() - 1.0);
    let smoother = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let cases: [(Law, f64, f64); 7] = [
        (Law::Linear, 0.25, 0.75),
        (Law::Hold, 0.0, 0.0),
        (Law::PowerIn(two), 0.0625, 0.5625),
        (Law::PowerOut(two), 0.4375, 0.9375),
        (Law::PowerInOut(two), 0.125, 0.875),
        (Law::Exp(k), exp(0.25), exp(0.75)),
        (Law::Smootherstep, smoother(0.25), smoother(0.75)),
    ];
    for (law, early, late) in cases {
        let c = curve(&[point(4.0, 2.0, law), point(8.0, 10.0, Law::Linear)]);
        for (beat, g) in [(4.0, 0.0), (5.0, early), (7.0, late), (8.0, 1.0)] {
            let want = 2.0 + 8.0 * g;
            let got = read(&c, beat);
            assert!(
                (got - want).abs() < 1e-12,
                "{law:?} at {beat}: {got}, not {want}"
            );
        }
    }
}

#[test]
fn a_hold_keeps_its_value_up_to_the_next_point() {
    let c = curve(&[point(0.0, 3.0, Law::Hold), point(1.0, 7.0, Law::Linear)]);
    assert_eq!(read(&c, 0.5), 3.0);
    assert_eq!(read(&c, 1.0_f64.next_down()), 3.0);
    assert_eq!(read(&c, 1.0), 7.0);
    // Where the progress rounds to 1 before the next beat, the step still waits for it.
    let far = curve(&[point(-1e17, 3.0, Law::Hold), point(1.0, 7.0, Law::Linear)]);
    assert_eq!(read(&far, 0.0), 3.0);
}

#[test]
fn points_at_one_beat_are_a_jump_to_the_last_of_them() {
    let c = curve(&[
        point(0.0, 0.0, Law::Linear),
        point(2.0, 4.0, Law::Linear),
        point(2.0, 100.0, Law::Linear),
        point(2.0, -6.0, Law::Linear),
        point(4.0, 0.0, Law::Linear),
    ]);
    assert_eq!(read(&c, 1.0), 2.0);
    assert!((read(&c, 2.0_f64.next_down()) - 4.0).abs() < 1e-12);
    assert_eq!(read(&c, 2.0), -6.0);
    assert_eq!(read(&c, 3.0), -3.0);
}

#[test]
fn the_ends_extend_and_no_points_read_zero() {
    let c = curve(&[point(1.0, 5.0, Law::Linear), point(3.0, 9.0, Law::Linear)]);
    assert_eq!(read(&c, -100.0), 5.0);
    assert_eq!(read(&c, f64::NEG_INFINITY), 5.0);
    assert_eq!(read(&c, f64::NAN), 5.0);
    assert_eq!(read(&c, 3.0), 9.0);
    assert_eq!(read(&c, f64::INFINITY), 9.0);
    assert_eq!(read(&BreakpointCurve::default(), 2.0), 0.0);
    assert_eq!(read(&curve(&[]), 2.0), 0.0);
}

#[test]
fn values_at_the_ends_of_the_float_range_stay_finite() {
    let c = curve(&[
        point(0.0, -f64::MAX, Law::Linear),
        point(1.0, f64::MAX, Law::Linear),
    ]);
    assert_eq!(read(&c, 0.5), 0.0);
}

#[test]
fn the_next_point_is_the_first_after_the_beat() {
    let c = curve(&[
        point(1.0, 0.0, Law::Linear),
        point(2.0, 0.0, Law::Linear),
        point(2.0, 1.0, Law::Linear),
        point(5.0, 0.0, Law::Linear),
    ]);
    let next = |beat: f64| c.next_point_after(Beat::new(beat)).map(Beat::get);
    assert_eq!(next(0.0), Some(1.0));
    assert_eq!(next(1.0), Some(2.0));
    assert_eq!(next(2.0), Some(5.0));
    assert_eq!(next(5.0), None);
    assert_eq!(next(f64::NAN), None);
    assert_eq!(
        BreakpointCurve::default().next_point_after(Beat::new(0.0)),
        None
    );
}

/// Beats that mostly creep forward, sometimes leap or go back, read with the hint of the read
/// before and against a sum over all points.
#[test]
fn a_hint_never_changes_what_is_read() {
    let mut state = 7;
    let mut at = 0.0;
    let points: Vec<Breakpoint> = (0..200)
        .map(|_| {
            // About one point in five shares the beat of the one before.
            if unit(&mut state) > 0.2 {
                at += unit(&mut state);
            }
            point(at, unit(&mut state), Law::Linear)
        })
        .collect();
    let c = curve(&points);
    let mut hint = usize::MAX;
    let mut beat = -1.0;
    for i in 0..20_000 {
        let r = unit(&mut state);
        beat = if r < 0.9 {
            beat + unit(&mut state) * 0.3
        } else if r < 0.95 {
            beat + unit(&mut state) * 40.0
        } else {
            unit(&mut state) * (at + 2.0) - 1.0
        };
        if beat > at + 1.0 {
            beat = -1.0;
        }
        // Now and then exactly on a point.
        if i % 17 == 0 {
            beat = points[(unit(&mut state) * 200.0) as usize].at.get();
        }
        let got = c.value_at(Beat::new(beat), &mut hint);
        let before = points.iter().filter(|p| p.at.get() <= beat).count();
        assert_eq!(hint, before, "the hint at {beat}");
        let want = match (before.checked_sub(1), points.get(before)) {
            (None, _) => points[0].value,
            (Some(a), None) => points[a].value,
            (Some(a), Some(b)) => {
                let a = points[a];
                let t = (beat - a.at.get()) / (b.at.get() - a.at.get());
                a.value + (b.value - a.value) * t
            }
        };
        assert_eq!(got, want, "at {beat}");
    }
}

#[test]
fn a_bad_list_is_refused_by_name() {
    let ok = point(0.0, 0.0, Law::Linear);
    let refuse = |bad: Breakpoint| BreakpointCurve::try_from(vec![ok, bad]).unwrap_err();
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            refuse(point(x, 0.0, Law::Linear)),
            BreakpointError::BeatNotFinite { index: 1 }
        );
        assert_eq!(
            refuse(point(1.0, x, Law::Linear)),
            BreakpointError::ValueNotFinite { index: 1 }
        );
    }
    assert_eq!(
        refuse(point(-1.0, 0.0, Law::Linear)),
        BreakpointError::Unsorted { index: 1 }
    );
    let most = vec![ok; BreakpointCurve::MAX_POINTS];
    assert!(BreakpointCurve::try_from(most).is_ok());
    assert_eq!(
        BreakpointCurve::try_from(vec![ok; BreakpointCurve::MAX_POINTS + 1]).unwrap_err(),
        BreakpointError::TooLong {
            points: BreakpointCurve::MAX_POINTS + 1
        }
    );
}

#[test]
fn simplify_keeps_the_teeth_of_a_sawtooth_and_drops_the_collinear() {
    // Every tooth has its peak at an odd beat and a point half way up, which is on the line.
    let points: Vec<Breakpoint> = (0..12)
        .map(|i| {
            let value = [0.0, 0.5, 1.0, 0.5][i % 4];
            point(i as f64, value, Law::Linear)
        })
        .collect();
    let simple = curve(&points).simplify(0.1);
    let at: Vec<f64> = simple.points().iter().map(|p| p.at.get()).collect();
    // The troughs, the peaks, and the last point.
    assert_eq!(at, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 11.0]);
    // Teeth no taller than the tolerance go.
    let flat = curve(&points).simplify(1.0);
    assert_eq!(flat.points().len(), 2);
}

#[test]
fn simplify_keeps_a_jump_and_drops_what_is_never_read() {
    let c = curve(&[
        point(0.0, 0.0, Law::Linear),
        point(1.0, 0.0, Law::Linear),
        point(2.0, 0.0, Law::Linear),
        point(2.0, 9.0, Law::Linear),
        point(2.0, 1.0, Law::Linear),
        point(4.0, 1.0, Law::Linear),
    ]);
    let simple = c.simplify(0.01);
    let kept: Vec<(f64, f64)> = simple
        .points()
        .iter()
        .map(|p| (p.at.get(), p.value))
        .collect();
    assert_eq!(kept, [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (4.0, 1.0)]);
    for bad in [f64::NAN, -1.0] {
        assert_eq!(c.simplify(bad), c.simplify(0.0));
        assert_eq!(c.simplify(bad).points(), simple.points());
    }
    assert_eq!(
        BreakpointCurve::default().simplify(0.1),
        BreakpointCurve::default()
    );
}

/// A segment between neighbouring points keeps its law; a run that a straight segment replaces
/// becomes linear.
#[test]
fn simplify_keeps_the_law_of_a_segment_it_does_not_merge() {
    let c = curve(&[
        point(0.0, 0.0, Law::Smootherstep),
        point(1.0, 1.0, Law::Hold),
        point(2.0, 1.0, Law::Hold),
        point(3.0, 1.0, Law::Hold),
    ]);
    let laws: Vec<Law> = c
        .simplify(0.01)
        .points()
        .iter()
        .map(|p| p.to_next)
        .collect();
    assert_eq!(laws[..2], [Law::Smootherstep, Law::Linear]);
    assert_eq!(c.simplify(0.01).points().len(), 3);
}

/// The points of a smooth move with every law, then the simplified curve against the full one at
/// beats between and on the points.
#[test]
fn a_simplified_curve_stays_within_the_tolerance() {
    let mut state = 11;
    let laws = [
        Law::Linear,
        Law::Hold,
        Law::Smootherstep,
        Law::PowerIn(Exponent::new(2.0).unwrap()),
    ];
    let points: Vec<Breakpoint> = (0..400)
        .map(|i| {
            let x = i as f64 * 0.05;
            let value = x.sin() + 0.002 * unit(&mut state);
            point(x, value, laws[(unit(&mut state) * 4.0) as usize])
        })
        .collect();
    let full = curve(&points);
    for tolerance in [0.06, 0.2] {
        let simple = full.simplify(tolerance);
        assert!(
            simple.points().len() < points.len() / 2,
            "{} of {}",
            simple.points().len(),
            points.len()
        );
        for i in 0..20_000 {
            let beat = f64::from(i) * 0.001;
            let difference = (read(&simple, beat) - read(&full, beat)).abs();
            assert!(
                difference <= tolerance + 1e-12,
                "{tolerance} at {beat}: {difference}"
            );
        }
    }
}

/// The largest difference between two curves at beats a hundred thousandth apart from -1 to 2.
fn furthest(one: &BreakpointCurve, other: &BreakpointCurve) -> f64 {
    (-100_000..=200_000)
        .map(|i| {
            let beat = f64::from(i) * 1e-5;
            (read(one, beat) - read(other, beat)).abs()
        })
        .fold(0.0, f64::max)
}

/// Steep laws move furthest from a straight segment between two of the 64 equal steps that
/// `simplify` samples. Each curve here has one curved segment from 0 to 1 between two straight
/// ones, placed so that the segment from the first point to the last has at every sample a
/// difference of at most `sampled`, and between samples a larger one.
#[test]
fn simplify_bounds_what_its_samples_step_over() {
    let steep = |k| Law::Exp(Curvature::new(k).unwrap());
    let log = Law::Logarithmic(Decades::new(4.8).unwrap());
    for (law, rise) in [(log, 58.0), (steep(-64.0), 40.0), (steep(64.0), 40.0)] {
        let at_samples = (0..=64).map(|i| {
            let t = f64::from(i) / 64.0;
            law.eval_in(t) - rise * t
        });
        let (low, high) = at_samples.fold((0.0_f64, 0.0_f64), |(low, high), d| {
            (low.min(d), high.max(d))
        });
        let sampled = (high - low) / 2.0;
        let offset = -(high + low) / 2.0;
        // The straight segment from the first point to the last is `rise * beat - offset`.
        let full = curve(&[
            point(-1.0, -rise - offset, Law::Linear),
            point(0.0, 0.0, law),
            point(1.0, 1.0, Law::Linear),
            point(2.0, 2.0 * rise - offset, Law::Linear),
        ]);
        let merged = curve(&[full.points()[0], full.points()[3]]);
        let tolerance = sampled * (1.0 + 1e-9);
        let largest = furthest(&merged, &full);
        assert!(largest > tolerance + 0.05, "{law:?}: {largest}");

        let simple = full.simplify(tolerance);
        let difference = furthest(&simple, &full);
        assert!(
            difference <= tolerance + 1e-12,
            "{law:?}: {difference} past {tolerance}"
        );

        // With room above the largest difference the run is merged.
        assert_eq!(full.simplify(largest * 1.001), merged, "{law:?}");
    }
}

/// A tolerance a hair under the largest difference: finding the progress that passes it takes
/// more parts than the proof bounds, so it gives up, and the points stay.
#[test]
fn simplify_keeps_the_points_when_its_proof_gives_up() {
    let (decades, rise) = (4.8, 58.0);
    let law = Law::Logarithmic(Decades::new(decades).unwrap());
    // `1 + log10(t) / d - rise * t` is largest where its slope is 0.
    let at = 1.0 / (rise * decades * core::f64::consts::LN_10);
    let peak = 1.0 + at.log10() / decades - rise * at;
    // As above, with every sample's difference far below the peak's.
    let offset = (rise - 1.0) / 2.0;
    let full = curve(&[
        point(-1.0, -rise - offset, Law::Linear),
        point(0.0, 0.0, law),
        point(1.0, 1.0, Law::Linear),
        point(2.0, 2.0 * rise - offset, Law::Linear),
    ]);
    assert_eq!(full.simplify(offset + peak - 1e-13).points(), full.points());
}
