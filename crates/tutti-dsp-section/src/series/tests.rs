use super::*;
use crate::testing::{Polar, run};
use crate::{FirstOrder, SecondOrder};
use tutti_dsp_fixtures::sine;
use tutti_units::{Hz, Q, SampleRate};

const RATE: SampleRate = SampleRate::HZ_48000;

fn first(f: f64, highpass: bool) -> FirstOrder<f64> {
    if highpass {
        FirstOrder::highpass(Hz::new(f), RATE).unwrap()
    } else {
        FirstOrder::lowpass(Hz::new(f), RATE).unwrap()
    }
}

fn amplitude_through<S: Section<Sample = f64>>(section: &S, f: f64) -> f64 {
    let y = run(section, &sine(24_000, Hz::new(f), RATE));
    // The last 12 000 frames hold whole cycles of each frequency tried: the amplitude is
    // `sqrt(2)` times the root mean square.
    let tail = &y[12_000..];
    (2.0 * tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt()
}

/// The transfer function of sections in series is the product of theirs (Smith, "Series and
/// Parallel Filter Sections"): a sine comes out at the product of the gains.
#[test]
fn sections_in_series_multiply_their_gains() {
    let (hp, lp) = (first(300.0, true), first(3_000.0, false));
    let mut band = Series::<FirstOrder<f64>, 4>::new();
    band.push(hp).unwrap();
    band.push(lp).unwrap();
    for f in [100.0, 900.0, 7_000.0] {
        let want =
            hp.response(Hz::new(f), RATE).modulus() * lp.response(Hz::new(f), RATE).modulus();
        let got = amplitude_through(&band, f);
        assert!((got - want).abs() < 1e-3 * want, "{f} Hz");
    }
}

/// The transfer function of sections in parallel is the sum of theirs: the output is the sum of
/// the outputs, and at DC the gains add.
#[test]
fn sections_in_parallel_add_their_outputs() {
    let a = SecondOrder::<f64>::resonator(Hz::new(500.0), 0.99, RATE).unwrap();
    let b = SecondOrder::<f64>::resonator(Hz::new(1_700.0), 0.97, RATE).unwrap();
    let mut modes = Parallel::<SecondOrder<f64>, 3>::new();
    modes.push(a).unwrap();
    modes.push(b).unwrap();
    let x = tutti_dsp_fixtures::noise(500, 9);
    let (ya, yb) = (run(&a, &x), run(&b, &x));
    for (n, y) in run(&modes, &x).iter().enumerate() {
        assert!((y - (ya[n] + yb[n])).abs() < 1e-12, "frame {n}");
    }
    let mut dc = Parallel::<FirstOrder<f64>, 2>::new();
    dc.push(first(1_000.0, false)).unwrap();
    dc.push(first(2_000.0, false)).unwrap();
    let y = run(&dc, &[1.0; 4_000]);
    assert!((y[3_999] - 2.0).abs() < 1e-9);
}

#[test]
fn an_empty_series_passes_its_input_and_an_empty_parallel_is_silent() {
    let x = tutti_dsp_fixtures::noise(20, 1);
    assert_eq!(run(&Series::<FirstOrder<f64>, 3>::new(), &x), x);
    assert!(
        run(&Parallel::<FirstOrder<f64>, 3>::new(), &x)
            .iter()
            .all(|&y| y == 0.0)
    );
    assert_eq!(
        run(&<Series<FirstOrder<f64>, 3> as Section>::IDENTITY, &x),
        x
    );
    assert_eq!(
        run(&<Parallel<FirstOrder<f64>, 3> as Section>::IDENTITY, &x),
        x
    );
}

#[test]
fn a_section_past_the_capacity_comes_back() {
    let one = first(100.0, false);
    let mut series = Series::<FirstOrder<f64>, 1>::new();
    assert_eq!(series.push(one), Ok(()));
    assert_eq!(series.push(first(200.0, false)), Err(first(200.0, false)));
    assert_eq!(series.as_slice(), &[one]);
    let mut parallel = Parallel::<FirstOrder<f64>, 1>::new();
    assert_eq!(parallel.push(one), Ok(()));
    assert_eq!(parallel.push(one), Err(one));
    assert_eq!(parallel.as_slice(), &[one]);
}

/// A series blends with one of more sections by bringing the extra ones in from the identity:
/// the ends are the series, and the middle of a lowpass joining an empty series is half way
/// between the identity and the lowpass in each coefficient.
#[test]
fn blending_series_of_different_lengths_pads_with_the_identity() {
    let lp = first(2_000.0, false);
    let empty = Series::<FirstOrder<f64>, 2>::new();
    let mut one = empty;
    one.push(lp).unwrap();
    assert_eq!(empty.lerp(&one, 0, 4), empty);
    assert_eq!(empty.lerp(&one, 4, 4), one);
    let mid = empty.lerp(&one, 2, 4);
    assert_eq!(mid.len(), 1);
    let want = FirstOrder::IDENTITY.lerp(&lp, 2, 4);
    assert_eq!(mid.as_slice(), &[want]);
}

/// Parallels of different lengths do not blend: the old one stays until the ramp ends.
#[test]
fn parallels_of_different_lengths_switch_when_the_ramp_ends() {
    let mut one = Parallel::<FirstOrder<f64>, 2>::new();
    one.push(first(500.0, false)).unwrap();
    let mut two = one;
    two.push(first(900.0, false)).unwrap();
    assert_eq!(one.lerp(&two, 3, 4), one);
    assert_eq!(one.lerp(&two, 4, 4), two);
    assert_eq!(two.lerp(&two, 1, 4), two);
}

/// A series rings at least as long as its slowest section and a parallel as long as its slowest
/// at its share of the floor; none has no tail.
#[test]
fn the_tail_of_a_series_covers_its_slowest_section_and_a_parallel_takes_a_share() {
    let (a, b) = (first(40.0, false), first(400.0, false));
    let floor = Db::new(-60.0);
    let (ta, tb) = (a.tail(floor), b.tail(floor));
    let mut series = Series::<FirstOrder<f64>, 2>::new();
    let mut parallel = Parallel::<FirstOrder<f64>, 2>::new();
    for s in [a, b] {
        series.push(s).unwrap();
        parallel.push(s).unwrap();
    }
    assert!(series.tail(floor).samples() >= ta.max(tb).samples());
    let share = Db::new(-60.0 - 20.0 * 2f64.log10());
    assert_eq!(parallel.tail(floor), a.tail(share).max(b.tail(share)));
    assert!(parallel.tail(floor).samples() >= ta.max(tb).samples());
    assert_eq!(Series::<FirstOrder<f64>, 2>::new().tail(floor), Tail::None);
}

#[test]
fn a_nan_word_in_any_section_is_not_finite() {
    let mut series = Series::<FirstOrder<f64>, 2>::new();
    series.push(first(500.0, false)).unwrap();
    let mut state = <Series<FirstOrder<f64>, 2> as Section>::State::default();
    assert!(<Series<FirstOrder<f64>, 2> as Section>::is_finite(&state));
    series.tick(&mut state, f64::NAN);
    assert!(!<Series<FirstOrder<f64>, 2> as Section>::is_finite(&state));
    let _ = Q::BUTTERWORTH;
}

fn four_resonant_lowpasses() -> [SecondOrder<f64>; 4] {
    [150.0, 300.0, 450.0, 600.0]
        .map(|f| SecondOrder::lowpass(Hz::new(f), Q::new(8.0).unwrap(), RATE).unwrap())
}

/// A series that shrinks and grows again brings its regained sections back from silence: after a
/// frame at the shorter length the states past it are silent, so the grown series continues as
/// one whose first sections kept their words and whose others never ran.
#[test]
fn a_series_that_grows_again_starts_the_regained_sections_from_silence() {
    let sections = four_resonant_lowpasses();
    let (mut long, mut short) = (Series::<_, 4>::new(), Series::<_, 4>::new());
    for (n, section) in sections.into_iter().enumerate() {
        long.push(section).unwrap();
        if n < 2 {
            short.push(section).unwrap();
        }
    }
    let loud = tutti_dsp_fixtures::noise(200, 3);
    let mut state = SectionStates::default();
    for &x in &loud {
        long.tick(&mut state, x);
    }
    // The first two sections alone, from silence, over the same input.
    let mut kept = SectionStates::default();
    for &x in &loud {
        short.tick(&mut kept, x);
    }
    // One frame at the short length, then the long series again over silence.
    let (x0, x1) = (0.25, 0.0);
    short.tick(&mut state, x0);
    short.tick(&mut kept, x0);
    let mut reference = SectionStates::default();
    reference.0[..2].copy_from_slice(&kept.0[..2]);
    for n in 0..50 {
        let got = long.tick(&mut state, x1);
        let want = long.tick(&mut reference, x1);
        assert_eq!(got, want, "frame {n}");
    }
}

/// The same for the places of a parallel past its length.
#[test]
fn a_parallel_that_grows_again_starts_the_regained_sections_from_silence() {
    let sections = four_resonant_lowpasses();
    let (mut long, mut short) = (Parallel::<_, 4>::new(), Parallel::<_, 4>::new());
    for (n, section) in sections.into_iter().enumerate() {
        long.push(section).unwrap();
        if n < 2 {
            short.push(section).unwrap();
        }
    }
    let loud = tutti_dsp_fixtures::noise(200, 3);
    let mut state = SectionStates::default();
    let mut kept = SectionStates::default();
    for &x in &loud {
        long.tick(&mut state, x);
        short.tick(&mut kept, x);
    }
    short.tick(&mut state, 0.25);
    short.tick(&mut kept, 0.25);
    let mut reference = SectionStates::default();
    reference.0[..2].copy_from_slice(&kept.0[..2]);
    for n in 0..50 {
        let got = long.tick(&mut state, 0.0);
        let want = long.tick(&mut reference, 0.0);
        assert_eq!(got, want, "frame {n}");
    }
}

/// `distance` of two series of one length is the sum over the sections; of two of different
/// lengths, the sections the shorter lacks count from the identity. A parallel does the same.
#[test]
fn the_distance_sums_the_sections_and_counts_a_missing_one_from_the_identity() {
    let a = FirstOrder::<f64> {
        b0: 0.5,
        b1: 0.0,
        a1: 0.0,
    };
    let b = FirstOrder::<f64> {
        b0: 0.25,
        b1: 0.25,
        a1: 0.0,
    };
    let (mut one, mut two) = (Series::<FirstOrder<f64>, 3>::new(), Series::new());
    one.push(a).unwrap();
    two.push(b).unwrap();
    // 0.25 + 0.25.
    assert_eq!(one.distance(&two), 0.5);
    two.push(b).unwrap();
    // The second section of `two` against the identity (b0 = 1): 0.75 + 0.25.
    assert_eq!(one.distance(&two), 0.5 + 1.0);
    assert_eq!(two.distance(&one), 1.5);
    assert_eq!(two.distance(&two), 0.0);

    let (mut p, mut q) = (Parallel::<FirstOrder<f64>, 3>::new(), Parallel::new());
    p.push(a).unwrap();
    q.push(b).unwrap();
    assert_eq!(p.distance(&q), 0.5);
    q.push(b).unwrap();
    assert_eq!(p.distance(&q), 1.5);

    let mut bad = one;
    bad.push(FirstOrder { b0: f64::NAN, ..a }).unwrap();
    assert!(!one.distance(&bad).is_finite());
}

/// A cascade of sections whose numerators equal their denominators to within rounding (a flat
/// equalizer: 31 bells at 0 dB) has the tail of that rounding: the sum of the response past the first
/// frame is under the floor from the start, where a bound that kept the direct term in the weight
/// would state the ring of its poles (several hundred frames for these).
#[test]
fn a_flat_cascade_has_no_tail_and_one_that_is_almost_flat_has_a_short_one() {
    let flat = |noise: f64| SecondOrder {
        b0: 1.0,
        b1: -1.9 + noise,
        b2: 0.95,
        a1: -1.9,
        a2: 0.95,
    };
    let floor = Db::new(-60.0);
    for noise in [0.0, 1e-16, 1e-13] {
        let mut series = Series::<SecondOrder<f64>, 31>::new();
        for _ in 0..31 {
            assert!(series.push(flat(noise)).is_ok());
        }
        assert_eq!(series.tail(floor), Tail::None, "noise {noise}");
    }
    // A section that does ring keeps its tail in a cascade with flat ones, whose poles (the same
    // four-fold cluster) lengthen the bound by the cluster's `ln(e n)` and no more.
    let mut series = Series::<SecondOrder<f64>, 4>::new();
    for _ in 0..3 {
        assert!(series.push(flat(0.0)).is_ok());
    }
    let ringing = SecondOrder {
        b0: 1.0,
        b1: -1.9 + 0.3,
        b2: 0.95,
        a1: -1.9,
        a2: 0.95,
    };
    assert!(series.push(ringing).is_ok());
    let (Tail::Finite(whole), Tail::Finite(alone)) = (series.tail(floor), ringing.tail(floor))
    else {
        panic!("a finite tail")
    };
    assert!(
        whole >= alone && whole.get() * 2 <= alone.get() * 3,
        "{whole:?} {alone:?}"
    );
}
