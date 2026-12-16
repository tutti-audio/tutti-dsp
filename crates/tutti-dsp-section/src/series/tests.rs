use super::*;
use crate::testing::{Polar, run, sine};
use crate::{FirstOrder, SecondOrder};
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
    let x = crate::testing::noise(500, 9);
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
    let x = crate::testing::noise(20, 1);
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
    let mut parallel = Parallel::<FirstOrder<f64>, 0>::new();
    assert_eq!(parallel.push(one), Err(one));
    assert!(parallel.is_empty());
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

/// Tails add in series and the longest wins in parallel.
#[test]
fn the_tail_of_a_series_adds_and_the_tail_of_a_parallel_is_the_longest() {
    let (a, b) = (first(40.0, false), first(400.0, false));
    let floor = Db::new(-60.0);
    let (ta, tb) = (a.tail(floor), b.tail(floor));
    let mut series = Series::<FirstOrder<f64>, 2>::new();
    let mut parallel = Parallel::<FirstOrder<f64>, 2>::new();
    for s in [a, b] {
        series.push(s).unwrap();
        parallel.push(s).unwrap();
    }
    assert_eq!(series.tail(floor), ta.then(tb));
    assert_eq!(parallel.tail(floor), ta.max(tb));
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
