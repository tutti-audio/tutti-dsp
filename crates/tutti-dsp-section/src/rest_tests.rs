//! The ring of every section shape ends at exactly 0 under flush-to-zero, within the frames its
//! tail states, and the end of a ring changes no bit of a signal that does not reach it.

use crate::{
    Cascade, FirstOrder, OnePole, OnePoleState, OrthogonalAllPass, Parallel, SecondOrder, Section,
    Svf, SvfCoefficients, TptFirstOrder, negligible,
};
use tutti_units::{Db, Hz, Q, Real, SampleRate, Tail};

/// The frame at which the state of `section` is exactly 0 after an impulse and then silence, or
/// `None` if it is not there in `limit` frames. Runs under flush-to-zero.
fn landing<S: Section>(section: &S, limit: usize) -> Option<usize> {
    let zero = std::format!("{:?}", S::State::default());
    flush_denormals::with_no_denormals(|| {
        let mut state = S::State::default();
        section.tick(&mut state, S::Sample::ONE);
        (1..=limit).find(|_| {
            let y = section.tick(&mut state, S::Sample::ZERO);
            // The state is Debug only: its text is the zero state's once every value is 0
            // (`-0.0` is 0), and it is looked at only once the output is.
            y == S::Sample::ZERO && std::format!("{state:?}").replace("-0.0", "0.0") == zero
        })
    })
}

/// A floor just under the smallest normal float of `F` (1e-38 in `f32` and 1e-308 in `f64`) under
/// the impulse: a section that no level takes to 0 ends where flush-to-zero takes its products.
fn flushed<F: Real>() -> Db {
    Db::new(if core::mem::size_of::<F>() <= 4 {
        -760.0
    } else {
        -6160.0
    })
}

/// The level [`negligible`] is, under the impulse: the frame by which a section that the level
/// takes to 0 has ended.
fn level<F: Real>() -> Db {
    Db::new(20.0 * <f64 as Real>::log10(negligible::<F>().into()))
}

/// The words a state stores are the output's size times a gain of the section, so a state is under
/// `floor` a few time constants after the output: the tail is asked at this many decibels under it.
const STATE_MARGIN: f64 = 40.0;

/// The ring of `section` ends at 0 by the tail it states for `floor` less [`STATE_MARGIN`], and not
/// long before it (the tail errs long, by under a half here).
fn check<S: Section>(name: &str, section: &S, floor: Db) {
    let Tail::Finite(tail) = section.tail(Db::new(floor.get() - STATE_MARGIN)) else {
        panic!("{name}: no finite tail");
    };
    let limit = tail.get();
    let n = landing(section, limit).unwrap_or_else(|| panic!("{name}: not at 0 in {limit} frames"));
    assert!(n * 2 >= limit, "{name}: at 0 in {n} of {limit} frames");
}

fn every_shape<F: Real>() {
    let rate = SampleRate::HZ_48000;
    for fc in [200.0, 1_000.0, 9_000.0] {
        let fc = Hz::new(fc);
        check(
            "tpt first order",
            &TptFirstOrder::<F>::lowpass(fc, rate).unwrap(),
            level::<F>(),
        );
        for q in [0.5, 2.0, 12.0] {
            let q = Q::new(q).unwrap();
            let svf = |design: Svf<F>| SvfCoefficients::from(design);
            let gain = Db::new(12.0);
            check(
                "second order",
                &SecondOrder::lowpass(fc, q, rate).unwrap(),
                // Its state is `f64` whatever `F` is.
                level::<f64>(),
            );
            let designs = [
                Svf::<F>::lowpass(fc, q, rate).unwrap(),
                Svf::<F>::highpass(fc, q, rate).unwrap(),
                Svf::<F>::bandpass(fc, q, rate).unwrap(),
                Svf::<F>::notch(fc, q, rate).unwrap(),
                Svf::<F>::allpass(fc, q, rate).unwrap(),
                Svf::<F>::peaking(fc, q, gain, rate).unwrap(),
                Svf::<F>::low_shelf(fc, q, -gain, rate).unwrap(),
                Svf::<F>::high_shelf(fc, q, gain, rate).unwrap(),
            ];
            for design in designs {
                check("svf", &svf(design), level::<F>());
            }
        }
        check(
            "first order lowpass",
            &FirstOrder::<F>::lowpass(fc, rate).unwrap(),
            flushed::<F>(),
        );
        check(
            "first order highpass",
            &FirstOrder::<F>::highpass(fc, rate).unwrap(),
            flushed::<F>(),
        );
        check(
            "first order all-pass",
            &FirstOrder::<F>::allpass(fc, rate).unwrap(),
            flushed::<F>(),
        );
        check(
            "first order dc blocker",
            &FirstOrder::<F>::dc_blocker(fc, rate).unwrap(),
            flushed::<F>(),
        );
        for gain in [-12.0, 12.0] {
            check(
                "first order low shelf",
                &FirstOrder::<F>::low_shelf(fc, Db::new(gain), rate).unwrap(),
                flushed::<F>(),
            );
            check(
                "first order high shelf",
                &FirstOrder::<F>::high_shelf(fc, Db::new(gain), rate).unwrap(),
                flushed::<F>(),
            );
        }
        check(
            "orthogonal all-pass",
            &OrthogonalAllPass::<F>::new(fc, rate).unwrap(),
            flushed::<F>(),
        );
    }
    let svf = |fc: f64| {
        SvfCoefficients::from(Svf::<F>::lowpass(Hz::new(fc), Q::BUTTERWORTH, rate).unwrap())
    };
    let series = Cascade::new([200.0, 800.0, 3_200.0].map(svf));
    let mut parallel = Parallel::<_, 4>::new();
    for fc in [200.0, 800.0, 3_200.0] {
        parallel.push(svf(fc)).unwrap();
    }
    check("series of svf", &series, level::<F>());
    check("parallel of svf", &parallel, level::<F>());
}

/// The ring of every section shape ends at exactly 0 in `f32` within its tail to the level and, for
/// the shapes no level takes to 0, to the smallest normal float.
#[test]
fn every_ring_ends_at_exactly_zero_in_f32() {
    every_shape::<f32>();
}

/// As in `f32`, at the levels of `f64`.
#[test]
fn every_ring_ends_at_exactly_zero_in_f64() {
    every_shape::<f64>();
}

/// A one-pole smoother toward 0 ends at 0: its steps stop at `MIN_POSITIVE / c` otherwise, and the
/// frames are those the decay `(1 - c)^n` takes to fall to the level, to a fifth.
fn one_pole_ends<F: Real>() {
    for c in [0.5, 0.1, 1e-2, 1e-3] {
        let pole = OnePole::<F>::from_coefficient(c);
        let frames = crate::ring(1.0 - c, level::<F>()).to_samples_ceil().get();
        let end = flush_denormals::with_no_denormals(|| {
            let mut state = OnePoleState::new(F::ONE);
            (1..=frames * 2).find(|_| {
                pole.step(&mut state, F::ZERO);
                state == OnePoleState::ZERO
            })
        })
        .unwrap_or_else(|| panic!("c {c}: not at 0"));
        assert!(
            end <= frames + 2 && end * 2 >= frames,
            "c {c}: {end} of {frames}"
        );
    }
}

#[test]
fn a_one_pole_toward_zero_ends_at_exactly_zero() {
    one_pole_ends::<f32>();
    one_pole_ends::<f64>();
}

/// A smoother whose target is not 0 is the one it was: it nears the target and stays.
#[test]
fn a_one_pole_toward_a_target_is_unchanged() {
    let pole = OnePole::<f32>::from_coefficient(0.01);
    let mut state = OnePoleState::new(0.0f32);
    flush_denormals::with_no_denormals(|| {
        for _ in 0..4_000 {
            pole.step(&mut state, 1e-30);
        }
        assert_eq!(state.get(), 1e-30);
        for _ in 0..4_000 {
            pole.step(&mut state, 0.5);
        }
    });
    assert!((state.get() - 0.5).abs() < 1e-6);
}
