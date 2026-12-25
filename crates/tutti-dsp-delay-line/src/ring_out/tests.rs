use super::*;
use tutti_dsp_lti::TAIL_FLOOR;

/// An input of one sign adds every echo: the figure for an unsigned read is the trips after which the
/// echoes' sum `g^n / (1 - g)` is at the floor, each trip the loop and the read's spread, a floor twice as
/// deep takes twice the trips, and a gain of 0 is the first echo. A floor of 0 dB is counted as any
/// other: the echoes of a gain of one half add to twice the input's peak, so one trip is past it.
#[test]
fn the_input_figure_is_the_trips_to_the_floor_of_the_sum_of_the_echoes() {
    for (floor, level) in [(TAIL_FLOOR, 1e-3), (Db::new(-120.0), 1e-6)] {
        for (trip, spread, gain) in [
            (100.0, 2, 0.5),
            (7.0, 2, 0.9),
            (1_000.0, 2, 0.99),
            (3.0, 2, 0.1),
            (1.5, 3, 0.5),
            (240.0, 0, 0.7),
        ] {
            let trips = ((level * (1.0 - gain)).ln() / gain.ln()).ceil();
            let want = ((1.0 + trips) * (trip + spread as f64)).ceil() as usize;
            assert_eq!(
                echo_train_to_input(trip, spread, 2, gain, floor).get(),
                want
            );
            // The sum of the echoes past the last one the figure keeps is under the floor, and one trip
            // fewer leaves it over.
            let past = |n: f64| gain.powf(n) / (1.0 - gain);
            assert!(past(trips) <= level && past(trips - 1.0) > level, "{gain}");
        }
    }
    assert_eq!(echo_train_to_input(100.0, 2, 2, 0.0, TAIL_FLOOR).get(), 102);
    assert_eq!(
        echo_train_to_input(100.0, 2, 2, 0.5, Db::new(0.0)).get(),
        204
    );
    assert_eq!(
        echo_train_to_input(100.0, 2, 2, 1.0, TAIL_FLOOR).get(),
        usize::MAX
    );
}

/// A signed read keeps more of the peak than the gain: the moving figure of a read of `taps` frames is
/// the trips of `k (k g)^n / (1 - k g)` at the floor, `k` the most a pass keeps of the peak, and
/// a read of two taps is the same moving or not.
#[test]
fn a_signed_read_adds_the_trips_of_its_absolute_sum() {
    let (trip, gain) = (100.0, 0.7);
    for (taps, k) in [
        (3, 1.25),
        (4, 1.25),
        (5, 89.0 / 64.0),
        (6, 89.0 / 64.0),
        (7, 381.0 / 256.0),
        (8, 381.0 / 256.0),
    ] {
        let g = if k * gain < 1.0 { gain } else { 0.6 };
        let kept = k * g;
        let trips = ((1e-3 * (1.0 - kept) / k).ln() / kept.ln()).ceil();
        let want = ((1.0 + trips) * (trip + 3.0)).ceil() as usize;
        assert_eq!(
            echo_train_to_input_moving(trip, 3, taps, g, TAIL_FLOOR),
            Tail::Finite(Samples::new(want)),
            "{taps} taps"
        );
        // The sum the figure leaves is under the floor, and one trip fewer leaves it over.
        let past = |n: f64| k * kept.powf(n) / (1.0 - kept);
        assert!(
            past(trips) <= 1e-3 && past(trips - 1.0) > 1e-3,
            "{taps} taps"
        );
        assert!(
            Samples::new(want) > echo_train_to_input(trip, 3, 2, g, TAIL_FLOOR),
            "{taps} taps"
        );
    }
    assert_eq!(
        echo_train_to_input_moving(trip, 2, 2, gain, TAIL_FLOOR),
        Tail::Finite(echo_train_to_input(trip, 2, 2, gain, TAIL_FLOOR))
    );
    // At rest the energy bounds the sum by the square root of the passes' span: more than the unsigned
    // figure.
    assert!(
        echo_train_to_input(trip, 3, 4, gain, TAIL_FLOOR)
            > echo_train_to_input(trip, 3, 2, gain, TAIL_FLOOR)
    );
}

/// Where a pass of a moving signed read may keep all of the peak (`k g` of 1 or more) no figure is
/// proven: the answer is unknown, at the gain `1 / k` exactly and above (up to 1, where the ring never
/// fades and it is unbounded), and finite just under it.
/// A gain of 0 is the first echo alone whatever the read; a floor at 0 dB does not make a figure
/// where none is proven.
#[test]
fn a_moving_signed_read_where_a_pass_may_keep_it_all_has_an_unknown_figure() {
    for (taps, k) in [(3, 1.25), (4, 1.25), (5, 1.390_625), (8, 1.488_281_25)] {
        let edge = 1.0 / k;
        for floor in [TAIL_FLOOR, Db::new(-120.0)] {
            assert_eq!(
                echo_train_to_input_moving(100.0, 3, taps, edge, floor),
                Tail::Unknown,
                "{taps} taps"
            );
            assert_eq!(
                echo_train_to_input_moving(100.0, 3, taps, 0.99, floor),
                Tail::Unknown
            );
            assert_eq!(
                echo_train_to_input_moving(100.0, 3, taps, 1.0, floor),
                Tail::Unbounded
            );
            assert!(matches!(
                echo_train_to_input_moving(100.0, 3, taps, edge - 1e-3, floor),
                Tail::Finite(_)
            ));
        }
        assert_eq!(
            echo_train_to_input_moving(100.0, 3, taps, 0.0, TAIL_FLOOR),
            Tail::Finite(Samples::new(103))
        );
        assert_eq!(
            echo_train_to_input_moving(100.0, 3, taps, 0.99, Db::new(0.0)),
            Tail::Unknown
        );
    }
    // A read of non-negative weights keeps `g` a pass: bounded up to the loop's own limit.
    assert!(matches!(
        echo_train_to_input_moving(100.0, 3, 2, 0.99, TAIL_FLOOR),
        Tail::Finite(_)
    ));
}

/// At a floor of 0 dB and above the loop can still output many times its input's peak: a full-scale
/// step through a gain of 0.99 reads 100 times it. Every figure (at rest, moving, damped) covers
/// the step's ring-out to such a floor.
#[test]
fn a_floor_of_0_db_and_above_still_counts_the_echoes() {
    for floor in [Db::new(0.0), Db::new(20.0)] {
        let level = floor.to_amplitude().get();
        for taps in [1usize, 2, 4] {
            let n = echoes_to_input(0.99, taps, floor);
            assert!(
                0.99f64.powf(n) / 0.01 <= level,
                "{taps} taps {floor:?}: {n}"
            );
        }
        let Tail::Finite(moving) = echo_train_to_input_moving(100.0, 3, 4, 0.7, floor) else {
            panic!("finite");
        };
        let kept = 1.25 * 0.7f64;
        let trips = (moving.get() / 103) as f64 - 1.0;
        assert!(1.25 * kept.powf(trips) / (1.0 - kept) <= level, "{floor:?}");
        for pole in [0.0, 0.9] {
            let figure = echo_train_damped(1.0, 0.99, pole, floor).unwrap().get();
            let mut comb = crate::CombFilter::<f64>::new(
                crate::CombForm::Feedback,
                core::num::NonZeroUsize::MIN,
                tutti_units::Bipolar::new(0.99).unwrap(),
            );
            comb.retarget_damping(tutti_dsp_section::OnePole::from_coefficient(1.0 - pole));
            let mut step = vec![1.0f64; 20_000];
            step.resize(20_000 + figure + 1_000, 0.0);
            comb.process(&mut step);
            let most = step[20_000 + figure..]
                .iter()
                .fold(0.0f64, |m, y| m.max(y.abs()));
            assert!(most <= level, "pole {pole} {floor:?}: {most} past {figure}");
        }
    }
}

/// The figure of the echoes that sum to `scale g^n` is the first echo and the least `n` where that is at
/// the floor: `(1 + n)(trip + spread)`, and with `scale` of `1 / (1 - g)` it is the figure for the
/// echoes of a feedback comb.
#[test]
fn a_scaled_remainder_is_the_trips_to_the_floor_of_its_sum() {
    for (trip, gain, scale) in [(100.0, 0.5, 1.5), (7.0, 0.9, 1.9), (3.0, 0.1, 1.1)] {
        let n = (1e-3f64 / scale).ln() / gain.ln();
        let want = ((1.0 + n.ceil()) * (trip + 2.0)).ceil() as usize;
        assert_eq!(
            echo_train_scaled(trip, 2, gain, scale, TAIL_FLOOR).get(),
            want
        );
        assert_eq!(
            echo_train_scaled(trip, 2, -gain, scale, TAIL_FLOOR).get(),
            want
        );
        let past = |n: f64| scale * gain.powf(n);
        assert!(past(n.ceil()) <= 1e-3 && past(n.ceil() - 1.0) > 1e-3);
    }
    for gain in [0.3, 0.9] {
        assert_eq!(
            echo_train_scaled(50.0, 2, gain, 1.0 / (1.0 - gain), TAIL_FLOOR),
            echo_train_to_input(50.0, 2, 1, gain, TAIL_FLOOR)
        );
    }
    assert_eq!(echo_train_scaled(100.0, 2, 0.0, 1.0, TAIL_FLOOR).get(), 102);
    assert_eq!(
        echo_train_scaled(100.0, 2, 1.0, 1.0, TAIL_FLOOR).get(),
        usize::MAX
    );
}

/// The trips of a read at rest are the least count whose bound on the echoes past it is at the floor,
/// found from the unsigned figure's count up: never fewer than it.
#[test]
fn the_figure_of_a_read_at_rest_is_the_least_count_at_the_floor() {
    for taps in [3usize, 4, 6, 8] {
        for gain in [0.1, 0.5, 0.9, 0.99] {
            for floor in [TAIL_FLOOR, Db::new(-120.0), Db::new(-20.0)] {
                let level = floor.to_amplitude().get();
                let n = echoes_to_input(gain, taps, floor) as usize;
                let plain = ring_summed(gain, floor).to_samples_ceil().get();
                assert!(echo_sum(gain, taps, n) <= level, "{taps} taps at {gain}");
                assert!(n == plain || echo_sum(gain, taps, n - 1) > level);
                assert!(n >= plain);
            }
        }
    }
}

/// The damped comb's figure is the plain one at no damping, longer with it, unknown where the gain never
/// falls, and covers the response's absolute sum past it: the sum of the first `delay * 400` frames of the
/// response of a comb with a one-pole of pole `p` is read from the frames the figure leaves.
#[test]
fn the_damped_figure_is_the_chernoff_bound_of_the_smeared_echoes() {
    assert_eq!(
        echo_train_damped(20.0, 0.5, 0.0, TAIL_FLOOR),
        Some(echo_train_to_input(20.0, 2, 1, 0.5, TAIL_FLOOR))
    );
    assert_eq!(echo_train_damped(20.0, 1.0, 0.5, TAIL_FLOOR), None);
    assert_eq!(echo_train_damped(20.0, 0.5, 1.0, TAIL_FLOOR), None);
    assert_eq!(
        echo_train_damped(20.0, 0.0, 0.5, TAIL_FLOOR),
        Some(Samples::new(22))
    );
    for (delay, gain, pole) in [(1usize, 0.9, 0.95), (20, 0.99, 0.99), (5, 0.5, 0.5)] {
        let figure = echo_train_damped(delay as f64, gain, pole, TAIL_FLOOR)
            .unwrap()
            .get();
        // The response of the comb itself, long enough that what is past it is under 1e-9.
        let mut comb = crate::CombFilter::<f64>::new(
            crate::CombForm::Feedback,
            core::num::NonZeroUsize::new(delay).unwrap(),
            tutti_units::Bipolar::new(gain).unwrap(),
        );
        comb.retarget_damping(tutti_dsp_section::OnePole::from_coefficient(1.0 - pole));
        let mut h = vec![0.0f64; 3 * figure + 1_000];
        h[0] = 1.0;
        comb.process(&mut h);
        let past: f64 = h[figure + 1..].iter().sum();
        assert!(past <= 1e-3, "{delay} {gain} {pole}: {past} past {figure}");
        // And the figure is not absurd: the sum is over a tenth of the floor at a third of it.
        let third: f64 = h[figure / 3 + 1..].iter().sum();
        assert!(third > 1e-4, "{delay} {gain} {pole}: {third}");
    }
}

/// The limited loop's figure is finite at every gain under 1 for every read. Up to the gain where
/// the limit can act (`3 / (4 w - 1)`, 0.75 for a cubic read) it is the plain loop's: the resting
/// figure for a delay that stays, the moving one for a delay that moves. Past it a pass keeps at most
/// `(3 + g) / 4` and takes the trip, its spread and 1288 frames, whether the delay moves or not.
#[test]
fn a_limited_loop_has_a_figure_at_every_gain_under_one() {
    let at = |taps, gain, moving, floor| {
        echo_train_to_input_limited(100.0, 3, taps, gain, moving, floor)
    };
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        assert_eq!(
            at(4, 0.75, false, floor),
            Tail::Finite(echo_train_to_input(100.0, 3, 4, 0.75, floor))
        );
        assert_eq!(
            at(4, 0.75, true, floor),
            echo_train_to_input_moving(100.0, 3, 4, 0.75, floor)
        );
        for moving in [false, true] {
            assert_eq!(
                at(2, 0.99, moving, floor),
                Tail::Finite(echo_train_to_input(100.0, 3, 2, 0.99, floor))
            );
            for (taps, w) in [(3, 1.25), (4, 1.25), (8, 1.488_281_25)] {
                for gain in [0.76, 0.9, 0.99] {
                    // The least `n` with `w p^n / (1 - p)` at the floor.
                    let p: f64 = (3.0 + gain) / 4.0;
                    let level = floor.to_amplitude().get();
                    let n = (0..).find(|&n| w * p.powi(n) / (1.0 - p) <= level).unwrap() as usize;
                    assert_eq!(
                        at(taps, gain, moving, floor),
                        Tail::Finite(Samples::new((n + 1) * (100 + 3 + 1_288))),
                        "{taps} {gain}"
                    );
                }
                assert_eq!(at(taps, 1.0, moving, floor), Tail::Unbounded);
            }
        }
    }
}
