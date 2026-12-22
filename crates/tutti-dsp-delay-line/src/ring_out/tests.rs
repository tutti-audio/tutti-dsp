use super::*;

/// A feedback comb of `delay` frames at `gain`, driven by an impulse: the last frame above the tail
/// floor, which is where the echo `k` of height `gain^k` last clears it.
fn last_echo_above_floor(delay: usize, gain: f64) -> usize {
    let floor = TAIL_FLOOR.to_amplitude().get();
    let mut k = 0usize;
    let mut level = 1.0;
    while level * gain > floor {
        level *= gain;
        k += 1;
    }
    k * delay
}

/// The figure is a ceiling on where an echo train last clears the floor, and for a loop of `d` frames
/// it is `(1 + ceil(ln floor / ln g))(d + 2)`.
#[test]
fn an_echo_train_covers_the_last_echo_above_the_floor() {
    for (delay, gain) in [(100, 0.5), (7, 0.9), (1_000, 0.99), (3, 0.1)] {
        let last = last_echo_above_floor(delay, gain);
        let figure = echo_train(delay, gain).get();
        assert!(figure > last, "{delay} at {gain}: {figure} <= {last}");
        let trips = (1e-3f64.ln() / gain.ln()).ceil();
        assert_eq!(
            figure,
            ((1.0 + trips) * (delay as f64 + 2.0)).ceil() as usize
        );
    }
}

/// A spread of 2 is `echo_train`, a longer one adds its frames to every trip, and a trip needs not be whole.
#[test]
fn the_spread_is_added_to_every_trip() {
    assert_eq!(echo_train_spread(100.0, 2, 0.5), echo_train(100, 0.5));
    // ceil(ln 0.001 / ln 0.5) = 10 trips after the first echo: 11 trips of 4.5 frames.
    assert_eq!(echo_train_spread(1.5, 3, 0.5).get(), 50);
    assert_eq!(echo_train_spread(1.5, 0, 0.5).get(), 17);
    // No feedback is the first echo alone.
    assert_eq!(echo_train_spread(240.0, 3, 0.0).get(), 243);
}

/// A gain of 1 or more never falls: the count saturates and is not wrapped to a short one.
#[test]
fn a_gain_that_does_not_fall_is_the_longest_figure() {
    assert!(echo_train(100, 1.0).get() > 1 << 40);
    assert!(echo_train_spread(100.0, 3, 1.5).get() > 1 << 40);
    assert!(echo_train_smooth(100.0, 1.0).get() > 1 << 40);
}

/// For a loop whose gain falls 60 dB in a fixed time whatever its trip, the figure is `(1 + c / t)(t + 2)`:
/// it rises with the trip past `sqrt(2 c)` (here 69 frames) and never exceeds the rounded one; the rounded one steps down somewhere in the scan, which is why
/// the smooth one exists.
#[test]
fn the_smooth_figure_rises_with_the_trip_where_the_rounded_one_is_not() {
    let (decay, rate) = (0.05, 48_000.0);
    let gain = |trip: f64| 10f64.powf(-3.0 * trip / (decay * rate));
    let (mut smooth_previous, mut rounded_previous) = (0, 0);
    let mut rounded_fell = false;
    for trip in 70..400usize {
        let g = gain(trip as f64);
        let smooth = echo_train_smooth(trip as f64, g).get();
        let rounded = echo_train(trip, g).get();
        assert!(smooth >= smooth_previous, "trip {trip}");
        assert!(smooth <= rounded, "trip {trip}");
        rounded_fell |= rounded < rounded_previous;
        (smooth_previous, rounded_previous) = (smooth, rounded);
    }
    assert!(rounded_fell);
}

/// To a floor, an echo train is `(1 + ceil(floor dB / gain dB))(trip + spread)`: the trips double with
/// a floor twice as deep, the floor of `TAIL_FLOOR` is `echo_train_spread`, and a floor at full
/// scale is the first echo alone.
#[test]
fn an_echo_train_to_a_floor_counts_the_trips_by_decibels() {
    for (gain, floor_db) in [(0.5, -120.0), (0.9, -90.0), (0.1, -45.0), (0.99, -30.0)] {
        let gain_db = 20.0 * gain.log10();
        let trips = (floor_db / gain_db).ceil();
        let want = ((1.0 + trips) * 102.0).ceil() as usize;
        assert_eq!(
            echo_train_to(100.0, 2, gain, Db::new(floor_db)).get(),
            want,
            "{gain} to {floor_db} dB"
        );
    }
    assert_eq!(
        echo_train_to(100.0, 2, 0.5, TAIL_FLOOR),
        echo_train_spread(100.0, 2, 0.5)
    );
    assert_eq!(echo_train_to(100.0, 2, 0.5, Db::new(0.0)).get(), 102);
    assert!(echo_train_to(100.0, 2, 1.0, Db::new(-120.0)).get() > 1 << 40);
}

/// An input of one sign adds every echo: the figure for an unsigned read is the trips after which the
/// echoes' sum `g^n / (1 - g)` is at the floor, and a gain of 0 or a floor of 0 dB is the first echo.
#[test]
fn the_input_figure_is_the_trips_to_the_floor_of_the_sum_of_the_echoes() {
    for (trip, gain) in [(100.0, 0.5), (7.0, 0.9), (1_000.0, 0.99), (3.0, 0.1)] {
        let trips = ((1e-3 * (1.0 - gain)).ln() / gain.ln()).ceil();
        let want = ((1.0 + trips) * (trip + 2.0)).ceil() as usize;
        assert_eq!(
            echo_train_to_input(trip, 2, 2, gain, TAIL_FLOOR).get(),
            want
        );
        // The sum of the echoes past the last one the figure keeps is under the floor, and one trip
        // fewer leaves it over.
        let past = |n: f64| gain.powf(n) / (1.0 - gain);
        assert!(past(trips) <= 1e-3 && past(trips - 1.0) > 1e-3, "{gain}");
    }
    assert_eq!(echo_train_to_input(100.0, 2, 2, 0.0, TAIL_FLOOR).get(), 102);
    assert_eq!(
        echo_train_to_input(100.0, 2, 2, 0.5, Db::new(0.0)).get(),
        102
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
/// A gain of 0 and a floor at 0 dB are the first echo alone whatever the read.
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
            Tail::Finite(Samples::new(103))
        );
    }
    // A read of non-negative weights keeps `g` a pass: bounded up to the loop's own limit.
    assert!(matches!(
        echo_train_to_input_moving(100.0, 3, 2, 0.99, TAIL_FLOOR),
        Tail::Finite(_)
    ));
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
