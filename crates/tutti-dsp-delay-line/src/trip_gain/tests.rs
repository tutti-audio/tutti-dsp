use super::*;

/// After `t60 / trip` trips the amplitude is 60 dB down: `gain^(t60 / trip) = 10^-3`.
#[test]
fn the_gain_falls_60_db_in_the_decay_time() {
    for (trip, t60) in [
        (0.01, 1.0),
        (0.0233, 2.4),
        (1.0, 1.0),
        (0.5, 0.05),
        (0.001, 10.0),
    ] {
        let gain = loop_gain(Seconds::new(trip), Some(Seconds::new(t60))).get();
        let after = gain.powf(t60 / trip);
        assert!((after - 1e-3).abs() < 1e-12, "{trip} in {t60}: {after}");
        // A trip of exactly the T60 keeps one thousandth.
        let one = loop_gain(Seconds::new(t60), Some(Seconds::new(t60))).get();
        assert!((one - 1e-3).abs() < 1e-12);
    }
}

/// A loop that does not lose anything, and one that loses everything.
#[test]
fn the_edges_are_a_loop_that_never_decays_and_one_that_does_not_ring() {
    let one = Seconds::new(1.0);
    // No decay time limit (`None`) is the longest gain, for any trip that is a time.
    assert_eq!(loop_gain(one, None), PerTripDecay::LONGEST);
    assert_eq!(loop_gain(Seconds::ZERO, None), PerTripDecay::LONGEST);
    assert_eq!(loop_gain(Seconds::ZERO, Some(one)), PerTripDecay::LONGEST);
    // A decay time is finite: infinity is not one, and is `None`'s to say.
    for bad in [0.0, -1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(
            loop_gain(one, Some(Seconds::new(bad))),
            PerTripDecay::SILENT,
            "T60 {bad}"
        );
    }
    for bad in [-0.5, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(
            loop_gain(Seconds::new(bad), Some(one)),
            PerTripDecay::SILENT,
            "trip {bad}"
        );
        // A trip that is not a time rings nothing even when the decay has no limit.
        assert_eq!(
            loop_gain(Seconds::new(bad), None),
            PerTripDecay::SILENT,
            "trip {bad}, no limit"
        );
    }
}

/// A longer decay time keeps more of the level on a trip.
#[test]
fn the_gain_rises_with_the_decay_time_and_falls_with_the_trip() {
    let gain = |trip: f64, t60: f64| loop_gain(Seconds::new(trip), Some(Seconds::new(t60))).get();
    assert!(gain(0.01, 2.0) > gain(0.01, 1.0));
    assert!(gain(0.02, 1.0) < gain(0.01, 1.0));
    assert!(gain(0.01, 1.0) < 1.0);
}
