use super::*;

#[test]
fn cross_coupled_feedback_is_bounded_as_a_pair() {
    // The bug a per-value range cannot catch: two coefficients that feed
    // the SAME recirculation, each individually legal, summing to 1.98.
    let (d, c) = stable_pair(Feedback::MAX_STABLE, Feedback::MAX_STABLE);
    assert!(
        d.get() + c.get() <= Feedback::MAX_STABLE.get() * (1.0 + 4.0 * f64::EPSILON),
        "combined feedback {} still runs away",
        d.get() + c.get()
    );
    // Scaled together, so the balance between them survives.
    assert!((d.get() - c.get()).abs() < 1e-15);

    // A pair that is already stable passes through untouched.
    let (d, c) = stable_pair(Feedback::new(0.5).unwrap(), Feedback::new(0.2).unwrap());
    assert_eq!(
        (d, c),
        (Feedback::new(0.5).unwrap(), Feedback::new(0.2).unwrap())
    );

    // Ratio preserved when scaling is needed.
    let (d, c) = stable_pair(Feedback::new(0.8).unwrap(), Feedback::new(0.4).unwrap());
    assert!((d.get() / c.get() - 2.0).abs() < 1e-15);
}

/// `stable_pair` scales a too-large pair down together, keeping its ratio:
/// `0.99 · x / (d + c)` per coefficient, so the sum is the bound.
#[test]
fn stable_pair_keeps_the_ratio() {
    // 1e-15 absolute: a few f64 ulps at these magnitudes.
    let near = |got: (Feedback, Feedback), want: (f64, f64)| {
        assert!(
            (got.0.get() - want.0).abs() < 1e-15 && (got.1.get() - want.1).abs() < 1e-15,
            "got {got:?}, want {want:?}"
        );
    };
    let pair = |d, c| stable_pair(Feedback::new(d).unwrap(), Feedback::new(c).unwrap());
    // Under the bound: untouched, and exactly so.
    assert_eq!(
        pair(0.5, 0.25),
        (Feedback::new(0.5).unwrap(), Feedback::new(0.25).unwrap())
    );
    // The ratio is kept: 0.99 · 0.9 / 1.8 each.
    near(pair(0.9, 0.9), (0.495, 0.495));
    // 0.99 · 0.9 / 1.35 and 0.99 · 0.45 / 1.35.
    near(pair(0.9, 0.45), (0.66, 0.33));
    // One coefficient at the bound and the other none: nothing to scale.
    assert_eq!(pair(0.99, 0.0), (Feedback::MAX_STABLE, Feedback::NEUTRAL));
}
