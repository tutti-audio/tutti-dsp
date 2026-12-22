use super::*;

/// The ratio of an oracle's table row: the row's ratio of infinity is the curve with no limit,
/// `None`.
fn limit(ratio: f64) -> Option<CompressionRatio> {
    ratio
        .is_finite()
        .then(|| CompressionRatio::new(ratio).unwrap())
}

fn compressor(threshold: f64, ratio: f64, knee: f64) -> CompressorCurve {
    CompressorCurve::new(Db::new(threshold), limit(ratio), Db::new(knee)).unwrap()
}

/// The output level of a compressor's static curve for the input level `x` (dB), threshold `t`,
/// ratio `r` and knee `w > 0`, written from its definition and not taken from the code.
///
/// Derivation. Three pieces: the line `y = x` under the knee, the line `y = t + (x - t) / r` over it,
/// and between them, over `t - w/2 <= x <= t + w/2`, a quadratic. The quadratic is fixed by three
/// conditions: it meets the first line at `x0 = t - w/2` with slope 1; its second derivative is
/// constant, and its slope falls from 1 at `x0` to `1/r` at `x0 + w` (the second line's slope), so
/// that constant is `(1/r - 1) / w`. Integrating twice from `y(x0) = x0`, `y'(x0) = 1`:
/// `y = x + (1/r - 1) (x - x0)^2 / (2 w)`. Check at the upper edge `x = x0 + w = t + w/2`:
/// `y = t + w/2 + (1/r - 1) w / 2 = t + w / (2r)`, which is the second line there,
/// `t + (w/2) / r`. So the curve is continuous, and so is its slope, at both edges.
fn knee_curve(x: f64, t: f64, r: f64, w: f64) -> f64 {
    let x0 = t - w / 2.0;
    if x < x0 {
        x
    } else if x <= x0 + w {
        x + (1.0 / r - 1.0) * (x - x0).powi(2) / (2.0 * w)
    } else {
        t + (x - t) / r
    }
}

/// The output level of the curve is the defined piecewise function at every input level, for hard
/// and soft knees and ratios from 1.5 to no limit (`None`).
#[test]
fn the_output_level_is_the_static_curve() {
    for (t, r, w) in [
        (-20.0, 4.0, 0.0),
        (-20.0, 4.0, 6.0),
        (-12.0, 1.5, 10.0),
        (-40.0, 20.0, 12.0),
        (-6.0, f64::INFINITY, 4.0),
        (0.0, 2.0, 24.0),
    ] {
        let curve = compressor(t, r, w);
        for step in -1_000..=200 {
            let x = f64::from(step) * 0.1;
            let want = if w == 0.0 && x < t {
                x
            } else if w == 0.0 {
                t + (x - t) / r
            } else {
                knee_curve(x, t, r, w)
            };
            let got = curve.output(Db::new(x)).get();
            assert!(
                (got - want).abs() < 1e-9,
                "T {t} R {r} W {w} x {x}: {got} against {want}"
            );
        }
    }
}

/// The figures a reader can check by hand: 12 dB over a -20 dB threshold at 4:1 comes out 3 dB
/// over, so it is reduced by 9 dB; the middle of a 6 dB knee is reduced by `(1 - 1/R) (W/2)^2 /
/// (2 W)`; the knee's edges join the straight pieces.
#[test]
fn the_curve_has_the_values_worked_by_hand() {
    let hard = compressor(-20.0, 4.0, 0.0);
    assert_eq!(hard.reduction(Db::new(-8.0)), Db::new(9.0));
    assert_eq!(hard.reduction(Db::new(-20.0)), Db::new(0.0));
    assert_eq!(hard.reduction(Db::new(-60.0)), Db::new(0.0));
    let soft = compressor(-20.0, 4.0, 6.0);
    assert!((soft.reduction(Db::new(-20.0)).get() - 0.75 * 9.0 / 12.0).abs() < 1e-12);
    assert_eq!(soft.reduction(Db::new(-23.0)), Db::new(0.0));
    assert!((soft.reduction(Db::new(-17.0)).get() - 0.75 * 3.0).abs() < 1e-12);
}

/// The reduction never decreases as the level rises, and the knee is continuous: a step of a
/// thousandth of a dB moves the reduction by at most the slope times that.
#[test]
fn the_reduction_rises_continuously_with_the_level() {
    let curve = compressor(-18.0, 8.0, 9.0);
    let mut last = curve.reduction(Db::new(-100.0)).get();
    for step in -9_999..=3_000 {
        let x = f64::from(step) * 0.01;
        let now = curve.reduction(Db::new(x)).get();
        assert!(now >= last, "{x}");
        assert!(now - last <= 0.875 * 0.01 + 1e-12, "{x}");
        last = now;
    }
}

/// A ratio of 1 compresses nothing, a knee of 0 is hard, and a ratio of `None` is a limiter: the
/// output stops at the threshold.
#[test]
fn the_edges_of_the_ratio_and_the_knee() {
    let none = compressor(-20.0, 1.0, 10.0);
    assert_eq!(none.reduction(Db::new(0.0)), Db::new(0.0));
    let wall = compressor(-20.0, f64::INFINITY, 0.0);
    assert_eq!(wall.output(Db::new(0.0)), Db::new(-20.0));
}

/// Controls that cannot make a curve are refused by name.
#[test]
fn a_curve_refuses_a_wide_knee_and_what_is_not_a_number() {
    let compressor_curve = |t: f64, r: f64, w: f64| {
        CompressorCurve::new(
            Db::new(t),
            Some(CompressionRatio::new(r).unwrap()),
            Db::new(w),
        )
    };
    assert!(matches!(
        compressor_curve(-20.0, 2.0, -1.0),
        Err(ControlsError::OutOfRange {
            control: "knee",
            ..
        })
    ));
    assert!(matches!(
        compressor_curve(-20.0, 2.0, 401.0),
        Err(ControlsError::OutOfRange {
            control: "knee",
            ..
        })
    ));
    assert!(matches!(
        compressor_curve(f64::NAN, 2.0, 0.0),
        Err(ControlsError::NotFinite {
            control: "threshold",
            ..
        })
    ));
    assert!(matches!(
        compressor_curve(-20.0, 2.0, f64::INFINITY),
        Err(ControlsError::NotFinite {
            control: "knee",
            ..
        })
    ));
}

/// The upward curve is the reduction curve mirrored about the threshold.
#[test]
fn the_upward_lift_mirrors_the_reduction_about_the_threshold() {
    for under in [0.0, 1.0, 6.0, 30.0] {
        let lift = upward_gain_lift(-20.0 - under, -20.0, 4.0, 6.0);
        let reduction = gain_reduction(-20.0 + under, -20.0, 4.0, 6.0);
        assert_eq!(lift, reduction);
    }
    assert_eq!(upward_gain_lift(-60.0, -20.0, 1.0, 6.0), 0.0);
}

/// A limiter's curve: a peak over the threshold is brought to the ceiling and one under it is moved
/// by the drive `ceiling - threshold`, so the curve is continuous at the threshold.
#[test]
fn a_limiter_curve_brings_a_peak_to_the_ceiling() {
    let curve = LimiterCurve::new(Db::new(-6.0), Db::new(-1.0)).unwrap();
    let ceiling = Db::new(-1.0).to_amplitude().get();
    for peak in [0.6, 1.0, 4.0, 1.0e6] {
        let out = curve.gain(Amplitude::new(peak).unwrap()).get() * peak;
        assert!(
            (out - ceiling).abs() < 1e-12 * ceiling.max(1.0),
            "{peak}: {out}"
        );
    }
    let drive = Db::new(5.0).to_amplitude().get();
    let under = Db::new(-30.0).to_amplitude().get();
    assert!((curve.gain(Amplitude::new(under).unwrap()).get() - drive).abs() < 1e-12);
    let at = Db::new(-6.0).to_amplitude().get();
    let just_over = curve.gain(Amplitude::new(at * 1.000_000_1).unwrap()).get();
    assert!((just_over - drive).abs() < 1e-6);
}

/// The clamped figures keep every gain finite in `f32`, even for a threshold far under the floor, and
/// the output of a peak under the threshold is never raised past the ceiling.
#[test]
fn the_clamped_figures_keep_the_gain_finite_and_under_the_ceiling() {
    for threshold in [-1.0e300, -1.0e9, -800.0, -400.0, -144.0] {
        let curve = LimiterCurve::clamped(Db::new(threshold), Db::new(0.0)).in_float::<f32>();
        for peak in [0.0f32, f32::MIN_POSITIVE, 1.0e-30, 1.0, 1.0e30, f32::MAX] {
            let gain = curve.gain(peak);
            assert!(
                gain.is_finite() && gain >= 0.0,
                "{threshold} {peak}: {gain}"
            );
            assert!(
                gain * peak <= 1.0 + 1e-6,
                "{threshold} {peak}: {}",
                gain * peak
            );
        }
    }
    for far in [-1.0e300, -401.0, 401.0, 1.0e300] {
        assert!(matches!(
            LimiterCurve::new(Db::new(far), Db::UNITY),
            Err(ControlsError::OutOfRange {
                control: "threshold",
                ..
            })
        ));
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            LimiterCurve::new(Db::new(bad), Db::UNITY),
            Err(ControlsError::NotFinite {
                control: "threshold",
                ..
            })
        ));
        assert!(matches!(
            LimiterCurve::new(Db::UNITY, Db::new(bad)),
            Err(ControlsError::NotFinite {
                control: "ceiling",
                ..
            })
        ));
    }
}

/// The widest range a curve takes: the shape tests below are of curves that lift as far as their
/// line goes.
const WIDEST: Db = Db::new(400.0);

fn upward_compressor(threshold: f64, ratio: f64, knee: f64) -> UpwardCompressorCurve {
    UpwardCompressorCurve::new(Db::new(threshold), limit(ratio), Db::new(knee), WIDEST).unwrap()
}

fn upward_expander(threshold: f64, ratio: f64, knee: f64) -> UpwardExpanderCurve {
    UpwardExpanderCurve::new(
        Db::new(threshold),
        CompressionRatio::new(ratio).unwrap(),
        Db::new(knee),
        WIDEST,
    )
    .unwrap()
}

/// **The upward compressor's curve is the compressor's turned half a turn about `(T, T)`.** For a
/// hard and a soft knee and ratios from 1.5 to infinity, the output at every input level is
/// `2 T - y(2 T - x)` with `y` the downward curve written from its definition (`knee_curve`).
#[test]
fn the_upward_compressor_is_the_downward_curve_turned_about_the_threshold() {
    for (t, r, w) in [
        (-40.0, 2.0, 0.0),
        (-40.0, 4.0, 10.0),
        (-20.0, 1.5, 6.0),
        (-30.0, 20.0, 12.0),
        (-6.0, f64::INFINITY, 4.0),
    ] {
        let curve = upward_compressor(t, r, w);
        for step in -1_000..=200 {
            let x = f64::from(step) * 0.1;
            let u = 2.0 * t - x;
            let down = if w == 0.0 && u < t {
                u
            } else if w == 0.0 {
                t + (u - t) / r
            } else {
                knee_curve(u, t, r, w)
            };
            let want = 2.0 * t - down;
            let got = curve.output(Db::new(x)).get();
            assert!(
                (got - want).abs() < 1e-9,
                "T {t} R {r} W {w} x {x}: {got} against {want}"
            );
        }
    }
}

/// Figures a reader can check by hand. At 2:1 under -40 dB with a hard knee, a signal 20 dB under
/// comes out 10 dB under (lifted 10), 40 dB under comes out 20 under (lifted 20), and the threshold
/// and everything over it are unchanged; at 4:1 the same 20 dB under is lifted 15. A 10 dB knee at
/// 2:1: the lift at the threshold is `(1 - 1/2) (W/2)^2 / 2W = 0.625`, at the knee's lower edge,
/// 5 dB under, it is `0.5 * 5 = 2.5`, and at its upper edge, 5 dB over, it is 0.
#[test]
fn the_upward_compressor_has_the_values_worked_by_hand() {
    let hard = upward_compressor(-40.0, 2.0, 0.0);
    assert_eq!(hard.output(Db::new(-60.0)), Db::new(-50.0));
    assert_eq!(hard.lift(Db::new(-60.0)), Db::new(10.0));
    assert_eq!(hard.lift(Db::new(-80.0)), Db::new(20.0));
    assert_eq!(hard.lift(Db::new(-40.0)), Db::new(0.0));
    assert_eq!(hard.output(Db::new(-10.0)), Db::new(-10.0));
    assert_eq!(
        upward_compressor(-40.0, 4.0, 0.0).lift(Db::new(-60.0)),
        Db::new(15.0)
    );
    let soft = upward_compressor(-40.0, 2.0, 10.0);
    assert!((soft.lift(Db::new(-40.0)).get() - 0.625).abs() < 1e-12);
    assert!((soft.lift(Db::new(-45.0)).get() - 2.5).abs() < 1e-12);
    assert_eq!(soft.lift(Db::new(-35.0)), Db::new(0.0));
    // A ratio of `None` lifts every level under the threshold to it.
    let wall = upward_compressor(-40.0, f64::INFINITY, 0.0);
    assert_eq!(wall.output(Db::new(-90.0)), Db::new(-40.0));
}

/// The upward compressor's lift never falls as the level falls, and its output never falls as the
/// level rises (so it never reverses an order of levels).
#[test]
fn the_upward_compressor_lifts_more_the_lower_the_level_and_keeps_the_order() {
    let curve = upward_compressor(-30.0, 3.0, 8.0);
    let mut last_lift = 0.0;
    let mut last_out = f64::NEG_INFINITY;
    for step in 0..2_000 {
        let x = 20.0 - f64::from(step) * 0.1; // falling
        let lift = curve.lift(Db::new(x)).get();
        assert!(lift >= last_lift - 1e-12, "{x}");
        last_lift = lift;
        let out = curve.output(Db::new(x)).get();
        assert!(
            last_out == f64::NEG_INFINITY || out <= last_out + 1e-12,
            "{x}"
        );
        last_out = out;
    }
}

/// **The upward expander's curve** is `x` under the knee, `T + R (x - T)` over it and the quadratic
/// between, written from its definition: the quadratic leaves `y = x` at `x0 = T - W/2` with slope 1
/// and its slope rises to `R` over the width `W`, so `y'' = (R - 1) / W` and
/// `y = x + (R - 1) (x - x0)^2 / 2W`; at the upper edge that is `T + R W / 2`, the line there.
#[test]
fn the_upward_expander_is_its_defined_curve() {
    for (t, r, w) in [
        (-30.0, 2.0, 0.0),
        (-30.0, 3.0, 10.0),
        (-20.0, 1.5, 6.0),
        (-40.0, 8.0, 12.0),
    ] {
        let curve = upward_expander(t, r, w);
        for step in -1_000..=200 {
            let x = f64::from(step) * 0.1;
            let want = if w == 0.0 {
                if x < t { x } else { t + r * (x - t) }
            } else {
                let x0 = t - w / 2.0;
                if x < x0 {
                    x
                } else if x <= x0 + w {
                    x + (r - 1.0) * (x - x0).powi(2) / (2.0 * w)
                } else {
                    t + r * (x - t)
                }
            };
            // The curve's range is the widest, 400 dB, where the line lifts further.
            let want = x + (want - x).min(WIDEST.get());
            let got = curve.output(Db::new(x)).get();
            assert!(
                (got - want).abs() < 1e-9,
                "T {t} R {r} W {w} x {x}: {got} against {want}"
            );
        }
    }
}

/// Figures by hand: at 2:1 over -30 dB with a hard knee a signal 10 dB over comes out 20 over
/// (lifted 10), 20 over comes out 40 over (lifted 20), and everything under the threshold is
/// unchanged; at 3:1 the 10 dB over is lifted 20. A 10 dB knee at 3:1: the lift at the threshold is
/// `(3 - 1) (W/2)^2 / 2W = 2.5` and at the knee's upper edge, 5 dB over, it is `2 * 5 = 10`.
#[test]
fn the_upward_expander_has_the_values_worked_by_hand() {
    let hard = upward_expander(-30.0, 2.0, 0.0);
    assert_eq!(hard.output(Db::new(-20.0)), Db::new(-10.0));
    assert_eq!(hard.lift(Db::new(-20.0)), Db::new(10.0));
    assert_eq!(hard.lift(Db::new(-10.0)), Db::new(20.0));
    assert_eq!(hard.lift(Db::new(-30.0)), Db::new(0.0));
    assert_eq!(hard.output(Db::new(-60.0)), Db::new(-60.0));
    assert_eq!(
        upward_expander(-30.0, 3.0, 0.0).lift(Db::new(-20.0)),
        Db::new(20.0)
    );
    let soft = upward_expander(-30.0, 3.0, 10.0);
    assert!((soft.lift(Db::new(-30.0)).get() - 2.5).abs() < 1e-12);
    assert!((soft.lift(Db::new(-25.0)).get() - 10.0).abs() < 1e-12);
    assert_eq!(soft.lift(Db::new(-35.0)), Db::new(0.0));
}

/// A ratio of 1 lifts nothing in either, and a level that is not finite is left as it is.
#[test]
fn a_unit_ratio_lifts_nothing_and_a_level_that_is_not_finite_is_left_alone() {
    for x in [-90.0, -40.0, -10.0, 12.0] {
        assert_eq!(
            upward_compressor(-30.0, 1.0, 6.0).lift(Db::new(x)),
            Db::new(0.0)
        );
        assert_eq!(
            upward_expander(-30.0, 1.0, 6.0).lift(Db::new(x)),
            Db::new(0.0)
        );
    }
    for x in [f64::NEG_INFINITY, f64::INFINITY] {
        for out in [
            upward_compressor(-30.0, 4.0, 0.0).output(Db::new(x)),
            upward_expander(-30.0, 4.0, 0.0).output(Db::new(x)),
            upward_expander(-30.0, 1.0, 0.0).output(Db::new(x)),
        ] {
            assert_eq!(out, Db::new(x));
        }
    }
}

/// The controls of the curves are refused by name where they cannot make one: a knee outside 0 to
/// 400 dB and what is not a number. A ratio under 1, NaN or infinite is unwritable: a
/// `CompressionRatio` is finite from 1, which `tutti-units`' range contract for it covers.
#[test]
fn the_upward_curves_refuse_what_cannot_make_a_curve() {
    let compressor = |t: f64, r: f64, w: f64| {
        UpwardCompressorCurve::new(
            Db::new(t),
            Some(CompressionRatio::new(r).unwrap()),
            Db::new(w),
            WIDEST,
        )
        .map(|_| ())
    };
    let expander = |t: f64, r: f64, w: f64| {
        UpwardExpanderCurve::new(
            Db::new(t),
            CompressionRatio::new(r).unwrap(),
            Db::new(w),
            WIDEST,
        )
        .map(|_| ())
    };
    assert!(UpwardCompressorCurve::new(Db::new(-20.0), None, Db::new(0.0), WIDEST).is_ok());
    for curve_from in [compressor, expander] {
        assert!(matches!(
            curve_from(-20.0, 2.0, 401.0),
            Err(ControlsError::OutOfRange {
                control: "knee",
                ..
            })
        ));
        assert!(matches!(
            curve_from(f64::NAN, 2.0, 0.0),
            Err(ControlsError::NotFinite {
                control: "threshold",
                ..
            })
        ));
    }
}

/// **The range caps the lift.** An upward compressor at 4:1 under -40 dB lifts `0.75 (T - x)`, and a
/// range of 12 dB holds it there from 16 dB under the threshold; an upward expander at 3:1 over -30 dB
/// lifts `2 (x - T)` and the same range holds it from 6 dB over. Under the range the curve is the
/// uncapped one, bit for bit, and the output is the input plus the capped lift.
#[test]
fn the_range_caps_the_lift_of_an_upward_curve() {
    let capped = |range: f64| {
        (
            UpwardCompressorCurve::new(
                Db::new(-40.0),
                Some(CompressionRatio::new(4.0).unwrap()),
                Db::new(0.0),
                Db::new(range),
            )
            .unwrap(),
            UpwardExpanderCurve::new(
                Db::new(-30.0),
                CompressionRatio::new(3.0).unwrap(),
                Db::new(0.0),
                Db::new(range),
            )
            .unwrap(),
        )
    };
    let (comp, exp) = capped(12.0);
    let (free_comp, free_exp) = capped(400.0);
    assert_eq!(comp.range(), Db::new(12.0));
    assert_eq!(exp.range(), Db::new(12.0));
    for under in [0.0, 5.0, 15.0, 16.0, 20.0, 60.0, 300.0] {
        let x = Db::new(-40.0 - under);
        let want = (0.75 * under).min(12.0);
        assert!((comp.lift(x).get() - want).abs() < 1e-12, "{under}");
        assert!((comp.output(x).get() - (x.get() + want)).abs() < 1e-12);
        if 0.75 * under <= 12.0 {
            assert_eq!(comp.lift(x), free_comp.lift(x));
        }
    }
    for over in [0.0, 3.0, 5.9, 6.0, 7.0, 30.0] {
        let x = Db::new(-30.0 + over);
        let want = (2.0 * over).min(12.0);
        assert!((exp.lift(x).get() - want).abs() < 1e-12, "{over}");
        if 2.0 * over <= 12.0 {
            assert_eq!(exp.lift(x), free_exp.lift(x));
        }
    }
    // A range of 0 dB lifts nothing, and the soft knee's lift is capped too.
    let (none, _) = capped(0.0);
    assert_eq!(none.lift(Db::new(-90.0)), Db::new(0.0));
    let soft = UpwardCompressorCurve::new(
        Db::new(-40.0),
        Some(CompressionRatio::new(100.0).unwrap()),
        Db::new(40.0),
        Db::new(1.0),
    )
    .unwrap();
    assert_eq!(soft.lift(Db::new(-50.0)), Db::new(1.0));
}

/// The range is refused where it is not a number or is outside 0 to 400 dB, by name.
#[test]
fn the_upward_curves_refuse_a_range_that_cannot_cap() {
    for bad in [-0.5, 401.0] {
        let range = Db::new(bad);
        let comp = UpwardCompressorCurve::new(
            Db::new(-20.0),
            Some(CompressionRatio::new(2.0).unwrap()),
            Db::new(0.0),
            range,
        );
        let exp = UpwardExpanderCurve::new(
            Db::new(-20.0),
            CompressionRatio::new(2.0).unwrap(),
            Db::new(0.0),
            range,
        );
        for error in [comp.unwrap_err(), exp.unwrap_err()] {
            assert!(
                matches!(
                    error,
                    ControlsError::OutOfRange {
                        control: "range",
                        ..
                    }
                ),
                "{bad}: {error:?}"
            );
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let range = Db::new(bad);
        let comp = UpwardCompressorCurve::new(
            Db::new(-20.0),
            Some(CompressionRatio::new(2.0).unwrap()),
            Db::new(0.0),
            range,
        );
        assert!(matches!(
            comp,
            Err(ControlsError::NotFinite {
                control: "range",
                ..
            })
        ));
    }
}

/// A threshold or a knee outside its range is refused by `new` and moved to the edge by `clamped`;
/// inside the ranges the two are the same curve. A NaN reads as 0 dB.
#[test]
fn a_clamped_compressor_curve_is_the_checked_one_at_the_nearest_edge() {
    let ratio = limit(4.0);
    let at =
        |threshold: f64, knee: f64| CompressorCurve::new(Db::new(threshold), ratio, Db::new(knee));
    let clamped = |threshold: f64, knee: f64| {
        CompressorCurve::clamped(Db::new(threshold), ratio, Db::new(knee))
    };
    let (t, k) = (MAX_THRESHOLD.get(), MAX_KNEE.get());
    for (threshold, knee) in [(-20.0, 0.0), (-t, k), (t, 6.0), (0.0, 0.0)] {
        assert_eq!(clamped(threshold, knee), at(threshold, knee).unwrap());
    }
    for (threshold, knee, edge) in [
        (t + 1.0, 0.0, (t, 0.0)),
        (-t - 1.0, 0.0, (-t, 0.0)),
        (f64::INFINITY, 0.0, (t, 0.0)),
        (f64::NEG_INFINITY, 0.0, (-t, 0.0)),
        (-10.0, k + 1.0, (-10.0, k)),
        (-10.0, -3.0, (-10.0, 0.0)),
        (-10.0, f64::INFINITY, (-10.0, k)),
        (f64::NAN, 0.0, (0.0, 0.0)),
        (-10.0, f64::NAN, (-10.0, 0.0)),
    ] {
        assert!(at(threshold, knee).is_err(), "{threshold} {knee}");
        assert_eq!(clamped(threshold, knee), at(edge.0, edge.1).unwrap());
    }
}

/// A curve from the clamped constructor gives a finite gain change at every level a detector
/// reports, in `f32`, even with the widest knee and the farthest threshold.
#[test]
fn a_clamped_curve_at_its_extremes_gives_a_finite_gain_in_f32() {
    for threshold in [-MAX_THRESHOLD.get(), 0.0, MAX_THRESHOLD.get()] {
        for knee in [0.0, MAX_KNEE.get()] {
            let curve =
                CompressorCurve::clamped(Db::new(threshold), limit(f64::INFINITY), Db::new(knee));
            for level in [Db::FLOOR.get(), -60.0, 0.0, 60.0] {
                let change = curve.gain_change(level as f32, threshold as f32);
                assert!(change.is_finite(), "{threshold} {knee} {level}");
            }
        }
    }
}

/// A limiter curve's threshold outside 400 dB either way, or a ceiling that is not finite, is refused
/// by `new` and moved by `clamped`; inside the ranges the two are the same curve. A NaN reads as 0 dB.
#[test]
fn a_clamped_limiter_curve_is_the_checked_one_at_the_nearest_edge() {
    let t = MAX_THRESHOLD.get();
    for (threshold, ceiling) in [(-6.0, -0.3), (-t, 0.0), (t, 6.0), (0.0, 1.0e300)] {
        assert_eq!(
            LimiterCurve::clamped(Db::new(threshold), Db::new(ceiling)),
            LimiterCurve::new(Db::new(threshold), Db::new(ceiling)).unwrap()
        );
    }
    let limiter_curve = |threshold: f64, ceiling: f64| {
        LimiterCurve::new(Db::new(threshold), Db::new(ceiling)).unwrap()
    };
    for (threshold, ceiling, edge) in [
        (t + 1.0, 0.0, (t, 0.0)),
        (-t - 1.0, -3.0, (-t, -3.0)),
        (f64::INFINITY, 0.0, (t, 0.0)),
        (f64::NEG_INFINITY, 0.0, (-t, 0.0)),
        (f64::NAN, 0.0, (0.0, 0.0)),
        (-6.0, f64::NAN, (-6.0, 0.0)),
        (-6.0, f64::INFINITY, (-6.0, f64::MAX)),
        (-6.0, f64::NEG_INFINITY, (-6.0, f64::MIN)),
    ] {
        assert!(
            LimiterCurve::new(Db::new(threshold), Db::new(ceiling)).is_err(),
            "{threshold} {ceiling}"
        );
        assert_eq!(
            LimiterCurve::clamped(Db::new(threshold), Db::new(ceiling)),
            limiter_curve(edge.0, edge.1)
        );
    }
}

/// An upward curve's threshold, knee and range outside their ranges are refused by `new` and moved to
/// the edge by `clamped`; inside them the two are the same curve. A NaN reads as 0 dB.
#[test]
fn a_clamped_upward_curve_is_the_checked_one_at_the_nearest_edge() {
    let (t, k, r) = (MAX_THRESHOLD.get(), MAX_KNEE.get(), MAX_RANGE.get());
    let ratio = CompressionRatio::new(3.0).unwrap();
    let compressor = |threshold: f64, knee: f64, range: f64| {
        UpwardCompressorCurve::new(
            Db::new(threshold),
            Some(ratio),
            Db::new(knee),
            Db::new(range),
        )
    };
    let compressor_clamped = |threshold: f64, knee: f64, range: f64| {
        UpwardCompressorCurve::clamped(
            Db::new(threshold),
            Some(ratio),
            Db::new(knee),
            Db::new(range),
        )
    };
    let expander = |threshold: f64, knee: f64, range: f64| {
        UpwardExpanderCurve::new(Db::new(threshold), ratio, Db::new(knee), Db::new(range))
    };
    let expander_clamped = |threshold: f64, knee: f64, range: f64| {
        UpwardExpanderCurve::clamped(Db::new(threshold), ratio, Db::new(knee), Db::new(range))
    };
    for (threshold, knee, range) in [(-20.0, 0.0, 12.0), (-t, k, r), (t, 6.0, 0.0)] {
        assert_eq!(
            compressor_clamped(threshold, knee, range),
            compressor(threshold, knee, range).unwrap()
        );
        assert_eq!(
            expander_clamped(threshold, knee, range),
            expander(threshold, knee, range).unwrap()
        );
    }
    for (given, edge) in [
        ((t + 1.0, 0.0, 12.0), (t, 0.0, 12.0)),
        ((-t - 1.0, 0.0, 12.0), (-t, 0.0, 12.0)),
        ((f64::INFINITY, 0.0, 12.0), (t, 0.0, 12.0)),
        ((-10.0, k + 1.0, 12.0), (-10.0, k, 12.0)),
        ((-10.0, -3.0, 12.0), (-10.0, 0.0, 12.0)),
        ((-10.0, 0.0, r + 1.0), (-10.0, 0.0, r)),
        ((-10.0, 0.0, -1.0), (-10.0, 0.0, 0.0)),
        ((f64::NAN, f64::NAN, f64::NAN), (0.0, 0.0, 0.0)),
        ((-10.0, 0.0, f64::INFINITY), (-10.0, 0.0, r)),
    ] {
        assert!(compressor(given.0, given.1, given.2).is_err(), "{given:?}");
        assert!(expander(given.0, given.1, given.2).is_err(), "{given:?}");
        assert_eq!(
            compressor_clamped(given.0, given.1, given.2),
            compressor(edge.0, edge.1, edge.2).unwrap()
        );
        assert_eq!(
            expander_clamped(given.0, given.1, given.2),
            expander(edge.0, edge.1, edge.2).unwrap()
        );
    }
}
