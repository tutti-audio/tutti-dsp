use super::*;
use crate::clarinet::pole_gain;
use crate::testing::{cents, frames_to_rest, peak_near};
use crate::{Clarinet, ClarinetControls, ReedClosure, ReedSlope, ReedTable};
use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fixtures::{assert_tail_covers, dtft_magnitude, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn controls(frequency: f64, apex: f64, loss: f64) -> ConeControls {
    ConeControls {
        frequency: Hz::new(frequency),
        apex: ApexRatio::new(apex).unwrap(),
        loss: RadiationLoss::new(loss).unwrap(),
    }
}

fn bore_at<F: Real>(c: &ConeControls, rate: f64) -> ConicalBore<F> {
    let highest = HighestPitch::new(Hz::new(2_000.0)).unwrap();
    let mut bore = ConicalBore::new(
        LowestPitch::DEFAULT,
        highest,
        SampleRate::new(rate).unwrap(),
    );
    bore.retarget(c);
    bore
}

fn bore(c: &ConeControls) -> ConicalBore<f64> {
    bore_at(c, 48_000.0)
}

/// A frame of a passive reed that takes the part `t` of the way from the open pressure to `pm`.
fn leaky(bore: &mut ConicalBore<f64>, pm: f64, t: f64) -> f64 {
    bore.tick(|open, _| open + t * (pm - open))
}

/// The Hann-windowed level of `x` at `w` radians a frame.
fn level(x: &[f64], w: f64) -> f64 {
    let len = x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect();
    dtft_magnitude(&windowed, w) * 4.0 / len
}

#[test]
fn the_apex_ratio_and_radiation_loss_keep_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: ApexRatio::new,
        get: ApexRatio::get,
        valid: &[0.2, 0.3, 0.45],
        invalid: &[0.199, 0.0, 0.451, -0.3, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: RadiationLoss::new,
        get: RadiationLoss::get,
        valid: &[0.01, 0.03, 0.1],
        invalid: &[0.0099, 0.0, 0.101, f64::NAN, f64::INFINITY],
    });
}

/// The bore struck once with its reed shut rings at its pitch and at the octave within 3.5 cents,
/// the third and fourth resonances within a semitone of their harmonics, at three rates.
#[test]
fn a_cone_resonates_at_every_harmonic() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for (f0, apex) in [(55.0, 0.2), (220.0, 0.3), (700.0, 0.45)] {
            let mut b = bore_at::<f64>(&controls(f0, apex, 0.03), rate);
            let y: Vec<f64> = (0..(rate * 0.4) as usize)
                .map(|i| b.tick(|open, z| if i == 0 { open + z } else { open }))
                .collect();
            let w = TAU * f0 / rate;
            let first = level(&y, peak_near(&y, w));
            for k in 1..=4 {
                let want = w * f64::from(k);
                let got = peak_near(&y, want);
                let bound = if k <= 2 { 3.5 } else { 100.0 };
                let off = cents(got, want);
                assert!(off.abs() < bound, "{f0} Hz, {apex}, {rate}, {k}: {off}");
                if k == 2 {
                    assert!(level(&y, got) > 0.05 * first, "{f0} Hz, {apex}, {rate}");
                }
            }
        }
    }
}

/// A cylinder with a shut reed, which the clarinet is, has its resonances at the odd harmonics and
/// none at the octave, so its second register is the twelfth.
#[test]
fn a_cylinder_has_no_octave_to_compare() {
    let f0 = 220.0;
    let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let base = ClarinetControls {
        frequency: Hz::new(f0),
        ..ClarinetControls::DEFAULT
    };
    c.retarget(&base);
    for _ in 0..20 {
        c.tick(0.6);
    }
    c.retarget(&ClarinetControls {
        reed: ReedTable::new(
            ReedClosure::new(-0.99).unwrap(),
            ReedSlope::new(0.0).unwrap(),
        ),
        ..base
    });
    let y: Vec<f64> = (0..19_200).map(|_| c.tick(0.0)).collect();
    let w = TAU * f0 / 48_000.0;
    let first = level(&y, peak_near(&y, w));
    let twelfth = peak_near(&y, 3.0 * w);
    assert!(cents(twelfth, 3.0 * w).abs() < 3.5);
    assert!(level(&y, twelfth) > 0.1 * first);
    let octave = level(&y, peak_near(&y, 2.0 * w));
    assert!(octave < 1e-3 * first, "{octave} by {first}");
}

/// Past the tail, a bore blown by a passive reed and then left to one that switches its part of the
/// way at random is under the floor of the largest mouth pressure.
#[test]
fn the_bore_is_under_the_floor_past_its_tail_with_any_passive_reed() {
    let parts: Vec<f64> = noise(4_096, 3).iter().map(|v| 0.5 + 0.5 * v).collect();
    let signs: Vec<f64> = noise(4_096, 7).iter().map(|v| v.signum()).collect();
    for (f0, apex, loss) in [(880.0, 0.2, 0.01), (2_000.0, 0.45, 0.1), (440.0, 0.3, 0.03)] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            for shut in [false, true] {
                let mut b = bore(&controls(f0, apex, loss));
                for i in 0..6_000 {
                    leaky(&mut b, signs[(i / 37) % 4_096], parts[i % 4_096]);
                }
                let Tail::Finite(tail) = b.tail(floor) else {
                    panic!("a finite tail")
                };
                let tail = tail.get();
                let y: Vec<f64> = (0..tail + 4_800)
                    .map(|i| {
                        // A reed that opens whole where the open pressure is rising.
                        let t = if shut {
                            0.0
                        } else {
                            f64::from(parts[i % 4_096] > 0.5)
                        };
                        leaky(&mut b, 0.0, t)
                    })
                    .collect();
                assert_tail_covers(
                    &format!("{f0} Hz, {apex}, {floor:?}, {shut}"),
                    &[1.0],
                    tail,
                    floor,
                    &[&y],
                );
            }
        }
    }
}

/// A passive reed, whatever it does from frame to frame, keeps the bore bounded.
#[test]
fn no_passive_reed_makes_the_bore_grow() {
    let parts: Vec<f64> = noise(48_000, 11)
        .iter()
        .map(|v| f64::from(*v > 0.0))
        .collect();
    for (f0, apex, loss) in [(41.2, 0.2, 0.01), (440.0, 0.45, 0.01), (2_000.0, 0.2, 0.01)] {
        let mut b = bore(&controls(f0, apex, loss));
        let period = (48_000.0 / f0) as usize;
        let mut early = 0.0f64;
        let mut late = 0.0f64;
        for i in 0..96_000 {
            let pm = if (i / period.max(1)).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let y = leaky(&mut b, pm, parts[i % 48_000]).abs();
            if i < 48_000 {
                early = early.max(y);
            } else {
                late = late.max(y);
            }
        }
        assert!(
            late < 2.0 * early && late < 100.0,
            "{f0} Hz: {early} {late}"
        );
    }
}

/// A floor of nothing has no finite tail, and a lower floor a longer one.
#[test]
fn a_lower_floor_has_a_longer_tail() {
    let b = bore(&ConeControls::DEFAULT);
    let frames = |floor| match b.tail(Db::new(floor)) {
        Tail::Finite(n) => n.get(),
        other => panic!("{other:?}"),
    };
    assert!(frames(-120.0) > frames(-60.0));
    assert!(frames(-60.0) > 0);
    assert_eq!(b.tail(Db::new(f64::NEG_INFINITY)), Tail::Unbounded);
}

/// A tail is that of the controls last taken, whatever was asked before.
#[test]
fn a_retarget_takes_the_tail_with_it() {
    let floor = Db::new(-60.0);
    let mut b = bore(&ConeControls::DEFAULT);
    let before = b.tail(floor);
    b.retarget(&controls(880.0, 0.3, 0.03));
    assert_ne!(b.tail(floor), before);
    assert_eq!(b.tail(floor), bore(&controls(880.0, 0.3, 0.03)).tail(floor));
}

/// A pitch outside the bore's range moves to its limit, and one that is not a pitch is the lowest.
#[test]
fn a_pitch_out_of_range_moves_to_the_nearest_limit() {
    let tail = |f0| {
        let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
        let mut b = ConicalBore::<f64>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
        b.retarget(&controls(f0, 0.3, 0.03));
        b.tail(Db::new(-60.0))
    };
    let lowest = LowestPitch::DEFAULT.get().get();
    for f0 in [0.0, -5.0, f64::NAN, f64::INFINITY, 1.0] {
        assert_eq!(tail(f0), tail(lowest), "{f0}");
    }
    assert_eq!(tail(1e6), tail(1_000.0));
    assert_ne!(tail(lowest), tail(1_000.0));
}

/// A struck bore with an open reed comes to rest and then gives exactly nothing; reset puts it
/// there at once, and it is then a new bore.
#[test]
fn the_bore_comes_to_rest() {
    let c = ConeControls::DEFAULT;
    let run = |b: &mut ConicalBore<f32>, x: &mut [f32]| {
        for p in x {
            let pm = *p;
            *p = b.tick(|open, _| open + 0.5 * (pm - open));
        }
    };
    let mut b = bore_at::<f32>(&c, 48_000.0);
    assert!(b.is_at_rest());
    flush_denormals::with_no_denormals(|| {
        assert!(frames_to_rest(&mut b, run, ConicalBore::is_at_rest, 4_800, 480_000).is_some());
    });
    let mut silence = vec![0.0f32; 480];
    run(&mut b, &mut silence);
    assert!(silence.iter().all(|&y| y == 0.0));

    let mut used = bore(&c);
    for _ in 0..3_000 {
        leaky(&mut used, 0.8, 0.5);
    }
    assert!(!used.is_at_rest());
    used.reset();
    assert!(used.is_at_rest());
    let mut fresh = bore(&c);
    for _ in 0..3_000 {
        assert_eq!(
            leaky(&mut used, 0.8, 0.5).to_bits(),
            leaky(&mut fresh, 0.8, 0.5).to_bits()
        );
    }
}

/// A NaN or an infinity from a reed is seen by `is_finite`, and `reset` clears it.
#[test]
fn a_non_finite_reed_is_seen_and_cleared() {
    for bad in [f64::NAN, f64::INFINITY] {
        let mut b = bore(&ConeControls::DEFAULT);
        b.tick(|_, _| bad);
        assert!(!b.is_finite(), "{bad}");
        b.reset();
        assert!(b.is_finite() && b.is_at_rest());
    }
}

/// Nothing but `new` allocates.
#[test]
fn the_per_frame_methods_do_not_allocate() {
    let mut b = bore(&ConeControls::DEFAULT);
    assert_no_alloc(|| {
        b.retarget(&controls(87.0, 0.4, 0.05));
        for _ in 0..512 {
            leaky(&mut b, 0.5, 0.5);
        }
        let _ = b.tail(Db::new(-60.0));
        let _ = (b.is_at_rest(), b.is_finite());
        b.reset();
    });
}

#[cfg(feature = "param")]
#[test]
fn the_bore_controls_are_param_values_with_their_own_ranges() {
    use tutti_param::{Param, ParamValue};

    let apex = |v| ApexRatio::new(v).unwrap();
    let control = Param::new(apex(0.3));
    let reader = control.clone();
    control.store(apex(0.4));
    assert_eq!(reader.load(), apex(0.4));
    assert_eq!(ApexRatio::checked_from_cell(0.5), None);
    assert_eq!(ApexRatio::checked_from_cell(f64::NAN), None);
    assert_eq!(ApexRatio::from_cell(0.9).to_cell(), 0.45);

    let loss = |v| RadiationLoss::new(v).unwrap();
    let control = Param::new(loss(0.02));
    control.store(loss(0.05));
    assert_eq!(control.load(), loss(0.05));
    assert_eq!(RadiationLoss::checked_from_cell(0.2), None);
    assert_eq!(RadiationLoss::from_cell(0.9).to_cell(), 0.1);
}

/// The open end's low-pass takes the radiation loss of the fundamental on each trip, and of a
/// small loss at a low pitch near four times as much at the octave.
#[test]
fn the_open_end_takes_the_loss_at_the_pitch() {
    for (f0, loss) in [(58.27, 0.01), (220.0, 0.03), (880.0, 0.01)] {
        let b = bore(&controls(f0, 0.3, loss));
        let w = TAU * f0 / 48_000.0;
        let taken = |w: f64| 1.0 - pole_gain(-b.bound.pole, w);
        assert!((taken(w) - loss).abs() < 1e-9, "{f0} Hz: {}", taken(w));
        let octave = taken(2.0 * w) / loss;
        assert!((3.0..4.0).contains(&octave), "{f0} Hz: {octave}");
    }
}
