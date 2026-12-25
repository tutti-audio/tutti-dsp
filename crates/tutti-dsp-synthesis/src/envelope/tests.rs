//! The envelope's figures: stage lengths in frames, the dB-linear fall, the closed form against
//! the per-frame increments, and the start levels of a release and a retrigger. Each is a
//! closed form written out here from the stage's authored time.

use super::*;
use tutti_dsp_interpolation::{Curvature, Exponent, Modulation, Offset};
use tutti_units::Real;
use tutti_units::{Amplitude, Db, Normalized, SampleRate, Samples, Seconds};

const RATE: f64 = 48_000.0;

fn rate() -> SampleRate {
    SampleRate::new(RATE).unwrap()
}

fn frames(n: usize) -> Samples {
    Samples::new(n)
}

fn secs(frames: f64) -> Seconds {
    Seconds::new(frames / RATE)
}

/// Delay 240, attack 480, hold 192, decay 960, release 1440 frames; sustain 0.5.
fn stages() -> EnvelopeStages {
    EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.5), secs(1440.0))
        .with_delay(secs(240.0))
        .with_hold(secs(192.0))
}

fn runner(stages: &EnvelopeStages) -> Envelope {
    let mut envelope = Envelope::new(EnvelopeDesign::new(stages, rate()));
    envelope.start(EnvelopeDesign::new(stages, rate()));
    envelope
}

/// The frame count at which the envelope first reads `stage`, stepping one frame at a time
/// from where it is.
fn frame_of(envelope: &mut Envelope, stage: EnvelopeStage) -> usize {
    (0..1_000_000)
        .find(|_| {
            envelope.advance(frames(1));
            envelope.stage() == stage
        })
        .expect("the stage is reached")
        + 1
}

fn normalized(x: f64) -> Normalized {
    Normalized::new(x).unwrap()
}

fn amplitude(x: f64) -> Amplitude {
    Amplitude::new(x).unwrap()
}

fn decibels(level: Amplitude) -> f64 {
    Db::from_amplitude(level).get()
}

/// A dB-linear curve of `depth` decibels.
fn db_linear(depth: f64) -> EnvelopeCurve {
    EnvelopeCurve::db_linear(Db::new(depth)).expect("a depth above zero")
}

fn ceil(x: f64) -> usize {
    x.ceil() as usize
}

/// Delay, attack and hold take their authored frames, and a linear decay at the stage pace
/// takes its own, whatever the sustain.
#[test]
fn a_stage_takes_its_authored_frames_at_the_stage_pace_for_both_curves() {
    for curve in [EnvelopeCurve::LINEAR, db_linear(60.0)] {
        let stages = stages()
            .with_decay_curve(curve)
            .with_decay_pace(EnvelopePace::Stage)
            .with_release_pace(EnvelopePace::Stage);
        let mut envelope = runner(&stages);
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Attack), 240);
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Hold), 480);
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Decay), 192);
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Sustain), 960);
        assert_eq!(envelope.level(), amplitude(0.5));
        envelope.release();
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Idle), 1440);
        assert_eq!(envelope.level(), Amplitude::SILENT);
    }
}

/// At the full-scale pace a fall to a sustain takes the share of the scale it covers: for a
/// line `(1 - s) D` frames, for a dB line `20 log10(1/s) / depth * D`; a release from `a`
/// takes `a R` frames, or `20 log10(a / floor) / depth * R`.
#[test]
fn a_full_scale_fall_takes_the_share_of_the_scale_it_covers() {
    let depth = 60.0;
    let sustain = 0.5_f64;
    let linear = stages();
    let mut envelope = runner(&linear);
    frame_of(&mut envelope, EnvelopeStage::Decay);
    assert_eq!(
        frame_of(&mut envelope, EnvelopeStage::Sustain),
        ceil((1.0 - sustain) * 960.0)
    );

    let curved = stages()
        .with_decay_curve(db_linear(depth))
        .with_release_curve(db_linear(depth));
    let mut envelope = runner(&curved);
    frame_of(&mut envelope, EnvelopeStage::Decay);
    assert_eq!(
        frame_of(&mut envelope, EnvelopeStage::Sustain),
        ceil(20.0 * (1.0 / sustain).log10() / depth * 960.0)
    );
    // From the sustain: `a = 0.5`, down to the floor `10^(-depth / 20)`.
    envelope.release();
    let floor = 10.0_f64.powf(-depth / 20.0);
    assert_eq!(
        frame_of(&mut envelope, EnvelopeStage::Idle),
        ceil(20.0 * (sustain / floor).log10() / depth * 1440.0)
    );
}

/// A dB-linear decay falls its depth over its time, and is a straight line in decibels: the
/// level `n` frames in is `-depth n / D` dB, to the rounding of `exp` and `log10`.
#[test]
fn a_db_linear_segment_falls_its_depth_over_its_time_in_a_straight_line() {
    let depth = 100.0;
    let decay = 4800.0;
    let stages = EnvelopeStages::new(secs(0.0), secs(decay), normalized(0.0), secs(1.0))
        .with_decay_curve(db_linear(depth));
    let design = EnvelopeDesign::new(&stages, rate());
    let leg = design.enter(EnvelopeStage::Decay, Amplitude::UNITY);
    assert!((leg.duration(rate()).get() * RATE - decay).abs() < 1e-9);
    for n in [1_usize, 480, 1200, 2400, 4799] {
        let fell = -decibels(leg.level_at(frames(n)));
        let want = depth * n as f64 / decay;
        assert!(
            (fell - want).abs() < 1e-11,
            "{n} frames: {fell} dB, want {want}"
        );
    }
    // The whole time is the whole depth.
    assert!((-decibels(leg.end_level()) - depth).abs() < 1e-11);
}

/// The closed form `level_at(n)` is the per-frame increments of `step` applied `n` times, to
/// the rounding of the recurrence: each add (or multiply) in the float errs by half an epsilon
/// of the level, at most 1, so `n` of them and the increment's own rounding stay within
/// `(n + 1) epsilon` (absolute for a line, relative for a dB line).
fn recurrence_matches<F: Real>(epsilon: f64) {
    let stages = stages()
        .with_decay_curve(db_linear(80.0))
        .with_release_curve(EnvelopeCurve::LINEAR);
    let design = EnvelopeDesign::new(&stages, rate());
    for (stage, start) in [
        (EnvelopeStage::Attack, 0.0),
        (EnvelopeStage::Decay, 1.0),
        (EnvelopeStage::Release, 0.75),
    ] {
        let leg = design.enter(stage, amplitude(start));
        let mut level = F::from_design(leg.start_level().get());
        let n = (leg.duration(rate()).get() * RATE).floor() as usize;
        for k in 1..=n {
            // Relative to the level for a multiplied step, absolute (a level is at most 1) for an
            // added one.
            let scale = match leg.step::<F>() {
                EnvelopeStep::Add(s) => {
                    level += s;
                    1.0
                }
                EnvelopeStep::Mul(g) => {
                    level *= g;
                    0.0
                }
                EnvelopeStep::Constant => 1.0,
                EnvelopeStep::Curve { .. } => panic!("no curved stage is designed here"),
            };
            let want = leg.level_at(frames(k)).get();
            let got: f64 = level.into();
            let bound = (k as f64 + 1.0) * epsilon * want.abs().max(scale);
            assert!(
                (got - want).abs() <= bound,
                "{stage:?} frame {k}: {got} against {want}"
            );
        }
    }
}

#[test]
fn the_closed_form_is_the_recurrence_within_its_bound_at_f64() {
    recurrence_matches::<f64>(f64::EPSILON);
}

#[test]
fn the_closed_form_is_the_recurrence_within_its_bound_at_f32() {
    recurrence_matches::<f32>(f64::from(f32::EPSILON));
}

/// A release begun mid-attack falls from where the attack had got to: `150 / 480`. At the stage
/// pace it takes the authored 1440 frames from there, and after one frame is a 1440th down.
/// A retrigger from the mid-release level attacks from it and takes the rest of the scale.
#[test]
fn a_release_and_a_retrigger_start_from_the_current_level() {
    let stages = stages()
        .with_decay_pace(EnvelopePace::Stage)
        .with_release_pace(EnvelopePace::Stage);
    let mut envelope = runner(&stages);
    envelope.advance(frames(240 + 150));
    let level = 150.0 / 480.0;
    assert!((envelope.level().get() - level).abs() < 1e-15);
    envelope.release();
    assert!((envelope.level().get() - level).abs() < 1e-15);
    envelope.advance(frames(1));
    assert!((envelope.level().get() - level * (1.0 - 1.0 / 1440.0)).abs() < 1e-15);
    envelope.advance(frames(719));
    let mid = envelope.level().get();
    assert!((mid - level / 2.0).abs() < 1e-15);
    envelope.retrigger();
    assert_eq!(envelope.stage(), EnvelopeStage::Attack);
    assert!((envelope.level().get() - mid).abs() < 1e-15);
    // At the full-scale pace of the attack, the rest of the scale takes `(1 - a) 480` frames.
    assert_eq!(
        frame_of(&mut envelope, EnvelopeStage::Hold),
        ceil((1.0 - mid) * 480.0)
    );
}

/// A quick release of `T` frames ends within them whatever the level it starts from, and falls
/// the full depth over exactly `T`: half of `T` on, `depth / 2` down from where it began.
#[test]
fn a_quick_release_ends_within_its_time() {
    let stages = EnvelopeStages::new(secs(48.0), secs(4800.0), normalized(0.8), secs(240_000.0))
        .with_release_curve(db_linear(100.0));
    let mut envelope = runner(&stages);
    envelope.advance(frames(48 + 10_000));
    let before = decibels(envelope.level());
    envelope.release_within(secs(480.0));
    envelope.release();
    envelope.advance(frames(240));
    assert!((before - decibels(envelope.level()) - 50.0).abs() < 1e-11);
    envelope.advance(frames(240));
    assert!(envelope.is_idle());
    assert_eq!(envelope.level(), Amplitude::SILENT);
}

/// A running release made quick continues from its level and a release already shorter than
/// the cap is not slowed.
#[test]
fn a_quick_release_never_slows_a_shorter_release() {
    let stages = EnvelopeStages::new(secs(0.0), secs(0.0), normalized(1.0), secs(100.0))
        .with_decay_pace(EnvelopePace::Stage)
        .with_release_pace(EnvelopePace::Stage);
    let mut envelope = runner(&stages);
    envelope.release();
    envelope.release_within(secs(480.0));
    assert_eq!(frame_of(&mut envelope, EnvelopeStage::Idle), 100);
}

/// A stage of no frames takes none: a zero attack is already at its end, unity, at frame 0 and
/// the envelope is in its decay, and a zero release is silent at once.
#[test]
fn a_zero_length_stage_takes_no_frame() {
    let stages = EnvelopeStages::new(secs(0.0), secs(960.0), normalized(0.6), secs(0.0));
    let mut envelope = runner(&stages);
    assert_eq!(envelope.stage(), EnvelopeStage::Decay);
    assert_eq!(envelope.level(), Amplitude::UNITY);
    envelope.release();
    assert!(envelope.is_idle());
    assert_eq!(envelope.level(), Amplitude::SILENT);
}

/// A depth that is not above zero, or not finite, is no fall: it makes no curve.
#[test]
fn a_depth_that_is_no_fall_makes_no_curve() {
    for depth in [0.0, -60.0, f64::NAN, f64::INFINITY] {
        assert_eq!(EnvelopeCurve::db_linear(Db::new(depth)), None, "{depth}");
    }
    assert!(EnvelopeCurve::db_linear(Db::new(60.0)).is_some());
}

/// A time under a trillionth of a frame lasts none, as a zero does: the levels stay finite
/// where a slope over so short a time would not be.
#[test]
fn a_time_under_a_trillionth_of_a_frame_is_a_zero_length_stage() {
    let tiny = Seconds::new(1e-30);
    let stages = EnvelopeStages::new(tiny, tiny, normalized(0.6), tiny);
    let mut envelope = runner(&stages);
    assert_eq!(envelope.stage(), EnvelopeStage::Sustain);
    assert_eq!(envelope.level(), amplitude(0.6));
    envelope.release();
    assert!(envelope.is_idle());
    assert_eq!(envelope.level(), Amplitude::SILENT);
}

/// A linear stage is the straight line of its formula: the attack from `a` is `a + n / A` (a slope
/// of `1 / A` a frame at the full-scale pace, so `(1 - a) A` frames to unity), and a decay or a
/// release at the stage pace is `from + (to - from) n / T` over its `T` frames. The levels are the
/// formulas, to the rounding of a product.
#[test]
fn a_linear_curve_is_the_straight_line_of_its_formula() {
    let stages = stages()
        .with_decay_pace(EnvelopePace::Stage)
        .with_release_pace(EnvelopePace::Stage);
    let design = EnvelopeDesign::new(&stages, rate());
    let attack = design.enter(EnvelopeStage::Attack, amplitude(0.25));
    assert_eq!(
        (attack.start_level().get(), attack.end_level().get()),
        (0.25, 1.0)
    );
    for n in [0_usize, 1, 100, 359, 360] {
        let want = 0.25 + n as f64 / 480.0;
        assert!(
            (attack.level_at(frames(n)).get() - want).abs() < 1e-13,
            "attack {n}"
        );
    }
    let decay = design.enter(EnvelopeStage::Decay, Amplitude::UNITY);
    for n in [0_usize, 1, 480, 959, 960] {
        let want = 1.0 + (0.5 - 1.0) * n as f64 / 960.0;
        assert!(
            (decay.level_at(frames(n)).get() - want).abs() < 1e-13,
            "decay {n}"
        );
    }
    let release = design.enter(EnvelopeStage::Release, amplitude(0.75));
    for n in [0_usize, 1, 700, 1439, 1440] {
        let want = 0.75 * (1.0 - n as f64 / 1440.0);
        assert!(
            (release.level_at(frames(n)).get() - want).abs() < 1e-13,
            "release {n}"
        );
    }
}

/// A dB-linear stage is `from 10^(-depth n / (20 D))` at the full-scale pace over `D` frames of the
/// whole depth: a decay from unity to a sustain of 0.5 at 60 dB over 4800 frames reaches the
/// sustain after `20 log10(2) / 60 * 4800` frames, and at every frame before it is the formula.
#[test]
fn a_db_linear_curve_follows_the_decibel_formula_at_full_scale() {
    let (depth, whole) = (60.0, 4_800.0);
    let stages = EnvelopeStages::new(secs(0.0), secs(whole), normalized(0.5), secs(100.0))
        .with_decay_curve(db_linear(depth));
    let design = EnvelopeDesign::new(&stages, rate());
    let leg = design.enter(EnvelopeStage::Decay, Amplitude::UNITY);
    let frames_to_sustain = 20.0 * 2.0_f64.log10() / depth * whole;
    assert!((leg.duration(rate()).get() * RATE - frames_to_sustain).abs() < 1e-9);
    for n in [0_usize, 1, 100, 300, 481] {
        let want = 10.0_f64.powf(-depth * n as f64 / (20.0 * whole));
        assert!(
            (leg.level_at(frames(n)).get() - want).abs() < 1e-13,
            "frame {n}"
        );
    }
    // The leg ends on the sustain, exactly, from its last frame on.
    assert_eq!(leg.level_at(frames(482)), amplitude(0.5));
    assert_eq!(leg.level_at(frames(100_000)), amplitude(0.5));
}

/// Each stage ends on its level in its time: the attack on unity, the hold on unity, the decay on
/// the sustain, the release on silence, read from the runner at the frame the stage is stated to
/// end (delay 240, attack 480, hold 192, decay 960, release 1440), and one frame before it the
/// level is not there yet.
#[test]
fn each_stage_reaches_its_level_in_its_stated_time() {
    let stages = stages()
        .with_decay_pace(EnvelopePace::Stage)
        .with_release_pace(EnvelopePace::Stage);
    let mut envelope = runner(&stages);
    envelope.advance(frames(240 + 480 - 1));
    assert_eq!(envelope.stage(), EnvelopeStage::Attack);
    assert!((envelope.level().get() - 479.0 / 480.0).abs() < 1e-13);
    envelope.advance(frames(1));
    assert_eq!(
        (envelope.stage(), envelope.level()),
        (EnvelopeStage::Hold, Amplitude::UNITY)
    );
    envelope.advance(frames(192 - 1));
    assert_eq!(envelope.stage(), EnvelopeStage::Hold);
    envelope.advance(frames(1));
    assert_eq!(
        (envelope.stage(), envelope.level()),
        (EnvelopeStage::Decay, Amplitude::UNITY)
    );
    envelope.advance(frames(960 - 1));
    assert_eq!(envelope.stage(), EnvelopeStage::Decay);
    assert!(envelope.level().get() > 0.5);
    envelope.advance(frames(1));
    assert_eq!(
        (envelope.stage(), envelope.level()),
        (EnvelopeStage::Sustain, amplitude(0.5))
    );
    envelope.release();
    envelope.advance(frames(1439));
    assert!(envelope.level().get() > 0.0 && !envelope.is_idle());
    envelope.advance(frames(1));
    assert_eq!(
        (envelope.stage(), envelope.level()),
        (EnvelopeStage::Idle, Amplitude::SILENT)
    );
}

/// A retrigger does not click: the level one frame after it is within one frame's attack step of
/// the level before it, from the middle of a release, a decay and the sustain.
#[test]
fn a_retrigger_continues_from_the_level_it_interrupts() {
    let stages = stages()
        .with_decay_pace(EnvelopePace::Stage)
        .with_release_pace(EnvelopePace::Stage);
    for advance in [240 + 480 + 192 + 100, 240 + 480 + 192 + 960 + 10] {
        let mut envelope = runner(&stages);
        envelope.advance(frames(advance));
        envelope.release();
        envelope.advance(frames(300));
        let before = envelope.level().get();
        envelope.retrigger();
        assert_eq!(envelope.level().get(), before, "the level at the retrigger");
        envelope.advance(frames(1));
        let step = 1.0 / 480.0;
        assert!(
            (envelope.level().get() - before - step).abs() < 1e-13,
            "one frame on: {} from {before}",
            envelope.level().get()
        );
    }
}

/// A clone is an envelope of its own at the same place: advanced further it matches an envelope
/// advanced as far, and the original has not moved.
#[test]
fn a_clone_is_an_envelope_of_its_own() {
    let mut a = runner(&stages());
    a.advance(frames(500));
    let level = a.level();
    let mut b = a.clone();
    b.advance(frames(400));
    assert_eq!(a.level(), level);
    let mut c = runner(&stages());
    c.advance(frames(900));
    assert_eq!(b.level(), c.level());
    assert_eq!(b.stage(), c.stage());
}

fn exponent(p: f64) -> Law {
    Law::PowerIn(Exponent::new(p).unwrap())
}

/// Every shape the curved stages are run with: the power laws at a power with a closed form and
/// one with none, the exponentials either way round and at the extremes, the smooth S-curve and
/// the hold.
fn laws() -> Vec<Law> {
    let exponent = |p| Exponent::new(p).unwrap();
    let curvature = |x| Curvature::new(x).unwrap();
    vec![
        Law::Linear,
        Law::Hold,
        Law::PowerIn(exponent(2.0)),
        Law::PowerIn(exponent(0.37)),
        Law::PowerOut(exponent(3.0)),
        Law::PowerOut(exponent(1e-3)),
        Law::PowerInOut(exponent(2.5)),
        Law::PowerInOut(exponent(40.0)),
        Law::Exp(curvature(4.0)),
        Law::Exp(curvature(-4.0)),
        Law::Exp(curvature(0.0)),
        Law::Exp(curvature(64.0)),
        Law::Exp(curvature(-64.0)),
        Law::Smootherstep,
    ]
}

fn design_of(stages: &EnvelopeStages) -> EnvelopeDesign {
    EnvelopeDesign::new(stages, rate())
}

/// A law's `g` at a progress, written out from its definition.
type LawFormula = fn(f64) -> f64;

/// A curved attack of 480 frames reads the law's own value at its progress: the level `n` frames
/// in is `g(n / 480)`, each `g` written out here from its definition.
#[test]
fn a_curved_attack_hits_the_laws_analytic_value_at_chosen_progress() {
    let cases: [(Law, LawFormula); 4] = [
        (exponent(2.0), |p| p * p),
        (Law::PowerOut(Exponent::new(3.0).unwrap()), |p| {
            1.0 - (1.0 - p).powi(3)
        }),
        (Law::PowerInOut(Exponent::new(3.0).unwrap()), |p| {
            if p < 0.5 {
                (2.0 * p).powi(3) / 2.0
            } else {
                1.0 - (2.0 - 2.0 * p).powi(3) / 2.0
            }
        }),
        (Law::Exp(Curvature::new(3.0).unwrap()), |p| {
            ((3.0 * p).exp() - 1.0) / (3.0_f64.exp() - 1.0)
        }),
    ];
    for (law, g) in cases {
        let design = design_of(&stages().with_attack_curve(law));
        let leg = design.enter(EnvelopeStage::Attack, Amplitude::SILENT);
        for n in [0, 48, 120, 239, 240, 241, 360, 432, 479] {
            let want = g(n as f64 / 480.0);
            let got = leg.level_at(frames(n)).get();
            assert!(
                (got - want).abs() < 1e-12,
                "{law:?} at {n}: {got}, want {want}"
            );
        }
        assert_eq!(leg.level_at(frames(480)), Amplitude::UNITY);
    }
}

/// A curved decay and release at the stage pace fall from their start to their end along
/// `from - (from - to) g(p)`; at the full-scale pace they run the part of `1 - g(t / T)` between
/// those levels.
#[test]
fn a_curved_decay_and_release_fall_along_the_law() {
    let law = Law::PowerOut(Exponent::new(2.0).unwrap());
    let stages = stages()
        .with_decay_curve(EnvelopeCurve::shaped(law))
        .with_release_curve(EnvelopeCurve::shaped(law));
    let paced = design_of(
        &stages
            .with_decay_pace(EnvelopePace::Stage)
            .with_release_pace(EnvelopePace::Stage),
    );
    // `g(p) = 1 - (1 - p)^2`. Unity to 0.5 over the 960 frames of the decay, 0.8 to silence over
    // the 1440 of the release.
    let g = |p: f64| 1.0 - (1.0 - p) * (1.0 - p);
    let decay = paced.enter(EnvelopeStage::Decay, Amplitude::UNITY);
    let release = paced.enter(EnvelopeStage::Release, amplitude(0.8));
    for n in [1, 100, 240, 400, 959] {
        let want = 1.0 - 0.5 * g(n as f64 / 960.0);
        assert!(
            (decay.level_at(frames(n)).get() - want).abs() < 1e-12,
            "{n}"
        );
        let want = 0.8 - 0.8 * g(n as f64 / 1440.0);
        assert!(
            (release.level_at(frames(n)).get() - want).abs() < 1e-12,
            "{n}"
        );
    }
    // At the full-scale pace the whole fall is `(1 - p)^2`: it reads 0.5 at `p = 1 - sqrt(0.5)`
    // and 0.8 at `p = 1 - sqrt(0.8)`.
    let design = design_of(&stages);
    let decay = design.enter(EnvelopeStage::Decay, Amplitude::UNITY);
    let release = design.enter(EnvelopeStage::Release, amplitude(0.8));
    let to_half = (1.0 - 0.5_f64.sqrt()) * 960.0;
    let from_eight = 0.8_f64.sqrt() * 1440.0;
    assert!((decay.duration(rate()).get() * RATE - to_half).abs() < 1e-9);
    assert!((release.duration(rate()).get() * RATE - from_eight).abs() < 1e-9);
    for n in [1, 100, 240, 281] {
        let p = n as f64 / 960.0;
        let want = (1.0 - p) * (1.0 - p);
        assert!(
            (decay.level_at(frames(n)).get() - want).abs() < 1e-12,
            "{n}"
        );
    }
    for n in [1, 288, 576, 1000] {
        let p = 0.8_f64.sqrt() - n as f64 / 1440.0;
        assert!(
            (release.level_at(frames(n)).get() - p * p).abs() < 1e-12,
            "{n}"
        );
    }
}

/// `Law::Linear` is today's straight line, to the bit: the same design, the same level at every
/// frame as the unit step a frame, and the same `Add` step.
#[test]
fn the_linear_law_is_the_straight_line_to_the_bit() {
    let plain = design_of(&stages());
    let shaped = design_of(
        &stages()
            .with_attack_curve(Law::Linear)
            .with_decay_curve(EnvelopeCurve::shaped(Law::Linear))
            .with_release_curve(EnvelopeCurve::shaped(Law::Linear)),
    );
    assert_eq!(plain, shaped);
    assert_eq!(EnvelopeCurve::shaped(Law::Linear), EnvelopeCurve::LINEAR);
    for (stage, start) in [
        (EnvelopeStage::Attack, 0.0),
        (EnvelopeStage::Decay, 1.0),
        (EnvelopeStage::Release, 0.75),
    ] {
        let a = plain.enter(stage, amplitude(start));
        let b = shaped.enter(stage, amplitude(start));
        assert!(matches!(b.step::<f64>(), EnvelopeStep::Add(_)), "{stage:?}");
        assert_eq!(a.step::<f64>(), b.step::<f64>());
        for n in 0..1500 {
            assert_eq!(
                a.level_at(frames(n)).get().to_bits(),
                b.level_at(frames(n)).get().to_bits(),
                "{stage:?} at {n}"
            );
        }
    }
    // The attack's value is the recurrence the closed form writes: `n / 480`, with no extra term.
    let attack = shaped.enter(EnvelopeStage::Attack, Amplitude::SILENT);
    for n in 0..480 {
        assert_eq!(
            attack.level_at(frames(n)).get().to_bits(),
            (0.0 + (1.0 / 480.0) * n as f64).to_bits()
        );
    }
}

/// A curve never changes a stage's end levels. Its frames are those of the straight line for an
/// attack at either pace and for a fall at the stage pace, and the envelope then enters each
/// stage on the same frame. (A fall at the full-scale pace takes the curve's own time:
/// `a_shaped_fall_at_full_scale_pace_is_a_part_of_the_whole_curve`.)
#[test]
fn a_curve_leaves_stage_times_and_end_levels_unchanged() {
    for pace in [EnvelopePace::FullScale, EnvelopePace::Stage] {
        let base = stages().with_decay_pace(pace).with_release_pace(pace);
        let line = design_of(&base);
        for law in laws() {
            let curved = base
                .with_attack_curve(law)
                .with_decay_curve(EnvelopeCurve::shaped(law))
                .with_release_curve(EnvelopeCurve::shaped(law));
            let design = design_of(&curved);
            for (stage, start) in [
                (EnvelopeStage::Attack, 0.0),
                (EnvelopeStage::Attack, 0.4),
                (EnvelopeStage::Decay, 1.0),
                (EnvelopeStage::Release, 0.75),
            ] {
                // At the full-scale pace a curve may be done with a part of the scale that a
                // line is still crossing, so only the legs from unity meet the line's.
                if pace == EnvelopePace::FullScale && stage == EnvelopeStage::Release {
                    continue;
                }
                let a = line.enter(stage, amplitude(start));
                let b = design.enter(stage, amplitude(start));
                if stage == EnvelopeStage::Attack || pace == EnvelopePace::Stage {
                    assert_eq!(a.duration(rate()), b.duration(rate()), "{law:?} {stage:?}");
                }
                assert_eq!(a.start_level(), b.start_level());
                assert_eq!(a.end_level(), b.end_level());
            }
            if pace == EnvelopePace::FullScale {
                continue;
            }
            let mut a = runner(&base);
            let mut b = runner(&curved);
            for stage in [
                EnvelopeStage::Attack,
                EnvelopeStage::Hold,
                EnvelopeStage::Decay,
                EnvelopeStage::Sustain,
            ] {
                assert_eq!(frame_of(&mut a, stage), frame_of(&mut b, stage), "{law:?}");
            }
            assert_eq!(a.level(), b.level());
            a.release();
            b.release();
            assert_eq!(
                frame_of(&mut a, EnvelopeStage::Idle),
                frame_of(&mut b, EnvelopeStage::Idle),
                "{law:?}"
            );
            assert_eq!(b.level(), Amplitude::SILENT);
        }
    }
}

/// The per-frame `Curve` step is the closed form: a progress that gains `per_frame` each frame
/// reads `from + (to - from) g(progress)`, the closed form's level within the progress's own
/// rounding (`n` adds of half an epsilon at most).
#[test]
fn the_curve_step_reads_the_closed_form() {
    let law = Law::Exp(Curvature::new(-3.0).unwrap());
    let curved = stages()
        .with_attack_curve(law)
        .with_decay_curve(EnvelopeCurve::shaped(law));
    let design = design_of(&curved);
    for (stage, start) in [(EnvelopeStage::Attack, 0.0), (EnvelopeStage::Decay, 1.0)] {
        let leg = design.enter(stage, amplitude(start));
        let EnvelopeStep::Curve {
            law,
            start,
            end,
            mut progress,
            last,
            per_frame,
        } = leg.step::<f64>()
        else {
            panic!("{stage:?} is a curve");
        };
        let n = (leg.duration(rate()).get() * RATE).floor() as usize;
        // The leg ends at `last`, which its frames reach from `progress`.
        assert!((progress + leg.duration(rate()).get() * RATE * per_frame - last).abs() < 1e-12);
        for k in 1..=n {
            progress += per_frame;
            let got = start + (end - start) * law.eval_in(progress);
            let want = leg.level_at(frames(k)).get();
            assert!(
                (got - want).abs() < (k as f64 + 1.0) * 1e-15 * 8.0,
                "{stage:?} {k}"
            );
        }
    }
}

/// Every law, at every stage, from any start level and at any elapsed frame (to far past the
/// end), reads a finite level within 0 to 1; chunked advances do too.
#[test]
fn a_sweep_of_curved_stages_stays_finite_and_in_range() {
    for law in laws() {
        for pace in [EnvelopePace::FullScale, EnvelopePace::Stage] {
            let stages = stages()
                .with_decay_pace(pace)
                .with_release_pace(pace)
                .with_attack_curve(law)
                .with_decay_curve(EnvelopeCurve::shaped(law))
                .with_release_curve(EnvelopeCurve::shaped(law));
            let design = design_of(&stages);
            for stage in [
                EnvelopeStage::Attack,
                EnvelopeStage::Decay,
                EnvelopeStage::Release,
            ] {
                for start in [0.0, 1e-300, 0.3, 0.9999999, 1.0] {
                    let leg = design.enter(stage, amplitude(start));
                    for n in (0..4000).step_by(7).chain([usize::MAX / 4]) {
                        let level = leg.level_at(frames(n)).get();
                        assert!(
                            level.is_finite() && (0.0..=1.0).contains(&level),
                            "{law:?} {stage:?} {start} {n}: {level}"
                        );
                    }
                }
            }
            for chunk in [1, 7, 64, 513] {
                let mut envelope = runner(&stages);
                for i in 0..400 {
                    envelope.advance(frames(chunk));
                    if i == 150 {
                        envelope.release();
                    }
                    if i == 250 {
                        envelope.retrigger();
                    }
                    let level = envelope.level().get();
                    assert!(level.is_finite() && (0.0..=1.0).contains(&level), "{law:?}");
                }
            }
        }
    }
}

/// A curved attack begun from `0.4` (a retrigger) rises to unity along the law in the share of
/// the attack the rest of the scale is: `0.6 * 480 = 288` frames, level `0.4 + 0.6 g(n / 288)`.
#[test]
fn a_curved_attack_from_a_level_spans_the_rest_of_the_scale() {
    let design = design_of(&stages().with_attack_curve(exponent(2.0)));
    let leg = design.enter(EnvelopeStage::Attack, amplitude(0.4));
    assert_eq!(leg.duration(rate()), secs(288.0));
    for n in [1, 72, 144, 287] {
        let p = n as f64 / 288.0;
        let want = 0.4 + 0.6 * p * p;
        assert!((leg.level_at(frames(n)).get() - want).abs() < 1e-12, "{n}");
    }
}

/// What a reader sees of an envelope: its stage and the bits of its level.
fn reading(envelope: &Envelope) -> (EnvelopeStage, u64) {
    (envelope.stage(), envelope.level().get().to_bits())
}

/// Running: `n` frames, one at a time.
fn run(envelope: &mut Envelope, n: usize) {
    (0..n).for_each(|_| envelope.advance(frames(1)));
}

/// Stages whose times are not whole frames, so every boundary falls between two frames. The times
/// are `scale` frames each, with a different fraction.
fn fractional(scale: f64) -> EnvelopeStages {
    EnvelopeStages::new(
        secs(scale * 2.0 + 0.7),
        secs(scale * 4.0 + 0.9),
        normalized(0.3),
        secs(scale * 6.0 + 0.3),
    )
    .with_delay(secs(scale + 0.3))
    .with_hold(secs(scale * 0.8 + 0.1))
}

/// Every shape of the three curved stages, at both paces.
fn every_shape(base: EnvelopeStages) -> Vec<EnvelopeStages> {
    let curves: Vec<(Law, EnvelopeCurve)> = laws()
        .into_iter()
        .map(|law| (law, EnvelopeCurve::shaped(law)))
        .chain([
            (Law::Linear, db_linear(60.0)),
            (Law::Linear, db_linear(100.0)),
        ])
        .collect();
    let mut out = Vec::new();
    for pace in [EnvelopePace::FullScale, EnvelopePace::Stage] {
        for &(law, curve) in &curves {
            out.push(
                base.with_decay_pace(pace)
                    .with_release_pace(pace)
                    .with_attack_curve(law)
                    .with_decay_curve(curve)
                    .with_release_curve(curve),
            );
        }
    }
    out
}

/// An envelope part way into each stage, reached by running.
fn in_every_stage(stages: &EnvelopeStages) -> Vec<Envelope> {
    let level_entering = |stage| {
        let mut envelope = runner(stages);
        while envelope.stage() != stage {
            run(&mut envelope, 1);
        }
        run(&mut envelope, 3);
        envelope
    };
    let mut out: Vec<Envelope> = [
        EnvelopeStage::Delay,
        EnvelopeStage::Attack,
        EnvelopeStage::Hold,
        EnvelopeStage::Decay,
        EnvelopeStage::Sustain,
    ]
    .into_iter()
    .map(level_entering)
    .collect();
    let mut released = level_entering(EnvelopeStage::Decay);
    released.release();
    run(&mut released, 5);
    assert_eq!(released.stage(), EnvelopeStage::Release);
    let mut idle = level_entering(EnvelopeStage::Sustain);
    idle.release();
    while !idle.is_idle() {
        run(&mut idle, 1);
    }
    out.extend([released, idle]);
    out
}

/// From every state, `advance(n)` reads what running `n` frames reads, to the bit, at every `n`
/// of `counts` (ascending), and so do the frames after it.
fn advance_is_running(from: &Envelope, counts: &[usize], what: &str) {
    let mut ran = from.clone();
    let mut at = 0;
    for &n in counts {
        run(&mut ran, n - at);
        at = n;
        let mut skipped = from.clone();
        skipped.advance(frames(n));
        assert_eq!(reading(&skipped), reading(&ran), "{what}: {n} frames");
        let mut on = ran.clone();
        for k in 1..=3 {
            run(&mut on, 1);
            run(&mut skipped, 1);
            assert_eq!(reading(&skipped), reading(&on), "{what}: {n} + {k} frames");
        }
    }
}

/// In every stage and curve shape, `advance(n)` is `n` frames of running, bit for bit, with no
/// frame, one, a few, a thousand, and counts that cross one stage end or all of them.
#[test]
fn advance_is_running_bit_for_bit_in_every_stage_and_shape() {
    let base = fractional(100.0);
    for stages in every_shape(base) {
        for (i, from) in in_every_stage(&stages).iter().enumerate() {
            advance_is_running(
                from,
                &[0, 1, 17, 99, 100, 101, 387, 1000, 1601, 3000],
                &format!("state {i} of {stages:?}"),
            );
        }
    }
}

/// The same over `2^20 + 7` frames, in stages long enough that the count stays in one, and
/// through the ends of shorter ones.
#[test]
fn advance_is_running_bit_for_bit_over_a_million_frames() {
    let long = (1 << 20) + 7;
    for scale in [700_000.0, 120_000.3] {
        for curve in [EnvelopeCurve::LINEAR, db_linear(60.0)] {
            let stages = fractional(scale)
                .with_decay_pace(EnvelopePace::Stage)
                .with_release_pace(EnvelopePace::Stage)
                .with_decay_curve(curve)
                .with_release_curve(curve);
            for from in in_every_stage(&stages) {
                advance_is_running(&from, &[long], &format!("{scale} {curve:?}"));
            }
        }
    }
}

/// `advance(a); advance(b)` is `advance(a + b)`, and both are running.
#[test]
fn a_split_advance_is_the_whole_advance() {
    let stages = fractional(100.0).with_decay_curve(db_linear(70.0));
    for from in in_every_stage(&stages) {
        for (a, b) in [
            (0, 17),
            (1, 1),
            (17, 1000),
            (101, 99),
            (387, 613),
            (1000, 1601),
        ] {
            let (mut split, mut whole, mut ran) = (from.clone(), from.clone(), from.clone());
            split.advance(frames(a));
            split.advance(frames(b));
            whole.advance(frames(a + b));
            run(&mut ran, a + b);
            assert_eq!(reading(&split), reading(&whole), "{a} + {b}");
            assert_eq!(reading(&split), reading(&ran), "{a} + {b}");
        }
    }
}

/// A release ends on the same frame and level in one advance as in running, whole or split.
#[test]
fn a_release_ends_on_the_same_frame_in_an_advance_as_in_running() {
    for stages in every_shape(fractional(100.0)) {
        let mut from = runner(&stages);
        frame_of(&mut from, EnvelopeStage::Decay);
        run(&mut from, 5);
        from.release();
        let mut ran = from.clone();
        let end = frame_of(&mut ran, EnvelopeStage::Idle);
        let mut before = from.clone();
        before.advance(frames(end - 1));
        assert_eq!(before.stage(), EnvelopeStage::Release, "{stages:?}");
        before.advance(frames(1));
        assert_eq!(reading(&before), reading(&ran), "{stages:?}");
        let mut over = from.clone();
        over.advance(frames(end));
        assert_eq!(reading(&over), reading(&ran), "{stages:?}");
    }
}

/// `advance` costs the stages it passes, not the frames: a count no loop over frames would
/// finish returns, from every state, and in a stage longer than the count.
#[test]
fn advance_of_any_count_returns() {
    for from in in_every_stage(&fractional(100.0)) {
        let gated_on = from.stage() < EnvelopeStage::Release;
        let mut envelope = from;
        envelope.advance(frames(usize::MAX / 2));
        envelope.advance(frames(usize::MAX));
        let want = if gated_on {
            EnvelopeStage::Sustain
        } else {
            EnvelopeStage::Idle
        };
        assert_eq!(envelope.stage(), want);
    }
    let endless = EnvelopeStages::new(Seconds::new(1e300), secs(1.0), normalized(0.5), secs(1.0));
    let mut envelope = runner(&endless);
    envelope.advance(frames(usize::MAX / 2));
    assert_eq!(envelope.stage(), EnvelopeStage::Attack);
}

/// The signals of a run: a gate and a trigger, and the offsets of the four controls, each linear
/// unless a test says otherwise.
struct Script {
    gate: Vec<f64>,
    trigger: Vec<f64>,
    offsets: [(Offset, Vec<f64>); 4],
}

impl Script {
    fn silent(n: usize) -> Self {
        Self {
            gate: vec![0.0; n],
            trigger: vec![0.0; n],
            offsets: core::array::from_fn(|_| (Offset::Linear, vec![0.0; n])),
        }
    }

    /// The levels of frames `range`, rendered in one call.
    fn run(&self, envelope: &mut Envelope, range: core::ops::Range<usize>) -> Vec<f64> {
        let mut out = vec![0.0; range.len()];
        let [attack, decay, sustain, release] =
            self.offsets.each_ref().map(|(law, frames)| Modulation {
                law: *law,
                frames: &frames[range.clone()],
            });
        envelope
            .process(
                EnvelopeSignals {
                    gate: &self.gate[range.clone()],
                    trigger: &self.trigger[range.clone()],
                    attack,
                    decay,
                    sustain,
                    release,
                },
                &mut out,
            )
            .unwrap();
        out
    }
}

/// Attack 480, decay 960 and release 1440 frames, sustain 0.5.
fn adsr() -> EnvelopeStages {
    adsr_of(1440.0)
}

/// [`adsr`] with a release of `release` frames.
fn adsr_of(release: f64) -> EnvelopeStages {
    EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.5), secs(release))
}

fn design(stages: &EnvelopeStages) -> EnvelopeDesign {
    EnvelopeDesign::new(stages, rate())
}

#[track_caller]
fn close(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-9, "{got} for {want}");
}

/// A gate edge takes effect at its own frame: the attack from the first high frame, the release
/// from the first low one, at whatever frame the cut of the calls falls.
#[test]
fn a_gate_edge_is_exact_to_the_frame() {
    for rise in [0, 17, 63, 64] {
        let fall = rise + 2_000;
        let mut script = Script::silent(fall + 600);
        script.gate[rise..fall].fill(1.0);
        let mut envelope = Envelope::new(design(&adsr()));
        let mut out = script.run(&mut envelope, 0..64);
        out.extend(script.run(&mut envelope, 64..script.gate.len()));
        assert!(out[..=rise].iter().all(|&y| y == 0.0));
        for i in [1, 100, 480] {
            close(out[rise + i], i as f64 / 480.0);
        }
        for i in [0, 1, 500] {
            close(out[fall + i], 0.5 - i as f64 / 1440.0);
        }
    }
}

/// The gate is high at 0.5 and above and low below it, and a NaN keeps the state.
#[test]
fn the_gate_threshold_is_a_half_and_a_nan_keeps_the_state() {
    let mut script = Script::silent(30);
    script.gate[0..5].fill(0.499_999);
    script.gate[5..10].fill(0.5);
    script.gate[10..20].fill(f64::NAN);
    script.gate[20..].fill(0.499_999);
    let out = script.run(&mut Envelope::new(design(&adsr())), 0..30);
    assert!(out[..=5].iter().all(|&y| y == 0.0));
    close(out[6], 1.0 / 480.0);
    close(out[20], 15.0 / 480.0);
    close(out[21], 15.0 / 480.0 - 1.0 / 1440.0);
}

/// A rising trigger under a high gate attacks from the current level; a trigger on the frame the
/// gate rises does not skip the delay, and one under a low gate does nothing.
#[test]
fn a_trigger_retriggers_only_under_a_gate_already_high() {
    let stages = adsr().with_delay(secs(100.0));
    let mut script = Script::silent(3_000);
    script.trigger[5] = 1.0;
    script.gate[10..].fill(1.0);
    script.trigger[10] = 1.0;
    script.trigger[2_000..2_005].fill(1.0);
    let out = script.run(&mut Envelope::new(design(&stages)), 0..3_000);
    assert!(out[..=110].iter().all(|&y| y == 0.0));
    close(out[111], 1.0 / 480.0);
    close(out[2_000], 0.5);
    // From 0.5, one frame of the attack each frame.
    close(out[2_004], 0.5 + 4.0 / 480.0);
}

/// Signals of zeros change nothing: the frames are those of `start`, `release` and `advance`.
#[test]
fn signals_of_zeros_run_the_envelope_of_the_control_side() {
    let stages = stages();
    let mut script = Script::silent(5_000);
    script.gate[3..2_500].fill(1.0);
    let out = script.run(&mut Envelope::new(design(&stages)), 0..5_000);
    let mut by_hand = runner(&stages);
    for (i, &y) in out.iter().enumerate().skip(3) {
        if i == 2_500 {
            by_hand.release();
        }
        assert_eq!(y, by_hand.level().get(), "frame {i}");
        by_hand.advance(frames(1));
    }
}

/// The same frames give the same bits however they are cut into calls, with every offset moving.
#[test]
fn the_output_does_not_depend_on_the_calls() {
    let n = 6_000;
    let mut script = Script::silent(n);
    script.gate[11..3_000].fill(1.0);
    script.gate[3_500..4_000].fill(1.0);
    script.trigger[700] = 1.0;
    script.offsets[0].0 = Offset::Octaves;
    for i in 0..n {
        let x = (i as f64 / 317.0).sin();
        script.offsets[0].1[i] = x;
        script.offsets[1].1[i] = x * 0.015;
        script.offsets[2].1[i] = if (i / 97) % 2 == 0 { 0.0 } else { x * 0.4 };
        script.offsets[3].1[i] = x * 0.02;
    }
    let whole = script.run(&mut Envelope::new(design(&stages())), 0..n);
    let mut cut = Envelope::new(design(&stages()));
    let (mut at, mut got) = (0, Vec::new());
    for size in [1, 7, 64, 3, 256].into_iter().cycle() {
        let end = n.min(at + size);
        got.extend(script.run(&mut cut, at..end));
        at = end;
        if at == n {
            break;
        }
    }
    assert_eq!(got, whole);
}

/// A design given while any stage runs leaves the level where it is, and the frames that follow in
/// that stage move by no more than the whole scale in 5 ms (240 frames), whatever the new times,
/// the zero ones included.
#[test]
fn a_retarget_mid_stage_never_jumps() {
    let base = adsr().with_delay(secs(400.0)).with_hold(secs(400.0));
    let with = |a: f64, d: f64, s: f64, r: f64, hold: f64| {
        EnvelopeStages::new(secs(a), secs(d), normalized(s), secs(r))
            .with_delay(secs(hold))
            .with_hold(secs(hold))
    };
    let new = [
        with(960.0, 1920.0, 0.5, 2880.0, 800.0),
        with(240.0, 480.0, 0.5, 480.0, 10.0),
        with(0.0, 0.0, 0.5, 0.0, 0.0),
        with(480.0, 960.0, 0.9, 1440.0, 400.0),
        with(480.0, 960.0, 0.05, 1440.0, 400.0),
        with(480.0, 0.0, 1.0, 1440.0, 400.0),
        with(960.0, 1920.0, 0.7, 2880.0, 400.0)
            .with_decay_pace(EnvelopePace::Stage)
            .with_release_pace(EnvelopePace::Stage),
    ];
    // Frames into each stage: delay, attack, hold, decay, sustain, release.
    let points = [
        (200, None),
        (640, None),
        (1_000, None),
        (1_700, None),
        (3_000, None),
        (3_700, Some(3_200)),
    ];
    for (at, release) in points {
        for (k, new) in new.iter().enumerate() {
            let mut envelope = runner(&base);
            match release {
                Some(release) => {
                    envelope.advance(frames(release));
                    envelope.release();
                    envelope.advance(frames(at - release));
                }
                None => envelope.advance(frames(at)),
            }
            let (stage, before) = (envelope.stage(), envelope.level().get());
            envelope.retarget(design(new));
            let mut last = envelope.level().get();
            // A delay or a hold that is over may be followed by stages of no time, which take no
            // frame; a stage whose level moves keeps its level.
            if envelope.stage() == stage
                || !matches!(stage, EnvelopeStage::Delay | EnvelopeStage::Hold)
            {
                assert!(
                    (last - before).abs() < 1e-9,
                    "design {k} at {at} ({stage:?}): {before} to {last} at the retarget"
                );
            }
            for n in 0..4_000 {
                envelope.advance(frames(1));
                if envelope.stage() != stage {
                    break;
                }
                let level = envelope.level().get();
                assert!(
                    (level - last).abs() <= 1.0 / 240.0 + 1e-9,
                    "design {k} at {at} ({stage:?}), frame {n}: {last} to {level}"
                );
                last = level;
            }
        }
    }
}

/// The figures of a rewritten stage.
#[test]
fn a_rewritten_stage_takes_the_figures_of_its_rule() {
    // An attack with a new time keeps its way: half way, then twice the time.
    let mut envelope = runner(&adsr());
    envelope.advance(frames(240));
    envelope.retarget(design(&EnvelopeStages::new(
        secs(960.0),
        secs(960.0),
        normalized(0.5),
        secs(1440.0),
    )));
    close(envelope.level().get(), 0.5);
    envelope.advance(frames(240));
    close(envelope.level().get(), 0.75);

    // A new sustain level in the sustain stage: a line over 240 frames.
    let sustain = |s: f64| {
        design(&EnvelopeStages::new(
            secs(480.0),
            secs(960.0),
            normalized(s),
            secs(1440.0),
        ))
    };
    envelope.advance(frames(5_000));
    envelope.retarget(sustain(0.8));
    envelope.advance(frames(120));
    close(envelope.level().get(), 0.65);
    envelope.advance(frames(120));
    close(envelope.level().get(), 0.8);
    assert_eq!(envelope.stage(), EnvelopeStage::Sustain);

    // A new sustain level in the decay: on from the level, at the decay's slope.
    let mut envelope = runner(&adsr());
    envelope.advance(frames(480 + 96));
    envelope.retarget(sustain(0.1));
    close(envelope.level().get(), 0.9);
    envelope.advance(frames(96));
    close(envelope.level().get(), 0.8);

    // A release at the stage pace, a quarter along, takes three quarters of the new time.
    let paced = |r: f64| {
        design(
            &EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.5), secs(r))
                .with_release_curve(EnvelopeCurve::shaped(Law::PowerIn(
                    Exponent::new(2.0).unwrap(),
                )))
                .with_decay_pace(EnvelopePace::Stage)
                .with_release_pace(EnvelopePace::Stage),
        )
    };
    let mut envelope = Envelope::new(paced(1_000.0));
    envelope.start(paced(1_000.0));
    envelope.advance(frames(5_000));
    envelope.release();
    envelope.advance(frames(250));
    let level = envelope.level().get();
    envelope.retarget(paced(2_000.0));
    close(envelope.level().get(), level);
    envelope.advance(frames(1_499));
    assert_eq!(envelope.stage(), EnvelopeStage::Release);
    envelope.advance(frames(2));
    assert!(envelope.is_idle());

    // A delay shortened under what has passed ends at once, and the attack starts from silence.
    let mut envelope = runner(&adsr().with_delay(secs(400.0)));
    envelope.advance(frames(200));
    envelope.retarget(design(&adsr().with_delay(secs(100.0))));
    assert_eq!(envelope.stage(), EnvelopeStage::Attack);
    close(envelope.level().get(), 0.0);
    envelope.advance(frames(48));
    close(envelope.level().get(), 0.1);
}

/// An offset is not smoothed: a sustaining level is the design's plus the offset at its own frame.
/// A release time moved by an octave keeps the way the release is along.
#[test]
fn an_offset_signal_moves_its_control_at_its_frame() {
    let mut script = Script::silent(4_000);
    script.gate[..2_500].fill(1.0);
    script.offsets[2].1[2_000..2_100].fill(0.25);
    script.offsets[3].0 = Offset::Octaves;
    script.offsets[3].1[2_860..].fill(1.0);
    let out = script.run(&mut Envelope::new(design(&adsr())), 0..4_000);
    close(out[1_999], 0.5);
    close(out[2_000], 0.75);
    close(out[2_099], 0.75);
    close(out[2_100], 0.5);
    // Released at 0.5: 720 frames to silence, half passed at 2860; then 1440 for the whole way.
    close(out[2_860], 0.25);
    close(out[3_220], 0.125);
}

/// `advance` over a stage that a retarget moved, a glide included, is that many frames of one.
#[test]
fn advance_over_a_rewritten_stage_is_frame_by_frame() {
    let mut whole = runner(&adsr());
    whole.advance(frames(2_000));
    whole.retarget(design(&EnvelopeStages::new(
        secs(480.0),
        secs(960.0),
        normalized(0.8),
        secs(1440.0),
    )));
    let mut single = whole.clone();
    for n in [1, 100, 138, 1, 1, 5_000] {
        whole.advance(frames(n));
        for _ in 0..n {
            single.advance(frames(1));
        }
        assert_eq!(whole.level(), single.level(), "after {n}");
        assert_eq!(whole.stage(), single.stage());
    }
}

/// At the stage pace, a release that was restarted part way and then given a new time keeps its
/// share of the new time: the frames left double when the time does.
#[test]
fn a_restarted_stage_keeps_its_share_of_a_new_time() {
    let paced = |r: f64, law: Law| {
        design(
            &adsr_of(r)
                .with_release_curve(EnvelopeCurve::shaped(law))
                .with_decay_pace(EnvelopePace::Stage)
                .with_release_pace(EnvelopePace::Stage),
        )
    };
    let square = Law::PowerIn(Exponent::new(2.0).unwrap());
    let mut envelope = Envelope::new(paced(1_000.0, Law::Linear));
    envelope.start(paced(1_000.0, Law::Linear));
    envelope.advance(frames(5_000));
    envelope.release();
    envelope.advance(frames(500));
    // A new curve restarts the release over the 500 frames left.
    envelope.retarget(paced(1_000.0, square));
    envelope.advance(frames(250));
    // Half of those gone; twice the time leaves 500.
    envelope.retarget(paced(2_000.0, square));
    envelope.advance(frames(499));
    assert_eq!(envelope.stage(), EnvelopeStage::Release);
    envelope.advance(frames(2));
    assert!(envelope.is_idle());
}

/// A release offset does not lengthen a release past what `release_within` made it: from the
/// sustain at 0.5, a cap of 100 frames for the whole scale is 50 frames.
#[test]
fn an_offset_does_not_lengthen_a_release_past_its_cap() {
    let mut script = Script::silent(2_400);
    script.gate[..2_000].fill(1.0);
    script.offsets[3].1[2_010..].fill(1.0);
    let mut envelope = Envelope::new(design(&adsr()));
    script.run(&mut envelope, 0..2_000);
    envelope.release_within(secs(100.0));
    let out = script.run(&mut envelope, 2_000..2_400);
    close(out[25], 0.25);
    assert!(out[51..].iter().all(|&y| y == 0.0), "{}", out[51]);
}

/// An attack from silence starts at the start level and rises to unity over the whole attack time:
/// `s + (1 - s) n / A` at frame `n`, and at a start of 1 the level stays at unity for the time.
/// The delay is silent.
#[test]
fn an_attack_from_silence_starts_at_the_start_level() {
    for start in [0.0, 0.25, 0.8, 1.0] {
        for law in [Law::Linear, Law::PowerIn(Exponent::new(2.0).unwrap())] {
            let stages = EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.5), secs(1.0))
                .with_delay(secs(240.0))
                .with_attack_curve(law)
                .with_start(normalized(start));
            let mut envelope = runner(&stages);
            assert_eq!(envelope.level(), Amplitude::SILENT);
            assert_eq!(frame_of(&mut envelope, EnvelopeStage::Attack), 240);
            for n in 0..480 {
                let way = law.eval_in(f64::from(n) / 480.0);
                let want = start + (1.0 - start) * way;
                let got = envelope.level().get();
                assert!(
                    (got - want).abs() < 1e-12,
                    "{start} {law:?} at {n}: {got}, not {want}"
                );
                envelope.advance(frames(1));
            }
            assert_eq!(envelope.stage(), EnvelopeStage::Decay, "{start}");
            assert_eq!(envelope.level(), Amplitude::UNITY);
        }
    }
}

/// From above the start level a retrigger takes the share of the way from the start level to unity
/// that is left, and from below it the whole attack time; neither jumps.
#[test]
fn a_retrigger_takes_its_share_of_the_way_from_the_start_level() {
    let stages = EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.75), secs(960.0))
        .with_start(normalized(0.5));
    // From 0.75, halfway from the start level to unity.
    let mut envelope = runner(&stages);
    envelope.advance(frames(2_000));
    assert_eq!(envelope.level(), amplitude(0.75));
    envelope.retrigger();
    assert_eq!(envelope.level(), amplitude(0.75));
    assert_eq!(frame_of(&mut envelope, EnvelopeStage::Decay), 240);
    // From 0.25, below the start level, after a quarter of the release from 0.5.
    let below = EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.5), secs(960.0))
        .with_start(normalized(0.5));
    let mut envelope = runner(&below);
    envelope.advance(frames(2_000));
    envelope.release();
    envelope.advance(frames(240));
    assert_eq!(envelope.level(), amplitude(0.25));
    envelope.retrigger();
    assert_eq!(envelope.level(), amplitude(0.25));
    envelope.advance(frames(240));
    assert!((envelope.level().get() - 0.625).abs() < 1e-12);
    assert_eq!(frame_of(&mut envelope, EnvelopeStage::Decay), 240);
}

/// The decay and the release each measure their time their own way: a fall to half of full scale
/// takes half its time at the full-scale pace and all of it at the stage pace.
#[test]
fn the_decay_and_the_release_keep_their_own_paces() {
    use EnvelopePace::{FullScale, Stage};
    for (decay_pace, decay, release_pace, release) in
        [(FullScale, 480, Stage, 1440), (Stage, 960, FullScale, 720)]
    {
        let stages = EnvelopeStages::new(secs(480.0), secs(960.0), normalized(0.5), secs(1440.0))
            .with_decay_pace(decay_pace)
            .with_release_pace(release_pace);
        let mut envelope = runner(&stages);
        frame_of(&mut envelope, EnvelopeStage::Decay);
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Sustain), decay);
        envelope.release();
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Idle), release);
    }
}

/// At the full-scale pace a shaped fall is the part of the whole-scale curve `1 - g(t / T)`
/// between its two levels. For `g(x) = x²`, a decay of 960 frames to 0.75 ends where `x² = 0.25`,
/// at 480 frames; a release of 1440 frames from 0.75 begins at `x = 0.5` and takes 720.
#[test]
fn a_shaped_fall_at_full_scale_pace_is_a_part_of_the_whole_curve() {
    let law = exponent(2.0);
    let stages = EnvelopeStages::new(secs(0.0), secs(960.0), normalized(0.75), secs(1440.0))
        .with_decay_curve(EnvelopeCurve::shaped(law))
        .with_release_curve(EnvelopeCurve::shaped(law));
    let mut envelope = runner(&stages);
    for n in 0..480 {
        let x = f64::from(n) / 960.0;
        assert!(
            (envelope.level().get() - (1.0 - x * x)).abs() < 1e-12,
            "{n}"
        );
        assert_eq!(envelope.stage(), EnvelopeStage::Decay, "{n}");
        envelope.advance(frames(1));
    }
    assert_eq!(envelope.stage(), EnvelopeStage::Sustain);
    assert_eq!(envelope.level(), amplitude(0.75));
    envelope.release();
    assert_eq!(envelope.level(), amplitude(0.75));
    for n in 0..720 {
        let x = 0.5 + f64::from(n) / 1440.0;
        assert!(
            (envelope.level().get() - (1.0 - x * x)).abs() < 1e-12,
            "{n}"
        );
        assert_eq!(envelope.stage(), EnvelopeStage::Release, "{n}");
        envelope.advance(frames(1));
    }
    assert_eq!(envelope.stage(), EnvelopeStage::Idle);
}

/// Every law: a decay to a sustain level reads what a decay to silence reads, frame for frame,
/// until that falls to the level, and a release from the level goes on along the same curve to
/// silence where the whole fall ends.
#[test]
fn every_law_stops_a_full_scale_fall_at_its_end_level() {
    let whole = 960;
    for law in laws() {
        for sustain in [0.25, 0.5, 0.9] {
            let curve = EnvelopeCurve::shaped(law);
            let stages =
                EnvelopeStages::new(secs(0.0), secs(960.0), normalized(sustain), secs(960.0))
                    .with_decay_curve(curve)
                    .with_release_curve(curve);
            // The whole-scale fall, and the first frame at which it is at or below the level.
            let full = |n: f64| 1.0 - law.eval_in(n / f64::from(whole));
            let reached = (0..=whole)
                .find(|&n| full(f64::from(n)) <= sustain)
                .unwrap();
            let mut envelope = runner(&stages);
            for n in 0..reached {
                let got = envelope.level().get();
                assert!(
                    (got - full(f64::from(n))).abs() < 1e-9,
                    "{law:?} {sustain} {n}: {got}"
                );
                envelope.advance(frames(1));
            }
            assert_eq!(envelope.level(), amplitude(sustain), "{law:?} {sustain}");
            assert_eq!(
                envelope.stage(),
                EnvelopeStage::Sustain,
                "{law:?} {sustain}"
            );
            // The release: the rest of the same curve, from where it reads the level.
            let from = law.inverse_in(1.0 - sustain);
            let left = (1.0 - from) * f64::from(whole);
            envelope.release();
            for n in 0..ceil(left - 1e-6) {
                let got = envelope.level().get();
                let want = 1.0 - law.eval_in(from + n as f64 / f64::from(whole));
                assert!(
                    (got - want).abs() < 1e-9 || n == 0,
                    "{law:?} {sustain} {n}: {got}"
                );
                envelope.advance(frames(1));
            }
            assert!(envelope.is_idle(), "{law:?} {sustain}");
        }
    }
}

/// A release entered partway down a shaped decay goes on along the curve: the same curve and the
/// same time, so the levels are those of the decay it interrupted.
#[test]
fn a_release_from_within_a_shaped_decay_follows_the_same_curve() {
    let law = Law::Exp(Curvature::new(-3.0).unwrap());
    let curve = EnvelopeCurve::shaped(law);
    let stages = EnvelopeStages::new(secs(0.0), secs(960.0), normalized(0.0), secs(960.0))
        .with_decay_curve(curve)
        .with_release_curve(curve);
    let mut envelope = runner(&stages);
    envelope.advance(frames(240));
    envelope.release();
    for n in 240..960 {
        let x = f64::from(n) / 960.0;
        let want = 1.0 - (-3.0 * x).exp_m1() / (-3.0_f64).exp_m1();
        assert!((envelope.level().get() - want).abs() < 1e-12, "{n}");
        envelope.advance(frames(1));
    }
    assert!(envelope.is_idle());
}

/// Attack 480, decay 960, release 1440 frames; sustain a quarter; straight lines at the full-scale
/// pace.
fn damped(sustain: f64) -> EnvelopeStages {
    EnvelopeStages::new(secs(480.0), secs(960.0), normalized(sustain), secs(1440.0))
}

/// An envelope released as its attack ends, `into` frames on: the level is `1 - into / 1440`.
fn releasing(stages: &EnvelopeStages, into: usize) -> Envelope {
    let mut envelope = runner(stages);
    envelope.advance(frames(480));
    envelope.release();
    envelope.advance(frames(into));
    envelope
}

fn assert_level(envelope: &Envelope, want: f64, at: &str) {
    let got = envelope.level().get();
    assert!((got - want).abs() < 1e-12, "{at}: {got}, not {want}");
}

/// Recaptured above the sustain level, the envelope decays from the level it is at, a 960th a
/// frame, to the sustain level and stays; a release then falls from there. A piano's sustain of
/// zero is caught from any level.
#[test]
fn a_recapture_above_the_sustain_level_decays_to_it() {
    for sustain in [0.25, 0.0] {
        let mut envelope = releasing(&damped(sustain), 360);
        let level = 0.75;
        assert_level(&envelope, level, "releasing");
        envelope.recapture();
        assert_eq!(envelope.stage(), EnvelopeStage::Decay);
        assert_level(&envelope, level, "continuous");
        envelope.advance(frames(96));
        assert_level(&envelope, level - 96.0 / 960.0, "decaying");
        let left = ceil((level - 0.1 - sustain) * 960.0);
        assert_eq!(frame_of(&mut envelope, EnvelopeStage::Sustain), left);
        envelope.advance(frames(10_000));
        assert_level(&envelope, sustain, "sustaining");

        envelope.release();
        envelope.advance(frames(96));
        assert_level(
            &envelope,
            (sustain - 96.0 / 1440.0).max(0.0),
            "released again",
        );
    }
}

/// At the stage pace the recaptured decay takes the whole decay time from where it starts.
#[test]
fn a_recaptured_decay_keeps_its_pace() {
    let mut envelope = releasing(&damped(0.25).with_decay_pace(EnvelopePace::Stage), 360);
    envelope.recapture();
    envelope.advance(frames(480));
    assert_level(&envelope, 0.5, "half way");
    assert_eq!(frame_of(&mut envelope, EnvelopeStage::Sustain), 480);
}

/// A recapture changes nothing at or below the sustain level, from an organ's released sustain,
/// in a stage before the release, or idle.
#[test]
fn a_recapture_is_ignored_where_nothing_is_to_catch() {
    let unchanged = |mut envelope: Envelope, at: &str| {
        let mut other = envelope.clone();
        envelope.recapture();
        for n in 0..3_000 {
            assert_eq!(envelope.stage(), other.stage(), "{at}, frame {n}");
            assert_eq!(envelope.level(), other.level(), "{at}, frame {n}");
            envelope.advance(frames(1));
            other.advance(frames(1));
        }
    };
    // Released, below the sustain level.
    unchanged(releasing(&damped(0.25), 1_200), "below");
    // An organ: released from its sustain, then at that level and under it.
    for into in [0, 100] {
        let mut organ = runner(&damped(0.8));
        organ.advance(frames(2_000));
        organ.release();
        organ.advance(frames(into));
        unchanged(organ, "organ");
    }
    for (frames_in, stage) in [
        (100, EnvelopeStage::Delay),
        (300, EnvelopeStage::Attack),
        (800, EnvelopeStage::Hold),
        (1_200, EnvelopeStage::Decay),
        (3_000, EnvelopeStage::Sustain),
    ] {
        let mut envelope = runner(&stages());
        envelope.advance(frames(frames_in));
        assert_eq!(envelope.stage(), stage);
        unchanged(envelope, "not released");
    }
    let mut idle = releasing(&damped(0.0), 2_000);
    assert!(idle.is_idle());
    idle.recapture();
    assert!(idle.is_idle());
}

/// A decibel decay ends at its floor, here 12 dB down, above the sustain level. A release caught
/// between the two has no decay left to fall along, and glides down to the sustain level over 5 ms
/// without rising to the floor.
#[test]
fn a_recapture_under_a_decay_floor_glides_to_the_sustain_level() {
    let mut envelope = releasing(&damped(0.1).with_decay_curve(db_linear(12.0)), 1_200);
    let level = 1.0 - 1_200.0 / 1_440.0;
    let floor = Db::new(-12.0).to_amplitude().get();
    assert!(level > 0.1 && level < floor);
    assert_level(&envelope, level, "releasing");
    envelope.recapture();
    assert_level(&envelope, level, "continuous");
    envelope.advance(frames(120));
    assert_level(&envelope, (level + 0.1) / 2.0, "half way");
    envelope.advance(frames(120));
    assert_level(&envelope, 0.1, "sustaining");
    assert_eq!(envelope.stage(), EnvelopeStage::Sustain);
}

/// A sustain offset that moves while the level glides to a new sustain moves the end of the glide:
/// the level stays a mix of two levels of 0 to 1. From sustaining at 1, a retarget to 0 glides
/// down, and an offset of +1 puts the end back at 1, so the level is 1 on every frame after.
#[test]
fn a_sustain_offset_moves_the_end_of_a_glide_and_not_its_start() {
    let of = |sustain: f64| {
        let stages = EnvelopeStages::new(secs(0.0), secs(0.0), normalized(sustain), secs(960.0));
        EnvelopeDesign::new(&stages, rate())
    };
    let mut envelope = Envelope::new(of(1.0));
    let run = |envelope: &mut Envelope, offset: f64| {
        let (still, gate) = ([0.0f64; 10], [1.0f64; 10]);
        let offsets = [offset; 10];
        let zero = Modulation {
            law: Offset::Linear,
            frames: &still,
        };
        let signals = EnvelopeSignals {
            gate: &gate,
            trigger: &still,
            attack: zero,
            decay: zero,
            sustain: Modulation {
                law: Offset::Linear,
                frames: &offsets,
            },
            release: zero,
        };
        let mut level = [0.0f64; 10];
        envelope.process(signals, &mut level).unwrap();
        level
    };
    assert_eq!(run(&mut envelope, 0.0), [1.0; 10]);
    envelope.retarget(of(0.0));
    let gliding = run(&mut envelope, 0.0);
    assert!(gliding[9] < 1.0 && gliding[9] > 0.9, "{gliding:?}");
    for level in run(&mut envelope, 1.0) {
        assert_eq!(level, 1.0);
    }
    // Back at no offset the glide's end is 0 again, from the same start.
    for level in run(&mut envelope, 0.0) {
        assert!((0.0..1.0).contains(&level), "{level}");
    }
}

/// Retargets, sustain offsets and gate edges at any times leave the level in 0 to 1.
#[test]
fn a_level_under_random_sustain_offsets_and_retargets_stays_in_range() {
    let designs = [0.0, 0.3, 1.0].map(|sustain| {
        let stages =
            EnvelopeStages::new(secs(100.0), secs(300.0), normalized(sustain), secs(960.0));
        EnvelopeDesign::new(&stages, rate())
    });
    let mut envelope = Envelope::new(designs[2]);
    let mut seed = 1u32;
    let mut next = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % n
    };
    let still = [0.0f64; 64];
    let zero = Modulation {
        law: Offset::Linear,
        frames: &still,
    };
    for block in 0..20_000 {
        if next(3) == 0 {
            envelope.retarget(designs[next(3) as usize]);
        }
        let offsets = [f64::from(next(3)) - 1.0; 64];
        let frames = 1 + next(64) as usize;
        let gate = [f64::from(u8::from(next(8) != 0)); 64];
        let signals = EnvelopeSignals {
            gate: &gate,
            trigger: &still,
            attack: zero,
            decay: zero,
            sustain: Modulation {
                law: Offset::Linear,
                frames: &offsets,
            },
            release: zero,
        };
        let mut level = [0.0f64; 64];
        envelope.process(signals, &mut level[..frames]).unwrap();
        for &y in &level[..frames] {
            assert!((0.0..=1.0).contains(&y), "block {block}: {y}");
        }
    }
}
