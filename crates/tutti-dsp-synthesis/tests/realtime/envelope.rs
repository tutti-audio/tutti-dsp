//! An envelope starts, advances through every stage, retriggers, releases and is read without
//! allocating, and so is the leg of a stage.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_interpolation::{Curvature, Exponent, Law, Modulation, Offset};
use tutti_dsp_synthesis::{
    Envelope, EnvelopeCurve, EnvelopeDesign, EnvelopePoint, EnvelopePoints, EnvelopeSignals,
    EnvelopeStage, EnvelopeStages, EnvelopeStep, PointEnvelope, PointRepeat,
};
use tutti_units::{Amplitude, Bipolar, Db, Normalized, SampleRate, Samples, Seconds};

#[test]
fn an_envelope_runs_its_stages_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let stages = EnvelopeStages::new(
        Seconds::new(0.01),
        Seconds::new(0.02),
        Normalized::new(0.5).unwrap(),
        Seconds::new(0.03),
    )
    .with_delay(Seconds::new(0.005))
    .with_hold(Seconds::new(0.004))
    .with_attack_curve(Law::Exp(Curvature::new(3.0).unwrap()))
    .with_decay_curve(EnvelopeCurve::db_linear(Db::new(60.0)).unwrap())
    .with_release_curve(EnvelopeCurve::shaped(Law::PowerOut(
        Exponent::new(2.0).unwrap(),
    )));
    let design = EnvelopeDesign::new(&stages, rate);
    let mut envelope = Envelope::new(design);
    let gate: [f32; 256] = core::array::from_fn(|i| f32::from((i / 40) % 2 == 0));
    let moving: [f32; 256] = core::array::from_fn(|i| (i as f32 * 0.1).sin() * 0.01);
    let mut levels = [0.0f32; 256];
    let shorter = EnvelopeDesign::new(
        &EnvelopeStages::new(
            Seconds::new(0.001),
            Seconds::new(0.0),
            Normalized::new(0.2).unwrap(),
            Seconds::new(0.001),
        ),
        rate,
    );
    assert_no_alloc(|| {
        let signal = Modulation {
            law: Offset::Linear,
            frames: &moving,
        };
        for design in [design, shorter] {
            envelope.retarget(design);
            envelope
                .process(
                    EnvelopeSignals {
                        gate: &gate,
                        trigger: &gate,
                        attack: signal,
                        decay: signal,
                        sustain: signal,
                        release: signal,
                    },
                    &mut levels,
                )
                .unwrap();
        }
        std::hint::black_box(&levels);
        for _ in 0..4 {
            envelope.start(design);
            for _ in 0..200 {
                envelope.advance(Samples::new(64));
                std::hint::black_box(envelope.level());
            }
            envelope.release();
            envelope.recapture();
            envelope.release();
            envelope.release_within(Seconds::new(0.001));
            envelope.advance(Samples::new(500));
            envelope.retrigger();
            envelope.advance(Samples::new(64));
        }
        // The leg a polyphonic bank enters a stage by.
        let leg = design.enter(EnvelopeStage::Release, Amplitude::UNITY);
        assert!(matches!(leg.step::<f32>(), EnvelopeStep::Curve { .. }));
        let attack = design.enter(EnvelopeStage::Attack, Amplitude::SILENT);
        assert!(matches!(attack.step::<f32>(), EnvelopeStep::Curve { .. }));
        std::hint::black_box(attack.level_at(Samples::new(100)));
        std::hint::black_box(leg.level_at(Samples::new(100)));
    });
}

#[test]
fn a_point_envelope_runs_and_takes_new_points_without_allocating() {
    let point = |time, level| EnvelopePoint {
        time: Seconds::new(time),
        level: Bipolar::new(level).unwrap(),
        shape: Law::Smootherstep,
    };
    let points = [point(0.001, 1.0), point(0.001, 0.25), point(0.002, 0.0)];
    let moved = [point(0.002, 0.5), point(0.001, 0.25), point(0.002, 0.0)];
    let given = |points| EnvelopePoints {
        points,
        sustain: Some(1),
        repeat: Some(PointRepeat {
            from: 0,
            times: None,
        }),
    };
    let mut envelope = PointEnvelope::new(4, SampleRate::HZ_48000);
    let mut levels = [0.0f32; 64];
    assert_no_alloc(|| {
        envelope.start(given(&points)).unwrap();
        for block in 0..16 {
            if block == 2 {
                envelope.retarget(given(&moved)).unwrap();
            }
            if block == 8 {
                envelope.release();
            }
            if block == 9 {
                envelope.retrigger();
                envelope.release();
            }
            envelope.process(&mut levels);
        }
    });
    assert!(envelope.is_finished());
}
