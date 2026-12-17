//! An envelope starts, advances through every stage, retriggers, releases and is read without
//! allocating, and so is the leg of a stage.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{
    Envelope, EnvelopeCurve, EnvelopeDesign, EnvelopeStage, EnvelopeStages, EnvelopeStep,
};
use tutti_units::{Amplitude, Db, Normalized, SampleRate, Samples, Seconds};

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
    .with_decay_curve(EnvelopeCurve::db_linear(Db::new(60.0)).unwrap());
    let design = EnvelopeDesign::new(&stages, rate);
    let mut envelope = Envelope::new(design);
    assert_no_alloc(|| {
        for _ in 0..4 {
            envelope.start(design);
            for _ in 0..200 {
                envelope.advance(Samples::new(64));
                std::hint::black_box(envelope.level());
            }
            envelope.release();
            envelope.release_within(Seconds::new(0.001));
            envelope.advance(Samples::new(500));
            envelope.retrigger();
            envelope.advance(Samples::new(64));
        }
        // The leg a polyphonic bank enters a stage by.
        let leg = design.enter(EnvelopeStage::Release, Amplitude::UNITY);
        assert!(matches!(leg.step::<f32>(), EnvelopeStep::Add(_)));
        std::hint::black_box(leg.level_at(Samples::new(100)));
    });
}
