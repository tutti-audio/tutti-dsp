//! A Karplus-Strong string processes, retunes, is re-plucked while ringing and resets after a NaN
//! without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_waveguide::{
    DecayStretch, DynamicsBandwidth, Inharmonicity, KarplusStrong, KarplusStrongControls,
    LowestPitch,
};
use tutti_units::{Hz, SampleRate, Samples, Seconds};

#[test]
fn a_string_is_processed_retuned_and_replucked_without_allocating() {
    let mut string = KarplusStrong::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for round in 0..200 {
            let controls = KarplusStrongControls {
                frequency: Hz::new(if round % 2 == 0 { 110.0 } else { 7_000.0 }),
                decay: Some(Seconds::new(1.0)),
                // A weight that changes with the round, so the retune designs the loss too.
                stretch: DecayStretch::new(if round % 3 == 0 { 0.5 } else { 0.2 }).unwrap(),
                dynamics: Some(
                    DynamicsBandwidth::new(Hz::new(if round % 2 == 0 { 900.0 } else { 6_000.0 }))
                        .unwrap(),
                ),
                // Stiffness on and off, and a different strength each time it is on.
                inharmonicity: Inharmonicity::new(match round % 4 {
                    0 | 2 => 0.0,
                    1 => 1e-3,
                    _ => 0.04,
                })
                .unwrap(),
            };
            let _ = string.tail_at(&controls, tutti_dsp_lti::TAIL_FLOOR);
            if round % 2 == 0 {
                string.retarget(&controls);
            } else {
                string.retarget_in(&controls, Samples::new(100));
            }
            // A pluck: a burst on the string that is still ringing.
            for (i, x) in block.iter_mut().enumerate() {
                *x = if i < 64 {
                    ((i * 37) % 17) as f32 / 17.0 - 0.5
                } else {
                    0.0
                };
            }
            if round == 100 {
                block[3] = f32::NAN;
            }
            string.process(&mut block);
            let _ = (
                string.tail(tutti_dsp_lti::TAIL_FLOOR),
                string.tuning(),
                string.loop_gain(),
            );
            let _ = string.tick(0.5);
        }
        string.reset();
    });
    assert!(string.is_finite());
}
