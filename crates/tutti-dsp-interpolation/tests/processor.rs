//! A ramp as a `StatefulProcessor`, through the check every implementation passes.

use tutti_dsp_interpolation::Ramp;
use tutti_dsp_interpolation::tutti_units::Samples;
use tutti_dsp_processor::check_stateful_processor;

#[test]
fn a_ramp_tells_the_truth_about_itself() {
    check_stateful_processor(
        || Ramp::new(1.0_f64).with_steps(Samples::new(16)),
        |ramp, input, output| {
            let gain = ramp.block(Samples::new(input.len()));
            for ((out, &sample), gain) in output.iter_mut().zip(input).zip(gain) {
                *out = sample * gain as f32;
            }
        },
    )
    .changes(|ramp| ramp.retarget(0.25))
    .run()
    .unwrap_or_else(|failure| panic!("{failure}"));
}
