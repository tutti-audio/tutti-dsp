use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_reverb::{FdnControls, FdnLayout, Shimmer};
use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
use tutti_units::{Mix, SampleRate, Samples};

const RATE: SampleRate = SampleRate::HZ_48000;

/// Processing, retargeting, resetting (by a NaN in the input too), advancing and asking the tail
/// and the rest allocate nothing.
#[test]
fn a_shimmer_runs_without_allocating() {
    let window = StftGeometry::new(
        RATE,
        WindowLength::new(Samples::new(512)).unwrap(),
        HopSize::new(Samples::new(128)).unwrap(),
    );
    let mut shimmer = Shimmer::<f32>::new(
        &FdnLayout::tuned(RATE, 8),
        RATE,
        PitchShift::new(700.0).unwrap(),
        ColaGeometry::try_from(window).unwrap(),
    )
    .unwrap();
    let mut input = [0.25f32; 300];
    let mut output = [0.0f32; 600];
    assert_no_alloc(|| {
        for round in 0..100 {
            input[100] = if round == 50 { f32::NAN } else { 0.25 };
            shimmer.set_amount(Mix::new(f64::from(round % 3) / 2.0).unwrap());
            shimmer.retarget_clamped(&FdnControls::DEFAULT);
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            shimmer.process(&mut block).unwrap();
            let _ = (shimmer.tail(TAIL_FLOOR), shimmer.loop_delay());
            let _ = (shimmer.interval(), shimmer.shifter_gain_bound());
            let _ = (shimmer.is_at_rest(), shimmer.rest_frames());
            shimmer.advance(Samples::new(100));
            if round == 70 {
                shimmer.reset();
                shimmer.jump_to_target();
            }
        }
    });
    assert!(output.iter().all(|y| y.is_finite()));
}
