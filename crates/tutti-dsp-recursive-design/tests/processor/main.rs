//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_recursive_design::{Crossover, CrossoverDesign, CrossoverSignals, MAX_SPLITS};
use tutti_units::{Db, Hz, SampleRate, Samples};

#[test]
fn crossover() {
    let design = |split: f64| {
        CrossoverDesign::new(&[Hz::new(split)], SampleRate::HZ_48000).expect("under Nyquist")
    };
    // Each band of the two.
    for band in 0..2 {
        check_stateful_processor(
            || {
                Crossover::<f32>::new(
                    ChannelCount::MONO,
                    design(300.0),
                    Samples::new(960),
                    Samples::new(32),
                )
                .expect("an interval in range")
            },
            |crossover, input, output| {
                let zeros = [0.0f32; 64];
                let signals = CrossoverSignals {
                    splits: [Modulation {
                        law: Offset::Linear,
                        frames: &zeros[..],
                    }; MAX_SPLITS],
                };
                let frames = input.len();
                let mut bands = [0.0f32; 2 * 64];
                let mut block = Block::new(
                    Planes::mono(input),
                    PlanesMut::new(&mut bands[..2 * frames], ChannelCount::STEREO)
                        .expect("two planes"),
                )
                .expect("same length");
                crossover.process(signals, &mut block).expect("two bands");
                output.copy_from_slice(&bands[band * frames..][..frames]);
            },
        )
        .changes(|crossover| crossover.retarget(design(3_000.0)).expect("two bands"))
        .floor(Db::new(-90.0))
        .run()
        .unwrap();
    }
}
