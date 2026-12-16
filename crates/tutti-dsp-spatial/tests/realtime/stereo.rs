//! Pan, mid/side, widening and polarity run, retarget and report without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
use tutti_dsp_spatial::{MidSide, PanLaw, Polarity, StereoWidening, pan_gains};
use tutti_units::{Pan, Samples, StereoWidth};

const FRAMES: usize = 64;

#[test]
fn the_stereo_processors_run_without_allocating() {
    let mut input = [0.25f32; 2 * FRAMES];
    input[3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    let mut widening = StereoWidening::<f32>::new(Samples::new(32));
    let polarity = Polarity::new(ChannelCount::STEREO, [ChannelIndex::new(1).unwrap()]).unwrap();
    assert_no_alloc(|| {
        for round in 0..100 {
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            MidSide::Encode.process(&mut block).unwrap();
            MidSide::Decode.process(&mut block).unwrap();
            polarity.process(&mut block).unwrap();
            widening.retarget(StereoWidth::new(f64::from(round % 12)).unwrap());
            widening.process(&mut block).unwrap();
            let _ = (widening.tail(), widening.latency(), polarity.tail());
            for law in [PanLaw::Linear, PanLaw::SquareRoot, PanLaw::Sine] {
                let _ = pan_gains::<f32>(Pan::new(f64::from(round % 3) - 1.0).unwrap(), law);
            }
        }
        widening.jump_to_target();
    });
}
