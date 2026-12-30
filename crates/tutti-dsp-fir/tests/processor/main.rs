//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{FirDesign, FirFilter, FirResponse};
use tutti_dsp_processor::check_stateful_processor;
use tutti_units::{Db, Hz, SampleRate, Samples};

#[test]
fn fir_filter() {
    let response = FirResponse::LowPass {
        cutoff: Hz::new(4_000.0),
    };
    let fir = FirDesign::new(response, Hz::new(1_000.0))
        .design(SampleRate::HZ_48000)
        .expect("a design");
    let taps = fir.taps().len();
    check_stateful_processor(
        || FirFilter::<f32>::new(ChannelCount::MONO, &fir),
        |filter, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            filter.process(&mut block).expect("mono");
        },
    )
    .longest(Samples::new(taps))
    .floor(Db::new(-60.0))
    .run()
    .unwrap();
}
