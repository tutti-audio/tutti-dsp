//! A direct-form filter processes blocks of any length and resets without allocating, a NaN in the
//! input included.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{FirDesign, FirFilter, FirResponse};
use tutti_units::{Hz, SampleRate};

#[test]
fn a_fir_filter_processes_blocks_without_allocating() {
    let fir = FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(4_000.0),
        },
        Hz::new(1_000.0),
    )
    .design(SampleRate::HZ_48000)
    .unwrap();
    let mut filter = FirFilter::<f32>::new(ChannelCount::STEREO, &fir);
    let mut input = [0.25f32; 2 * 100];
    input[100 + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * 100];
    let mut nan_seen = false;
    assert_no_alloc(|| {
        for _ in 0..4 {
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            filter.process(&mut block).unwrap();
            let _ = (filter.latency(), filter.tail(tutti_units::Db::new(-60.0)));
            // The NaN is in channel 1, so it reaches channel 1 of the output.
            nan_seen |= output[100..].iter().any(|y| y.is_nan());
        }
        input[100 + 3] = 0.25;
        for _ in 0..4 {
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            filter.process(&mut block).unwrap();
        }
        filter.reset();
    });
    assert!(nan_seen, "the NaN reached channel 1 of the output");
    assert!(
        output.iter().all(|y| y.is_finite()),
        "the NaN is not latched"
    );
}
