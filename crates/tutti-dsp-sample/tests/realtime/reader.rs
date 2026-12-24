use core::num::{NonZeroU32, NonZeroUsize};

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{FadeLaw, Modulation, Offset, WindowedSinc};
use tutti_dsp_sample::{
    BandLimit, Crossfade, Direction, Interpolation, Loop, LoopMode, LoopType, ReadRate,
    SampleLayout, SampleReader,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::{ReadPosition, Samples};

/// Reading, releasing and locating allocate nothing: every interpolation, a modulated rate, hard
/// and crossfaded loops in both directions, across their wraps and past the end.
#[test]
fn a_read_allocates_nothing() {
    let sample: Vec<i16> = (0..512).map(|i| (i * 97 % 4_096) as i16).collect();
    let kernel = WindowedSinc::new(1.0, 16.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    let band = BandLimit::<f32>::new(&kernel, ReadRate::new(4.0).unwrap()).unwrap();
    let span = Samples::new(64)..Samples::new(128);
    let hard = Loop::new(span).unwrap();
    let faded = hard
        .with_crossfade(Crossfade {
            frames: NonZeroUsize::new(32).unwrap(),
            law: FadeLaw::EqualPower,
        })
        .unwrap();
    let offsets: Vec<f32> = (0..96).map(|i| (i % 7) as f32 * 0.25).collect();
    let mut out = vec![0.0f32; 2 * 96];
    let turning = |loop_type, repeats| {
        hard.with_type(loop_type)
            .unwrap()
            .with_repeats(NonZeroU32::new(repeats).unwrap())
    };
    for (looped, direction) in [
        (hard, Direction::Forward),
        (faded, Direction::Forward),
        (faded, Direction::Reverse),
        (turning(LoopType::Alternating, 2), Direction::Forward),
        (turning(LoopType::Backward, 3), Direction::Reverse),
        (
            faded.with_type(LoopType::Backward).unwrap(),
            Direction::Forward,
        ),
    ] {
        let layout = SampleLayout::new(Samples::new(256))
            .unwrap()
            .with_direction(direction)
            .unwrap()
            .with_loop(LoopMode::UntilRelease(looped))
            .unwrap();
        for interpolation in [
            Interpolation::Linear,
            Interpolation::CubicHermite,
            Interpolation::Sinc(&band),
        ] {
            let mut reader = SampleReader::new(layout);
            assert_no_alloc(|| {
                let planes = Planes::new(&sample, ChannelCount::STEREO).unwrap();
                reader.locate(ReadPosition::from_samples(Samples::new(100)));
                for block in 0..8 {
                    if block == 1 {
                        // A turn the crossfade cannot make is refused, which allocates
                        // nothing either.
                        let _ = reader.reverse();
                        let _ = reader.reverse();
                    }
                    if block == 3 {
                        reader.release();
                    }
                    let modulation = Modulation {
                        law: Offset::Octaves,
                        frames: &offsets,
                    };
                    let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                    reader
                        .read(
                            planes,
                            interpolation,
                            ReadRate::new(0.9).unwrap(),
                            modulation,
                            &mut view,
                        )
                        .unwrap();
                }
            });
            assert!(reader.is_ended(), "the read passed the end");
        }
    }
}
