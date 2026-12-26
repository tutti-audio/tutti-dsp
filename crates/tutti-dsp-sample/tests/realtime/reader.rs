use core::num::{NonZeroU32, NonZeroUsize};

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{FadeLaw, Modulation, Offset, WindowedSinc};
use tutti_dsp_sample::{
    BandLimit, Crossfade, Direction, FrameAccess, Interpolation, Loop, LoopMode, LoopType,
    PlaybackPosition, ReadRate, SampleLayout, SampleReader,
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

/// Reading along positions and saying what a read touches allocate nothing, with a whole sample or one with frames absent,
/// looped and crossfaded, by every interpolation.
#[test]
fn a_read_along_allocates_nothing() {
    let sample = [0.5f32; 2 * 256];
    let kernel = WindowedSinc::new(1.0, 16.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    let band = BandLimit::<f32>::new(&kernel, ReadRate::new(4.0).unwrap()).unwrap();
    let looped = Loop::new(Samples::new(64)..Samples::new(128))
        .unwrap()
        .with_crossfade(Crossfade {
            frames: NonZeroUsize::new(32).unwrap(),
            law: FadeLaw::EqualPower,
        })
        .unwrap();
    let layout = SampleLayout::new(Samples::new(256))
        .unwrap()
        .with_loop(LoopMode::Continuous(looped))
        .unwrap();
    let reader = SampleReader::new(layout);
    let positions: Vec<PlaybackPosition> = (0..=200)
        .map(|n| PlaybackPosition::new((i128::from(n) - 10) << 32 | 1 << 30))
        .collect();
    let mut out = vec![0.0f32; 2 * 200];
    let mut missing = [false; 200];
    let whole = Planes::new(&sample, ChannelCount::STEREO).unwrap();
    for interpolation in [
        Interpolation::Linear,
        Interpolation::CubicHermite,
        Interpolation::Sinc(&band),
    ] {
        assert_no_alloc(|| {
            let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
            let read = reader
                .read_along(&whole, interpolation, &positions, &mut view, &mut missing)
                .unwrap();
            assert_eq!(read.missing, Samples::ZERO);
            let read = reader
                .read_along(
                    &Holes(whole),
                    interpolation,
                    &positions,
                    &mut view,
                    &mut missing,
                )
                .unwrap();
            assert!(read.missing > Samples::ZERO);
            let spans = reader.touched(
                positions[0]..=positions[200],
                interpolation,
                ReadRate::new(1.0).unwrap(),
            );
            assert!(!spans.as_slice().is_empty());
        });
    }
}

/// Reading a sample that lacks frames, handing the reader over as plain data and saying what it
/// reads next allocate nothing.
#[test]
fn a_streamed_voice_allocates_nothing() {
    let sample = [0.5f32; 2 * 256];
    let looped = Loop::new(Samples::new(64)..Samples::new(128)).unwrap();
    let layout = SampleLayout::new(Samples::new(256))
        .unwrap()
        .with_loop(LoopMode::UntilRelease(looped))
        .unwrap();
    let mut reader = SampleReader::new(layout);
    let still = [0.0f32; 96];
    let mut out = [0.0f32; 2 * 96];
    let mut missing = [false; 96];
    let sample = Holes(Planes::new(&sample, ChannelCount::STEREO).unwrap());
    let rate = ReadRate::new(1.3).unwrap();
    assert_no_alloc(|| {
        let mut lost = 0;
        for block in 0..4 {
            if block == 2 {
                reader.release();
            }
            let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
            let modulation = Modulation {
                law: Offset::Octaves,
                frames: &still,
            };
            reader
                .read_from(
                    &sample,
                    Interpolation::CubicHermite,
                    rate,
                    modulation,
                    &mut view,
                    &mut missing,
                )
                .unwrap();
            lost += missing.iter().filter(|&&m| m).count();
            let mut back = SampleReader::from_state(reader.state()).expect("its own state");
            let spans = back.upcoming::<f32>(Samples::new(100), Interpolation::CubicHermite, rate);
            back.release();
            assert!(back.is_ended() || !spans.as_slice().is_empty());
        }
        assert!(lost > 0);
    });
}

/// A sample without its frames 96 to 112.
struct Holes<'a>(Planes<'a, f32>);

impl FrameAccess for Holes<'_> {
    type Sample = f32;

    fn frames(&self) -> Samples {
        self.0.frames()
    }

    fn channels(&self) -> ChannelCount {
        self.0.channels()
    }

    fn get(&self, channel: usize, frame: usize) -> Option<f32> {
        (!(96..112).contains(&frame)).then(|| self.0.plane(channel)[frame])
    }
}
