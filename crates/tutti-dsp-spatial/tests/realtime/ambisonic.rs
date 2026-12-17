//! The ambisonic encoder, rotator and decoders run and retarget without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{
    AmbisonicFormat, AmbisonicOrder, Block, ChannelCount, Planes, PlanesMut, SoundSystem,
};
use tutti_dsp_spatial::{
    AmbisonicDecoder, AmbisonicEncoder, AmbisonicRotator, Rotation, SpeakerLayout,
};
use tutti_units::{ArcDegrees, Azimuth, Direction, Elevation, Samples};

const FRAMES: usize = 64;

fn at(azimuth: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(10.0).unwrap())
}

#[test]
fn the_ambisonic_coders_run_without_allocating() {
    let order = AmbisonicOrder::new(3).unwrap();
    let format = AmbisonicFormat::ambix(order);
    let layout = SpeakerLayout::try_from(SoundSystem::Surround714).unwrap();
    let mut encoder = AmbisonicEncoder::new(format, at(0.0), Samples::new(32)).unwrap();
    let mut rotator = AmbisonicRotator::new(
        Rotation::new(order, at(0.0), ArcDegrees::new(0.0)).unwrap(),
        Samples::new(32),
    );
    let rotations: Vec<Rotation> = (0..8)
        .map(|k| {
            Rotation::new(
                order,
                at(f64::from(k) * 40.0),
                ArcDegrees::new(f64::from(k)),
            )
            .unwrap()
        })
        .collect();
    let other_order = Rotation::new(
        AmbisonicOrder::new(2).unwrap(),
        at(0.0),
        ArcDegrees::new(0.0),
    )
    .unwrap();
    let decoders = [
        AmbisonicDecoder::sampling(format, &layout).unwrap(),
        AmbisonicDecoder::allrad(format, &layout).unwrap(),
    ];
    let mut input = [0.25f32; FRAMES];
    input[5] = f32::NAN;
    let mut field = [0.0f32; 16 * FRAMES];
    let mut rotated = [0.0f32; 16 * FRAMES];
    let mut feeds = [0.0f32; 11 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100usize {
            encoder.retarget(at(round as f64 * 7.0)).unwrap();
            assert!(encoder.retarget(at(f64::NAN)).is_err());
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut field, format.channels()).unwrap(),
            )
            .unwrap();
            encoder.process(&mut block).unwrap();
            rotator.retarget(&rotations[round % 8]).unwrap();
            assert!(rotator.retarget(&other_order).is_err());
            assert!(Rotation::new(order, at(f64::INFINITY), ArcDegrees::new(0.0)).is_err());
            let mut block = Block::new(
                Planes::new(&field, format.channels()).unwrap(),
                PlanesMut::new(&mut rotated, format.channels()).unwrap(),
            )
            .unwrap();
            rotator.process(&mut block).unwrap();
            for decoder in &decoders {
                let mut block = Block::new(
                    Planes::new(&rotated, format.channels()).unwrap(),
                    PlanesMut::new(&mut feeds, ChannelCount::clamped(11)).unwrap(),
                )
                .unwrap();
                decoder.process(&mut block).unwrap();
            }
        }
        encoder.jump_to_target();
        rotator.jump_to_target();
    });
}

#[test]
fn the_ambisonic_mirror_runs_without_allocating() {
    use tutti_dsp_spatial::{AmbisonicMirror, MirrorAxis};
    let order = AmbisonicOrder::new(3).unwrap();
    let mirrors =
        [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z].map(|axis| AmbisonicMirror::new(order, axis));
    let mut input = [0.25f32; 16 * FRAMES];
    input[7] = f32::NAN;
    let mut output = [0.0f32; 16 * FRAMES];
    assert_no_alloc(|| {
        for mirror in &mirrors {
            let mut block = Block::new(
                Planes::new(&input, order.channels()).unwrap(),
                PlanesMut::new(&mut output, order.channels()).unwrap(),
            )
            .unwrap();
            mirror.process(&mut block).unwrap();
        }
    });
}

#[test]
fn the_ambisonic_zoom_runs_and_retargets_without_allocating() {
    use tutti_dsp_spatial::{AmbisonicZoom, Dominance};
    let order = AmbisonicOrder::new(1).unwrap();
    let mut zoom = AmbisonicZoom::new(
        AmbisonicFormat::ambix(order),
        at(0.0),
        Dominance::NEUTRAL,
        Samples::new(32),
    )
    .unwrap();
    let mut input = [0.25f32; 4 * FRAMES];
    input[5] = f32::NAN;
    let mut output = [0.0f32; 4 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100usize {
            zoom.retarget(
                at(round as f64 * 7.0),
                Dominance::new((round % 20) as f64 - 10.0).unwrap(),
            )
            .unwrap();
            assert!(zoom.retarget(at(f64::NAN), Dominance::NEUTRAL).is_err());
            let mut block = Block::new(
                Planes::new(&input, order.channels()).unwrap(),
                PlanesMut::new(&mut output, order.channels()).unwrap(),
            )
            .unwrap();
            zoom.process(&mut block).unwrap();
        }
    });
}
