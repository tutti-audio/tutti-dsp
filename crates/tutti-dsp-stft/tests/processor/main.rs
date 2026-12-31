//! The answers of each `StatefulProcessor` here are true, and those of `PlacedReads`.

mod reads;

use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_stft::{
    ColaGeometry, HopSize, PitchShift, PitchShifter, Stft, StftGeometry, WindowLength,
};
use tutti_units::{Db, SampleRate, Samples, StretchFactor};

#[test]
fn pitch_shifter() {
    for cents in [-12.0, 0.0, 7.0] {
        check_stateful_processor(
            || {
                let geometry = ColaGeometry::try_from(StftGeometry::new(
                    SampleRate::HZ_48000,
                    WindowLength::new(Samples::new(256)).expect("a window"),
                    HopSize::new(Samples::new(64)).expect("a hop"),
                ))
                .expect("a quarter hop");
                let mut shifter = PitchShifter::<f32>::new(ChannelCount::MONO, geometry);
                let shift = PitchShift::new(100.0 * cents).expect("in range");
                shifter.retarget(StretchFactor::UNITY, shift);
                shifter
            },
            |shifter, input, output| {
                shifter
                    .process(Planes::mono(input), PlanesMut::mono(output))
                    .expect("mono");
            },
        )
        .longest(Samples::new(1_024))
        .floor(Db::new(-90.0))
        .run()
        .unwrap();
    }
}

/// A stream that is at rest and moves on gives the bits of one that processed the silence, and is
/// at rest only once the last of the sound has been read.
#[test]
fn an_stft_at_rest_advances_as_it_runs_silence() {
    let stft = || {
        let geometry = ColaGeometry::try_from(StftGeometry::new(
            SampleRate::HZ_48000,
            WindowLength::new(Samples::new(256)).expect("a window"),
            HopSize::new(Samples::new(64)).expect("a hop"),
        ))
        .expect("a quarter hop");
        Stft::<f32>::new(ChannelCount::MONO, geometry)
    };
    let run = |stft: &mut Stft<f32>, input: &[f32]| {
        let mut output = vec![0.0; input.len()];
        stft.process(Planes::mono(input), PlanesMut::mono(&mut output), |_, _| {})
            .expect("mono");
        output
    };
    let heard: Vec<f32> = (0..1_001).map(|n| (n as f32 * 0.21).sin()).collect();
    let (mut skipped, mut ran) = (stft(), stft());
    run(&mut skipped, &heard);
    run(&mut ran, &heard);
    let mut silent = 0;
    while !skipped.is_at_rest() {
        assert!(silent < 1_024, "not at rest");
        run(&mut skipped, &[0.0]);
        run(&mut ran, &[0.0]);
        silent += 1;
    }
    // The last window of sound comes out a window after it went in.
    assert!(silent >= 256, "at rest after {silent}");
    skipped.advance(Samples::new(5_003));
    run(&mut ran, &[0.0; 5_003]);
    assert!(run(&mut skipped, &heard) == run(&mut ran, &heard));
}
