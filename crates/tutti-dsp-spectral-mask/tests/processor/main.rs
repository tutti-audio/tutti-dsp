//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_spectral_mask::{
    CrossSynthesizer, Denoiser, Hpss, HpssConfig, KernelLength, Lifter, MaskRule, NoiseProfile,
    Part, Power, Smoothing, SpectralFloor, Wiener,
};
use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
use tutti_spectrum::{Bin, Spectrum};
use tutti_units::{Db, SampleRate, Samples};

const RATE: SampleRate = SampleRate::HZ_48000;
const FLOOR: Db = Db::new(-90.0);

fn geometry() -> ColaGeometry {
    ColaGeometry::try_from(StftGeometry::new(
        RATE,
        WindowLength::new(Samples::new(256)).expect("a window"),
        HopSize::new(Samples::new(64)).expect("a hop"),
    ))
    .expect("a quarter hop")
}

fn wiener() -> Wiener {
    Wiener::new(
        geometry().geometry().bins(),
        Smoothing::new(0.98).unwrap(),
        SpectralFloor::new(0.1).unwrap(),
    )
}

#[test]
fn denoiser() {
    let noise = vec![0.5f32; geometry().geometry().bins().get()];
    check_stateful_processor(
        || {
            let profile = NoiseProfile::from_magnitudes(Spectrum::<f32, Bin>::new(&noise))
                .expect("magnitudes");
            Denoiser::new(ChannelCount::MONO, geometry(), wiener(), profile).expect("its bins")
        },
        |denoiser, input, output| {
            denoiser
                .process(Planes::mono(input), PlanesMut::mono(output))
                .expect("mono");
        },
    )
    .longest(Samples::new(1_024))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn hpss() {
    let length = |frames| KernelLength::new(frames).unwrap();
    // A median over time that reads far past a window, and one that does not.
    for (part, time) in [
        (Part::Harmonic, 9),
        (Part::Percussive, 9),
        (Part::Harmonic, 31),
    ] {
        check_stateful_processor(
            || {
                let config =
                    HpssConfig::new(length(time), length(9), MaskRule::Soft(Power::WIENER));
                Hpss::<f32>::new(ChannelCount::MONO, geometry(), config, part)
            },
            |hpss, input, output| {
                hpss.process(Planes::mono(input), PlanesMut::mono(output))
                    .expect("mono");
            },
        )
        .longest(Samples::new(4_096))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

#[test]
fn cross_synthesizer() {
    // The second channel of the output is silent, so only the first is checked.
    check_stateful_processor(
        || {
            CrossSynthesizer::<f32>::new(geometry(), Lifter::new(20).unwrap())
                .expect("an even window")
        },
        |synthesizer, input, output| {
            // Not in proportion to the carrier: that would make the output the carrier times a
            // gain, which needs no window and leaves no tail.
            let modulator: Vec<f32> = input.iter().map(|x| x * x * x).collect();
            let given = [input, &modulator].concat();
            let mut heard = vec![0.0f32; 2 * input.len()];
            synthesizer
                .process(
                    Planes::new(&given, ChannelCount::STEREO).expect("whole frames"),
                    PlanesMut::new(&mut heard, ChannelCount::STEREO).expect("whole frames"),
                )
                .expect("stereo");
            output.copy_from_slice(&heard[..input.len()]);
        },
    )
    .longest(Samples::new(1_024))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// Runs `before`, leaves one of the two by `reset`, runs silence through both and then `after`: a
/// reset that keeps the frames on the samples they were on gives the same bits.
fn assert_reset_keeps_the_frames<P>(
    build: impl Fn() -> P,
    reset: impl Fn(&mut P),
    process: impl Fn(&mut P, &[f32]) -> Vec<f32>,
) {
    let heard: Vec<f32> = (0..2_001).map(|n| (n as f32 * 0.21).sin()).collect();
    let (mut ran, mut cleared) = (build(), build());
    process(&mut ran, &heard);
    process(&mut cleared, &heard);
    reset(&mut cleared);
    process(&mut ran, &[0.0; 4_000]);
    process(&mut cleared, &[0.0; 4_000]);
    assert_eq!(process(&mut cleared, &heard), process(&mut ran, &heard));
}

#[test]
fn a_reset_keeps_the_frames_on_their_samples() {
    assert_reset_keeps_the_frames(
        || {
            CrossSynthesizer::<f32>::new(geometry(), Lifter::new(20).unwrap())
                .expect("an even window")
        },
        CrossSynthesizer::reset,
        |synthesizer, input| {
            // A modulator whose envelope is not the carrier's, so the gains move with the frames.
            let modulator: Vec<f32> = input.iter().map(|x| x * x * x).collect();
            let given = [input, &modulator].concat();
            let mut heard = vec![0.0f32; 2 * input.len()];
            synthesizer
                .process(
                    Planes::new(&given, ChannelCount::STEREO).expect("whole frames"),
                    PlanesMut::new(&mut heard, ChannelCount::STEREO).expect("whole frames"),
                )
                .expect("stereo");
            heard
        },
    );
    let noise = vec![0.5f32; geometry().geometry().bins().get()];
    assert_reset_keeps_the_frames(
        || {
            let profile = NoiseProfile::from_magnitudes(Spectrum::<f32, Bin>::new(&noise))
                .expect("magnitudes");
            Denoiser::new(ChannelCount::MONO, geometry(), wiener(), profile).expect("its bins")
        },
        Denoiser::reset,
        |denoiser, input| {
            let mut output = vec![0.0; input.len()];
            denoiser
                .process(Planes::mono(input), PlanesMut::mono(&mut output))
                .expect("mono");
            output
        },
    );
    assert_reset_keeps_the_frames(
        || {
            let config = HpssConfig::default();
            Hpss::<f32>::new(ChannelCount::MONO, geometry(), config, Part::Harmonic)
        },
        Hpss::reset,
        |hpss, input| {
            let mut output = vec![0.0; input.len()];
            hpss.process(Planes::mono(input), PlanesMut::mono(&mut output))
                .expect("mono");
            output
        },
    );
}
