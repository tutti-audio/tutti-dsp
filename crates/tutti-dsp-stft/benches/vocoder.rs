//! The cost of the phase vocoder and the pitch shifter: one block of 512 frames of stereo `f32`, at
//! unity and stretched, and shifted, through a Hann window of 2048 frames at a hop of 512.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_stft::{
    ColaGeometry, HopSize, PhaseVocoder, PitchShift, PitchShifter, StftGeometry, WindowLength,
};
use tutti_units::{SampleRate, Samples, StretchFactor};

const FRAMES: usize = 512;

fn vocoder(c: &mut Criterion) {
    let geometry = StftGeometry::new(
        SampleRate::HZ_48000,
        WindowLength::new(Samples::new(2_048)).unwrap(),
        HopSize::new(Samples::new(512)).unwrap(),
    );
    let mut group = c.benchmark_group("phase_vocoder_stereo_512_frames");
    for (name, stretch) in [("unity", 1.0), ("stretch_1_5", 1.5), ("squeeze_0_75", 0.75)] {
        let mut vocoder = PhaseVocoder::<f32>::new(
            ChannelCount::STEREO,
            ColaGeometry::try_from(geometry).unwrap(),
        );
        vocoder.retarget(StretchFactor::new(stretch).unwrap());
        let input: Vec<f32> = (0..2 * 2 * FRAMES)
            .map(|n| (n as f32 * 0.03).sin())
            .collect();
        let mut output = vec![0.0f32; 2 * FRAMES];
        group.bench_function(name, |b| {
            b.iter(|| {
                // The input is two planes of `2 * FRAMES`, more than a block takes at any stretch
                // here: the vocoder keeps what it can and the same frames are offered again.
                let planes = Planes::with_stride(
                    &input,
                    ChannelCount::STEREO,
                    Samples::new(2 * FRAMES),
                    Samples::new(2 * FRAMES),
                )
                .unwrap();
                let out = PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap();
                black_box(vocoder.process(planes, out).unwrap())
            });
        });
    }
    group.finish();
}

fn shifter(c: &mut Criterion) {
    let geometry = StftGeometry::new(
        SampleRate::HZ_48000,
        WindowLength::new(Samples::new(2_048)).unwrap(),
        HopSize::new(Samples::new(512)).unwrap(),
    );
    let mut group = c.benchmark_group("pitch_shifter_stereo_512_frames");
    for (name, cents) in [
        ("unison", 0.0),
        ("up_a_fifth", 700.0),
        ("down_an_octave", -1_200.0),
    ] {
        let mut shifter = PitchShifter::<f32>::new(
            ChannelCount::STEREO,
            ColaGeometry::try_from(geometry).unwrap(),
        );
        shifter.retarget(StretchFactor::UNITY, PitchShift::new(cents).unwrap());
        let input: Vec<f32> = (0..2 * 2 * FRAMES)
            .map(|n| (n as f32 * 0.03).sin())
            .collect();
        let mut output = vec![0.0f32; 2 * FRAMES];
        group.bench_function(name, |b| {
            b.iter(|| {
                // As above: the same frames are offered again, and the shifter keeps what it can.
                let planes = Planes::with_stride(
                    &input,
                    ChannelCount::STEREO,
                    Samples::new(2 * FRAMES),
                    Samples::new(2 * FRAMES),
                )
                .unwrap();
                let out = PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap();
                black_box(shifter.process(planes, out).unwrap())
            });
        });
    }
    group.finish();
}

criterion_group!(benches, vocoder, shifter);
criterion_main!(benches);
