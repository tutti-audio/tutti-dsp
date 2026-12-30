//! `process`, `tick`, `reset`, `restart`, `advance` and `retarget` of every type, and the free functions, allocate
//! nothing.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Interleaved, InterleavedMut, Planes, PlanesMut};
use tutti_dsp_quantization::{
    BitCrusher, BitCrusherControls, DitherNoise, DitherShape, NoiseShaping, Quantizer, hold_frames,
    quantization_step, quantize,
};
use tutti_units::{Amplitude, BitDepth, HoldFactor, SampleRate, Samples};

#[test]
fn the_free_functions_allocate_nothing() {
    let bits = BitDepth::new(5.5).unwrap();
    let mut sum = 0.0;
    assert_no_alloc(|| {
        for i in 0..1000 {
            sum += quantize(f64::from(i) / 1000.0, bits) + quantization_step(bits).get();
            sum += hold_frames(HoldFactor::new(2.5).unwrap()).get() as f64;
        }
    });
    assert!(sum > 0.0);
}

#[test]
fn the_dither_allocates_nothing() {
    let mut noise = DitherNoise::<f32>::new(1);
    let mut block = [0.0f32; 256];
    assert_no_alloc(|| {
        for _ in 0..100 {
            noise.process(
                DitherShape::Triangular,
                Amplitude::new(0.01).unwrap(),
                &mut block,
            );
            noise.process(
                DitherShape::Rectangular,
                Amplitude::new(0.01).unwrap(),
                &mut block,
            );
            block[0] += noise.tick(DitherShape::Triangular);
        }
        noise.restart();
    });
    assert!(block.iter().any(|&y| y != 0.0));
}

#[test]
fn a_quantizer_allocates_nothing_with_or_without_shaping() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(48_000.0).unwrap());
    let mut plain = Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 1);
    let mut shaped = Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 2)
        .with_noise_shaping(&shaping);
    let input: Vec<f32> = (0..512).map(|i| 0.5 * (i as f32 * 0.01).sin()).collect();
    let mut out = vec![0i16; 512];
    let mut wide = vec![0.0f32; 512];
    assert_no_alloc(|| {
        for _ in 0..50 {
            for q in [&mut plain, &mut shaped] {
                let x = Interleaved::new(&input, ChannelCount::STEREO).unwrap();
                q.process(
                    x,
                    InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                q.process(
                    x,
                    InterleavedMut::new(&mut wide, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
            }
        }
        shaped.reset();
        shaped.restart();
        assert_eq!(shaped.width(), ChannelCount::STEREO);
        assert_eq!(shaping.order(), shaping.taps().len());
        assert!(shaping.feedback_gain().get() > 0.0);
        assert_eq!(DitherShape::Triangular.peak().get(), 1.0);
    });
    assert!(out.iter().any(|&y| y != 0));
}

#[test]
fn a_bit_crusher_allocates_nothing() {
    let mut crusher = BitCrusher::<f32>::new(ChannelCount::STEREO, BitCrusherControls::DEFAULT);
    let input: Vec<f32> = (0..512).map(|i| (i as f32 * 0.02).sin()).collect();
    let mut output = vec![0.0f32; 512];
    assert_no_alloc(|| {
        for i in 0..50 {
            crusher.retarget(&BitCrusherControls {
                bits: BitDepth::new(2.0 + f64::from(i % 7)).unwrap(),
                hold: HoldFactor::new(1.0 + f64::from(i % 5)).unwrap(),
            });
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            crusher.process(&mut block).unwrap();
            let _ = (
                crusher.tail(tutti_units::Db::new(-60.0)),
                crusher.latency(),
                crusher.width(),
            );
        }
        crusher.reset();
        crusher.advance(Samples::new(1_000));
    });
    assert!(output.iter().any(|&y| y != 0.0));
}
