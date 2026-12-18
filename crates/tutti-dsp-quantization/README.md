# tutti-dsp-quantization

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Quantization of audio (after Udo Zölzer, *Digital Audio Signal Processing*, and Zölzer (ed.), *DAFX*).

`quantize` rounds a value to a word length with the uniform mid-tread quantizer of step `2^(1-b)`, whose error is within half a step. `DitherNoise` draws the noise added before quantizing: RPDF (a rectangular density, which makes the mean of the error zero) or TPDF (a triangular one, which makes the mean and the variance of the error, zero and a quarter step squared, independent of the signal) or high-pass TPDF (the difference of two successive RPDF draws: the same moments, with a spectrum that is zero at DC). `Quantizer` turns floats into an integer sample format with that dither, counting the values that clip, and optionally through the error feedback of a `NoiseShaping`, which gives the error the spectrum of its noise transfer function: `NoiseShaping::from_taps` for a filter you give, `NoiseShaping::highpass` for the first-order high-pass whose zero is placed in Hz for the rate, `NoiseShaping::psychoacoustic` for one that follows the threshold of hearing, `NoiseShaping::sigma_delta` for the sigma-delta noise transfer function `(1 - z^-1)^L` of order 1 to 4. `BitCrusher` is a sample-rate reducer (a hold of a whole number of frames) followed by `quantize`.

```rust
use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
use tutti_dsp_quantization::{DitherShape, NoiseShaping, Quantizer};
use tutti_units::SampleRate;

// Dithered and shaped to 16 bits, as an export does.
let shaping = NoiseShaping::psychoacoustic(SampleRate::HZ_44100);
let mut quantizer = Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 7)
    .with_noise_shaping(&shaping);
let input = [0.25f32; 64];
let mut out = [0i16; 64];
let clipped = quantizer
    .process(
        Interleaved::new(&input, ChannelCount::STEREO).unwrap(),
        InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
assert_eq!(clipped.get(), 0);
```

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) `tutti-dsp-noise` and `thiserror`. `tutti-units` and `tutti-buffers` are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of `DitherShape`, `SigmaDeltaOrder`, the noise shaper's settings and the controls of the bit crusher. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
