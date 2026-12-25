# tutti-dsp-fir

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Finite impulse response filters (Julius O. Smith, *Spectral Audio Signal Processing* and *Introduction to Digital Filters*).

`FirDesign` designs a low-pass, high-pass, band-pass, band-stop or half-band filter by the window method with a Kaiser window, from the width of its transition bands and the attenuation of its stopband (a `Stopband`, above 0 dB and at most 300 dB). The result is a `Fir`: symmetric taps of odd length, so the phase is exactly linear and the group delay is `(N - 1) / 2` frames, which is also an `Lti` system. `RemezDesign` designs the equiripple filter (Parks and McClellan's design) of a given odd length for any bands, each with a gain and a weight, and returns the `Fir` with the ripple reached in each band. `FirFilter` runs a `Fir` over the channels of a block in direct form, with no allocation after `new`. `Oversampling` plans a cascade of half-band stages that takes a block up by 2, 4 or 8 and back, with the latency of the round trip exact.

```rust
use tutti_buffers::{ChannelCount, MaxBlock, Planes, PlanesMut};
use tutti_dsp_fir::{Oversampling, OversamplingFactor};
use tutti_units::{SampleRate, Samples};

// Four times oversampled at 48 kHz, for blocks of up to 64 frames.
let plan = Oversampling::new(OversamplingFactor::X4).plan(SampleRate::HZ_48000).unwrap();
let mut os = plan.oversampler::<f32>(ChannelCount::MONO, MaxBlock::new(Samples::new(64)).unwrap());

let input = [0.5f32; 64];
os.upsample(&Planes::mono(&input)).unwrap();
let (high, mut processed) = os.oversampled();
assert_eq!(high.frames(), Samples::new(256));
// A pass-through; a waveshaper would run here, at four times the rate.
processed.plane_mut(0).copy_from_slice(high.plane(0));
let mut output = [0.0f32; 64];
os.downsample(&mut PlanesMut::mono(&mut output)).unwrap();
// The block comes out `plan.latency()` frames late.
assert!(plan.latency().get().get() > 0);
```

With the `fft` feature, `LinearPhaseDesign` designs the taps from the magnitude of any set of `Lti` bands, and `Convolver` is the fast convolution of every channel with a long impulse response, partitioned and overlap-added, with the transformed response shared between channels (`PartitionedResponse`, which carries the sample rate its taps were made at and which a call borrows; a convolver at another rate refuses it, nothing resamples) and an optional zero-latency head (`Convolver::fade_to` crossfades to another response with no replay of the input), and `MatrixConvolver` is a matrix of such convolutions over a `MatrixResponse` (true stereo, or ambisonics to the ears), and `Fir::to_minimum_phase` converts a filter to a `MinimumPhaseFir`, the minimum-phase one of the same magnitude response, by the cepstral fold (its energy at the front of the taps and a latency of 0; `FirFilter` runs either), and `min_blep_step` designs the minimum-phase band-limited step (E. Brandt, "Hard Sync Without Aliasing", ICMC 2001), the integral of a minimum-phase windowed sinc (`MIN_BLEP_OVERSAMPLING` and `MIN_BLEP_CROSSINGS`, 64 and 16, are the pair of Brandt's figure 4, for an app with no figure of its own). The feature makes the crate `std`, because the FFT is; without it the crate is `no_std`.

The crate has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-window` (the Kaiser window), `tutti-dsp-lti`, `num-complex` and `thiserror`, and with `fft` on `realfft`, `tutti-spectrum` (for `FftFloat`) and `tutti-dsp-analysis` (for `Cepstrum`). The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `fft` (off by default): the linear-phase design from a target magnitude, the minimum-phase conversion, the minBLEP step design (`min_blep_step`), the partitioned FFT convolver (`Convolver`) and the `MatrixConvolver`. It turns on the `fft` feature of `tutti-dsp-analysis`. The real FFT needs `std`, so the feature makes the crate `std`.
- `serde` (off by default): `Serialize` and `Deserialize` of the designs (the window-method, linear-phase, Remez and oversampling settings), the range-checked values and the designed taps. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
