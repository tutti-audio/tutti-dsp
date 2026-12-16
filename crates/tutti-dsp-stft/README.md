# tutti-dsp-stft

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

The short-time Fourier transform (Julius O. Smith, *Spectral Audio Signal Processing*, chapters 8 to 11).

`StftGeometry` is the window length, the hop size, the window and the sample rate of a transform, with the arithmetic of its frames and bins: the bin a frequency falls on, the frames over a signal, the gain the window leaves on a sinusoid. `ColaGeometry` is a geometry whose squared window is constant-overlap-add, which an overlap-add synthesis needs to return its input; the conversion refuses the others with a named `StftError`. `PhaseVocoder` is the streaming phase vocoder of "Time Scale Modification": it lengthens or shortens its input by a `StretchFactor` without moving its pitch, over any number of channels with one phase solution shared between them (identity phase locking), pulled by its output. At unity stretch it returns its input, one window late. A NaN or an infinity in the input reaches the output for the frames whose windows hold it and does not latch.

```rust
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_stft::{ColaGeometry, HopSize, PhaseVocoder, StftGeometry, StretchFactor, WindowLength};
use tutti_units::{SampleRate, Samples};

let geometry = StftGeometry::new(
    SampleRate::new(48_000.0).unwrap(),
    WindowLength::new(Samples::new(1_024)).unwrap(),
    HopSize::new(Samples::new(256)).unwrap(),
);
let mut vocoder = PhaseVocoder::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());
vocoder.retarget(StretchFactor::new(1.5).unwrap());

// Ask what 512 output frames take, read that much of the source, and process.
let needed = vocoder.input_needed(Samples::new(512)).get();
let source = vec![0.25f32; needed];
let mut out = vec![0.0f32; 512];
let counts = vocoder.process(Planes::mono(&source), PlanesMut::mono(&mut out));
assert_eq!((counts.consumed.get(), counts.produced.get()), (needed, 512));
```

A pitch shift is a time-scale modification followed by a resampling, and the resampling is the caller's.

The crate needs `std`, because the FFT of [`realfft`](https://crates.io/crates/realfft) and [`rustfft`](https://crates.io/crates/rustfft) does; it has no `unsafe` and builds for `wasm32-unknown-unknown`. It depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-spectrum` (in the same repository) and `tutti-dsp-window`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
