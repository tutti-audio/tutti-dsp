# tutti-dsp-pitch

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Monophonic pitch tracking: the YIN detector (de Cheveigne and Kawahara, 2002), which reads one frame of audio and returns a `PitchReading`, a frequency with a certainty or unvoiced, and pYIN (Mauch and Dixon, 2014), which reads a Beta prior over YIN's threshold and decodes a voiced and unvoiced track over all the frames by Viterbi. The caller cuts the frames; the detector allocates nothing after it is built, and pYIN, which needs the whole track, allocates its decoding. A track of readings (a `Series` from `tutti-spectrum`) is cleaned by `median_filter`, which removes a lone octave error, and `penalize_jumps`, which lowers the certainty of a frame that leaps further than a melodic line does.

```rust
use tutti_dsp_pitch::{PitchReading, Yin, YinConfig};
use tutti_units::SampleRate;

let rate = SampleRate::new(48_000.0).unwrap();
let mut yin = Yin::new(YinConfig::new(rate)).unwrap();
let silence = vec![0.0f32; yin.frame_len().get()];
assert_eq!(yin.process(&silence).unwrap(), PitchReading::Unvoiced);
```

The crate needs `std` (the difference function is taken through the FFT of `tutti-dsp-analysis`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-spectrum`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-analysis`, `libm` and `thiserror`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the settings of the two detectors and their range-checked values. The crate needs `std` with or without it.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
