# tutti-dsp-tonal

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Tonal analysis of audio: chroma (a harmonic pitch class profile after Gomez and Herrera, 2004: the spectral peaks of a magnitude frame folded into the twelve pitch classes, with their subharmonics and an estimate of the tuning) and the key of a chroma (Pearson correlation with the Krumhansl-Kessler or Temperley profiles rotated to each of the 24 keys) and the chords of a chromagram (cosine similarity with a data table of chord shapes, the major and minor triads by default, smoothed by Viterbi decoding). The readings are `tutti-music` values (`PitchClass`, `Key`, `Chord`), and a chroma frame is a `tutti-spectrum` `Spectrum` on the pitch-class axis, whose twelve columns the type enforces.

```rust
use tutti_dsp_tonal::{ChromaConfig, ChromaFolder};
use tutti_spectrum::{Bin, ColumnCount, PitchClass, Spectrum, SpectrumMut};
use tutti_dsp_tonal::HarmonicCount;
use tutti_units::{Cents, PositiveHz};

let config = ChromaConfig {
    harmonics: HarmonicCount::new(1).unwrap(),
    ..ChromaConfig::default()
};
let width = PositiveHz::new(10.0).unwrap();
let folder = ChromaFolder::new(config, ColumnCount::<Bin>::new(1024), width).unwrap();

let mut magnitudes = [0.0f64; 1024];
magnitudes[44] = 0.5; // 440 Hz
let mut chroma = [0.0f64; 12];
folder
    .fold(
        Spectrum::new(&magnitudes),
        Cents::new(0.0),
        SpectrumMut::<f64, PitchClass>::of_classes(&mut chroma),
    )
    .unwrap();
assert_eq!(chroma[9], 1.0); // A
```

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-dsp-analysis`](https://github.com/tutti-audio/tutti-dsp/tree/main/crates/tutti-dsp-analysis), [`tutti-units`](https://github.com/tutti-audio/tutti-units) (with `tutti-music`), [`tutti-spectrum`](https://github.com/tutti-audio/tutti-buffers), `libm` and `thiserror`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the key profile, the chord table and the two configs, with their range-checked values. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
