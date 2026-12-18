# tutti-dsp-noise

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Seeded white, pink, brown, blue and violet noise. White is uniform in `[-1, 1)` on the float's own grid; pink (the power per hertz falling 3 dB an octave) is that white through a filter published by Paul Kellet; brown (6 dB an octave) is white through a leaky integrator; blue and violet (rising 3 and 6 dB an octave) are the first difference of pink and of white. The same seed gives the same samples, across blocks too, in `f32` or `f64`.

```rust
use tutti_dsp_noise::{Noise, NoiseColour};

let mut noise = Noise::<f32>::new(NoiseColour::Pink, 7);
let mut block = [0.0f32; 64];
noise.process(&mut block);
assert!(block.iter().all(|y| y.is_finite()));
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), `rand_xoshiro` and `rand_core`. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of `NoiseColour`. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
