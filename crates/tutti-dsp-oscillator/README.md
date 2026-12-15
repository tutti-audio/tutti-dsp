# tutti-dsp-oscillator

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

A band-limited oscillator. A sine, saw, square or triangle is read from an exact 64-bit phase, so a long render does not drift, and the saw, square and triangle carry a PolyBLEP or PolyBLAMP residual within one sample of each discontinuity (Valimaki and Huovilainen, 2007), so they do not alias. The wave is computed in `f32` or `f64`, whichever you ask for.

```rust
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Hz, SampleRate};

let mut osc = Oscillator::new(OscillatorWave::Sine);
let step = OscillatorStep::<f32>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
assert_eq!(osc.tick(step), 0.0);
assert!((osc.tick(step) - 1.0).abs() < 1e-6); // a quarter of a cycle later
```

The crate is `no_std`, has no `unsafe`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) and [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) only, both git dependencies pinned by revision until they are on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
