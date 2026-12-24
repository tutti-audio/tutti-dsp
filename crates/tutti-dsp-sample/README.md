# tutti-dsp-sample

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Reading a stored sample at a fractional position that moves by a rate (J. O. Smith, *Digital Audio Resampling*). `ReadRate` is how far the position moves for each output frame, in frames of the sample. The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), a git dependency pinned by revision until it is on crates.io.

```rust
use tutti_dsp_sample::ReadRate;

assert_eq!(ReadRate::new(0.5).map(ReadRate::get), Some(0.5));
```

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
