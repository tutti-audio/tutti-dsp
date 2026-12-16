# tutti-dsp-section

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

Filter sections (Julius O. Smith, *Introduction to Digital Filters*; Vadim Zavalishin, *The Art of VA Filter Design*).

One-pole low-pass filtering, also called exponential smoothing: each step moves a value a fixed fraction of the way to its target. A `OnePole` is that fraction, built from a time constant, a cutoff frequency or a coefficient; a `OnePoleState` is the value being moved, which also carries the rounding error of each step into the next, so even a time constant of minutes reaches `1 - 1/e` of the way after one time constant in `f32`, and which ignores a target that is not finite. `ring` is how many frames a decay takes to ring down to a level.

```rust
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{SampleRate, Seconds};

let pole = OnePole::<f32>::from_time_constant(Seconds::new(0.01), SampleRate::HZ_48000);
let mut value = OnePoleState::ZERO;
let first = pole.step(&mut value, 1.0);
assert!(first > 0.0 && first < 1.0);
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units). `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
