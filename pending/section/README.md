# One-pole smoothing, for tutti-dsp-section (level 2)

This folder is the finished level-0 `tutti-dsp-one-pole` code with its tests, bench and README, kept for `tutti-dsp-section`, where it becomes `OnePole`, `OnePoleState` and `OnePole::ring` (DESIGN.md sections 3.1 and 4). It is not compiled here; the paths in the doc examples name `tutti_dsp_section`. `Follower` is in `../dynamics`.

# tutti-dsp-section (draft of the one-pole part)

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

One-pole low-pass filtering, also called exponential smoothing: each step moves a value a fixed fraction of the way to its target. A `OnePole` is that fraction, built from a time constant, a cutoff frequency or a coefficient; a `OnePoleState` is the value being moved, which also carries the rounding error of each step into the next, so even a time constant of minutes reaches `1 - 1/e` of the way after one time constant in `f32`, and which ignores a target that is not finite. A `Follower` uses one pole when the target is above the value and another when it is below, as a level meter or a compressor's detector does. `ring_frames` is how many frames a pole takes to ring down to a level.

```rust
use tutti_dsp_section::{Follower, OnePoleState};
use tutti_units::{Ballistics, SampleRate, Seconds};

let times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap();
let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
let mut level = OnePoleState::ZERO;
let up = follower.step(&mut level, 1.0);
let down = follower.step(&mut level, 0.0);
assert!(up > 0.0 && down < up);
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) only. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
