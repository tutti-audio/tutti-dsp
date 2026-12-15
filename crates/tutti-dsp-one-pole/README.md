# tutti-dsp-one-pole

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

The one-pole smoother and the follower. A `Pole` is the coefficient of one step of `y += c (x - y)`, designed from a time constant and a rate; a `Smoothed` is the value it moves, which keeps the part of each step that its rounding dropped, so a time constant of minutes still reaches `1 - 1/e` of a step after one time constant, in `f32` too. A `Follower` takes the attack's pole while its target is above the value and the release's otherwise.

```rust
use tutti_dsp_one_pole::{Follower, Smoothed};
use tutti_units::{SampleRate, Seconds};

let follower = Follower::<f32>::of(Seconds::new(0.001), Seconds::new(0.1), SampleRate::HZ_48000);
let mut level = Smoothed::ZERO;
let up = follower.step(&mut level, 1.0);
let down = follower.step(&mut level, 0.0);
assert!(up > 0.0 && down < up);
```

The crate is `no_std`, has no `unsafe`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) and `libm` only. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
