# tutti-dsp-ramp

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

A linear ramp for a control that changes. A `Ramp` moves a value to a new target in a set number of steps, lands on it exactly, and gives the same values whatever the block size, because step `k` is read in closed form from the two ends. It blends floats, read positions and coefficient sets (anything that implements `Lerp`), and the first-order `lerp` and the Catmull-Rom `cubic_hermite` are here too.

```rust
use tutti_dsp_ramp::Ramp;
use tutti_units::Samples;

let mut gain = Ramp::new(0.0f32).steps(Samples::new(4));
gain.retarget(1.0);
let values: Vec<f32> = gain.block(Samples::new(6)).collect();
assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
```

The crate is `no_std`, has no `unsafe`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) and `libm` only. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
