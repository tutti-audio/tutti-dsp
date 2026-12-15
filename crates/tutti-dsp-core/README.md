# tutti-dsp-core

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

The pieces the [tutti-dsp](https://github.com/tutti-audio/tutti-dsp) crates share: the check a processor makes on its block, a linear ramp for a control that changes, one-pole smoothing and followers for a level that is tracked, interpolation, a fixed-count Newton solve and a band-limited oscillator.

A processor of the crates above this one reads its controls through a [`Ramp`] (a value that arrives in a set number of steps, whatever the block size) or a [`Pole`] (a value that follows a target, with an attack and a release), and checks its block with [`expect_widths`] before it writes a sample. This crate has neither a filter nor an effect.

## Example

```rust
use tutti_dsp_core::Ramp;
use tutti_units::Samples;

let mut gain = Ramp::new(0.0f32).steps(Samples::new(4));
gain.retarget(1.0);
let values: Vec<f32> = gain.block(Samples::new(6)).collect();
assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
```

## Dependencies

The crate is `no_std` and needs only `alloc`. It depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) and [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), whose types appear in its signatures, and on `libm`, `thiserror` and `num-complex`. Both tutti crates are git dependencies pinned by revision until they are on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
